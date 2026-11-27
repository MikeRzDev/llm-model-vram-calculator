package quote

import (
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strings"
	"unicode"
)

// Country is a place a machine is quoted for.
type Country struct {
	Code     string // ISO 3166-1 alpha-2
	Name     string
	Currency string // ISO 4217
}

// String is how a country is shown: "Mexico (MX)".
func (c Country) String() string { return c.Name + " (" + c.Code + ")" }

// countryAliases are other names people type, by country code.
var countryAliases = map[string]string{
	"usa": "US", "united states of america": "US", "america": "US",
	"uk": "GB", "britain": "GB", "great britain": "GB", "england": "GB",
	"turkey": "TR", "czech republic": "CZ", "holland": "NL", "uae": "AE", "emirates": "AE",
	"korea": "KR", "republic of korea": "KR", "burma": "MM", "ivory coast": "CI",
	"macau": "MO", "swaziland": "SZ", "east timor": "TL", "vatican": "VA", "palestine": "PS",
	"democratic republic of the congo": "CD", "drc": "CD", "congo": "CG",
	"mexico": "MX", "méxico": "MX", "brasil": "BR", "españa": "ES", "deutschland": "DE",
}

// accents maps the accented letters of country names (and of what people
// type for them) to plain ones.
var accents = strings.NewReplacer("á", "a", "à", "a", "â", "a", "ã", "a", "ä", "a", "å", "a", "ç", "c",
	"é", "e", "è", "e", "ê", "e", "ë", "e", "í", "i", "ì", "i", "î", "i", "ï", "i", "ñ", "n",
	"ó", "o", "ò", "o", "ô", "o", "õ", "o", "ö", "o", "ú", "u", "ù", "u", "û", "u", "ü", "u")

// fold lowers s and strips accents and punctuation, for matching.
func fold(s string) string {
	var b strings.Builder
	for _, r := range accents.Replace(strings.ToLower(strings.TrimSpace(s))) {
		switch {
		case r == '&':
			b.WriteString("and")
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == ' ':
			b.WriteRune(r)
		case r == '-' || r == '.':
			// "St. Lucia" = "St Lucia", "Guinea-Bissau" = "Guinea Bissau"
			if r == '-' {
				b.WriteRune(' ')
			}
		}
	}
	return strings.Join(strings.Fields(b.String()), " ")
}

// FindCountry resolves a code ("MX"), a name or a common alias, whatever
// the case or accents.
func FindCountry(s string) (Country, bool) {
	f := fold(s)
	if f == "" {
		return Country{}, false
	}
	code := strings.ToUpper(f)
	if a, ok := countryAliases[f]; ok {
		code = a
	}
	for _, c := range Countries {
		if c.Code == code || fold(c.Name) == f {
			return c, true
		}
	}
	return Country{}, false
}

// CountryLabel shows a saved country with its code when it is a known one.
func CountryLabel(s string) string {
	if c, ok := FindCountry(s); ok {
		return c.String()
	}
	return s
}

// MatchCountries filters the list for a picker: an exact code first, then
// names (or other names for the country) that start with the query, then
// names with a word that starts with it, then any name containing it. An
// empty query gives the whole list.
func MatchCountries(query string) []Country {
	q := fold(query)
	if q == "" {
		return Countries
	}
	rank := func(c Country) int {
		name := fold(c.Name)
		switch {
		case strings.EqualFold(c.Code, q):
			return 0
		case countryAliases[q] == c.Code:
			return 0
		case strings.HasPrefix(name, q):
			return 1
		}
		for a, code := range countryAliases {
			if code == c.Code && strings.HasPrefix(a, q) {
				return 1 // "kor" means Korea, the South one
			}
		}
		switch {
		case strings.Contains(" "+name, " "+q):
			return 2
		case strings.Contains(name, q):
			return 3
		}
		return -1
	}
	type hit struct {
		c Country
		r int
	}
	var hits []hit
	for _, c := range Countries {
		if r := rank(c); r >= 0 {
			hits = append(hits, hit{c, r})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].r < hits[j].r })
	out := make([]Country, len(hits))
	for i, h := range hits {
		out[i] = h.c
	}
	return out
}

// LocalCountry guesses the user's country from the system locale, so a
// picker can start there.
func LocalCountry() (Country, bool) {
	var locales []string
	for _, env := range []string{"LC_ALL", "LC_MESSAGES", "LANG"} {
		locales = append(locales, os.Getenv(env))
	}
	if runtime.GOOS == "darwin" {
		// The region set in System Settings, which a terminal's LANG often is not.
		if out, err := exec.Command("defaults", "read", "-g", "AppleLocale").Output(); err == nil {
			locales = append([]string{string(out)}, locales...)
		}
	}
	for _, l := range locales {
		if c, ok := localeCountry(l); ok {
			return c, true
		}
	}
	return Country{}, false
}

// localeCountry reads the region from a locale name: en_MX, es-MX.UTF-8,
// en_US@rg=mxzzzz (a region override wins).
func localeCountry(l string) (Country, bool) {
	l = strings.TrimSpace(l)
	if i := strings.Index(l, "@rg="); i >= 0 && len(l) >= i+6 {
		if c, ok := FindCountry(l[i+4 : i+6]); ok {
			return c, true
		}
	}
	l, _, _ = strings.Cut(l, "@")
	l, _, _ = strings.Cut(l, ".")
	parts := strings.FieldsFunc(l, func(r rune) bool { return r == '_' || r == '-' })
	for _, p := range parts[min(1, len(parts)):] {
		if len(p) == 2 {
			return FindCountry(p)
		}
	}
	return Country{}, false
}

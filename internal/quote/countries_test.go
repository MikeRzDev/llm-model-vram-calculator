package quote

import (
	"testing"
)

func TestCountries(t *testing.T) {
	seen := map[string]bool{}
	for _, c := range Countries {
		if len(c.Code) != 2 || len(c.Currency) != 3 || c.Name == "" || seen[c.Code] {
			t.Errorf("bad or repeated entry %+v", c)
		}
		seen[c.Code] = true
		// Every name finds its own entry, so a saved name always resolves.
		if got, ok := FindCountry(c.Name); !ok || got.Code != c.Code {
			t.Errorf("FindCountry(%q) = %+v %v", c.Name, got, ok)
		}
	}
	if len(Countries) < 200 {
		t.Errorf("only %d countries", len(Countries))
	}
	for in, want := range map[string]string{
		"MX": "Mexico", "mx": "Mexico", " méxico ": "Mexico", "Mexico": "Mexico",
		"DE": "Germany", "germany": "Germany", "USA": "United States", "uk": "United Kingdom",
		"Turkey": "Türkiye", "turkiye": "Türkiye", "Cote d'Ivoire": "Côte d'Ivoire",
		"st lucia": "St. Lucia", "Bosnia and Herzegovina": "Bosnia & Herzegovina", "XK": "Kosovo",
	} {
		if c, ok := FindCountry(in); !ok || c.Name != want {
			t.Errorf("FindCountry(%q) = %q %v, want %q", in, c.Name, ok, want)
		}
	}
	for _, in := range []string{"", "Atlantis", "Bavaria, Germany", "ZZ"} {
		if c, ok := FindCountry(in); ok {
			t.Errorf("FindCountry(%q) = %+v", in, c)
		}
	}
	if got := CountryLabel("mx"); got != "Mexico (MX)" {
		t.Errorf("label = %q", got)
	}
	if got := CountryLabel("Bavaria"); got != "Bavaria" {
		t.Errorf("an unknown place keeps its text: %q", got)
	}
}

func TestMatchCountries(t *testing.T) {
	if got := MatchCountries(""); len(got) != len(Countries) {
		t.Errorf("empty query gave %d", len(got))
	}
	first := func(q string) string {
		if m := MatchCountries(q); len(m) > 0 {
			return m[0].Name
		}
		return ""
	}
	for q, want := range map[string]string{
		"mex": "Mexico", "MX": "Mexico", "ger": "Germany", "de": "Germany", // the exact code beats Denmark
		"united k": "United Kingdom", "uk": "United Kingdom", "kor": "South Korea",
		"turkey": "Türkiye", "herzeg": "Bosnia & Herzegovina", "zzzz": "",
	} {
		if got := first(q); got != want {
			t.Errorf("first match for %q = %q, want %q", q, got, want)
		}
	}
	// Names that start with the query come before names that contain it.
	m := MatchCountries("ni")
	if len(m) < 3 || m[0].Name != "Nicaragua" {
		t.Errorf("ni: %+v", m)
	}
}

func TestLocaleCountry(t *testing.T) {
	for in, want := range map[string]string{
		"en_MX": "MX", "es_MX.UTF-8": "MX", "en-GB": "GB", "en_US@rg=mxzzzz": "MX",
		"de_DE.UTF-8@euro": "DE", "zh_Hans_CN": "CN", "en_MX\n": "MX",
	} {
		if c, ok := localeCountry(in); !ok || c.Code != want {
			t.Errorf("localeCountry(%q) = %+v %v, want %s", in, c, ok, want)
		}
	}
	for _, in := range []string{"", "C", "POSIX", "en", "C.UTF-8"} {
		if c, ok := localeCountry(in); ok {
			t.Errorf("localeCountry(%q) = %+v", in, c)
		}
	}
}

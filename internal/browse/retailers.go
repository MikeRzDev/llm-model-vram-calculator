package browse

import (
	"fmt"
	"net/url"
	"regexp"
	"strconv"
	"strings"
)

// Cookie is a site preference set before browsing (country, currency).
type Cookie struct {
	Name   string `json:"name"`
	Value  string `json:"value"`
	Domain string `json:"domain"`
	Path   string `json:"path"`
}

// Retailer is a shopping site searched through its own search page.
type Retailer struct {
	Name          string   `json:"name"`
	Domain        string   `json:"domain"`
	Search        string   `json:"search"`            // search URL with {q}
	Product       string   `json:"product,omitempty"` // regex matching product page URLs
	Cookies       []Cookie `json:"cookies,omitempty"`
	PriceSelector string   `json:"price_selector,omitempty"` // CSS selectors, "||"-separated
	Wait          float64  `json:"wait,omitempty"`           // extra seconds for JS-rendered pages
	Country       string   `json:"country,omitempty"`        // ISO code of the store
	Currency      string   `json:"currency,omitempty"`       // prices without a code are in this
	Segment       string   `json:"segment,omitempty"`        // consumer, enterprise, marketplace
}

// Builtin retailers, verified to serve search and product pages to this
// browser. Sites that block automated access (Insight, Connection, Newegg
// Business, Micro Center) are deliberately absent: use their B2B channels.
var Builtin = []Retailer{
	{Name: "Amazon", Domain: "amazon.com", Search: "https://www.amazon.com/s?k={q}", Product: `/dp/[A-Z0-9]{10}`,
		Cookies:       []Cookie{{"i18n-prefs", "USD", ".amazon.com", "/"}, {"lc-main", "en_US", ".amazon.com", "/"}},
		PriceSelector: "#corePrice_feature_div .a-offscreen||#corePriceDisplay_desktop_feature_div .a-offscreen||.a-price .a-offscreen",
		Country:       "US", Currency: "USD", Segment: "consumer"},
	{Name: "Best Buy", Domain: "bestbuy.com", Search: "https://www.bestbuy.com/site/searchpage.jsp?st={q}", Product: `/product/|/site/.+\.p\?skuId=`,
		Cookies:       []Cookie{{"intl_splash", "false", ".bestbuy.com", "/"}},
		PriceSelector: "[data-testid='customer-price'] span||.priceView-customer-price span",
		Country:       "US", Currency: "USD", Segment: "consumer"},
	{Name: "Walmart", Domain: "walmart.com", Search: "https://www.walmart.com/search?q={q}", Product: `/ip/`,
		PriceSelector: "[itemprop='price']||[data-testid='price-wrap'] span",
		Country:       "US", Currency: "USD", Segment: "consumer"},
	{Name: "Newegg", Domain: "newegg.com", Search: "https://www.newegg.com/p/pl?d={q}", Product: `/p/N82E|/p/[0-9A-Z]{3}-`, Wait: 4,
		PriceSelector: ".price-current", Country: "US", Currency: "USD", Segment: "consumer"},
	{Name: "eBay", Domain: "ebay.com", Search: "https://www.ebay.com/sch/i.html?_nkw={q}&LH_BIN=1", Product: `/itm/[0-9]{9,}`,
		PriceSelector: ".x-price-primary", Country: "US", Currency: "USD", Segment: "marketplace"},
	{Name: "CDW", Domain: "cdw.com", Search: "https://www.cdw.com/search/?key={q}", Product: `/product/`,
		PriceSelector: ".price-type-price||[data-ui='price']", Country: "US", Currency: "USD", Segment: "enterprise"},
	{Name: "B&H", Domain: "bhphotovideo.com", Search: "https://www.bhphotovideo.com/c/search?q={q}", Product: `/c/product/[0-9]+-REG/`,
		PriceSelector: "[data-selenium='pricingPrice']", Country: "US", Currency: "USD", Segment: "enterprise"},
}

// Presets name groups of retailers.
var Presets = map[string][]string{
	"consumer":   {"Amazon", "Best Buy", "Walmart", "Newegg", "B&H"},
	"enterprise": {"CDW", "B&H", "Amazon", "Newegg"},
	"all":        {"Amazon", "Best Buy", "Walmart", "Newegg", "eBay", "CDW", "B&H"},
}

// Resolve turns a list of names / domains / presets ("enterprise",
// "Amazon, CDW") into retailers, looking in custom ones first.
func Resolve(spec []string, custom []Retailer) ([]Retailer, error) {
	all := append(append([]Retailer{}, custom...), Builtin...)
	find := func(s string) (Retailer, bool) {
		k := strings.ToLower(strings.TrimSpace(s))
		for _, r := range all {
			if strings.ToLower(r.Name) == k || r.Domain == strings.TrimPrefix(k, "www.") {
				return r, true
			}
		}
		return Retailer{}, false
	}
	var out []Retailer
	seen := map[string]bool{}
	add := func(r Retailer) {
		if !seen[r.Domain] {
			seen[r.Domain] = true
			out = append(out, r)
		}
	}
	for _, s := range spec {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		if names, ok := Presets[strings.ToLower(s)]; ok {
			for _, n := range names {
				r, _ := find(n)
				add(r)
			}
			continue
		}
		r, ok := find(s)
		if !ok {
			return nil, fmt.Errorf("unknown retailer %q: use a preset (consumer, enterprise, all), one of %s, or add it under custom_retailers in the config", s, strings.Join(Names(), ", "))
		}
		add(r)
	}
	return out, nil
}

// Names lists the built-in retailers.
func Names() []string {
	var n []string
	for _, r := range Builtin {
		n = append(n, r.Name)
	}
	return n
}

// SplitList splits "Amazon, CDW" style input.
func SplitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// Proxy is a Playwright proxy setting.
type Proxy struct {
	Server   string `json:"server"`
	Username string `json:"username,omitempty"`
	Password string `json:"password,omitempty"`
}

// ParseProxy reads "http://user:pass@host:port" (or socks5://).
func ParseProxy(s string) (*Proxy, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	u, err := url.Parse(s)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https" && u.Scheme != "socks5") {
		return nil, fmt.Errorf("invalid proxy %q (want http://[user:pass@]host:port or socks5://host:port)", s)
	}
	p := &Proxy{Server: u.Scheme + "://" + u.Host}
	if u.User != nil {
		p.Username = u.User.Username()
		p.Password, _ = u.User.Password()
	}
	return p, nil
}

var (
	// A code not glued to other letters: "COP2,085" and "US $599" match, "BONUS" does not.
	currencyCodes = regexp.MustCompile(`(?:^|[^A-Z])(USD|US|EUR|GBP|CAD|AUD|MXN|COP|BRL|JPY|INR|CHF|CNY|ARS|CLP|PEN|NZD|HKD|SGD|SEK|NOK|DKK|PLN|KRW|TWD)(?:[^A-Z]|$)`)
	// Dollar and yen signs with a country prefix, most specific first.
	prefixed = []struct{ re, code string }{
		{`(?:^|[^A-Z])(?:CA|C) ?\$`, "CAD"}, {`(?:^|[^A-Z])(?:AU|A) ?\$`, "AUD"}, {`(?:^|[^A-Z])MX ?\$`, "MXN"},
		{`(?:^|[^A-Z])R ?\$`, "BRL"}, {`(?:^|[^A-Z])NZ ?\$`, "NZD"}, {`(?:^|[^A-Z])HK ?\$`, "HKD"},
		{`(?:^|[^A-Z])(?:SG|S) ?\$`, "SGD"}, {`(?:^|[^A-Z])NT ?\$`, "TWD"}, {`(?:^|[^A-Z])US ?\$`, "USD"},
		{`CN ?¥|RMB|元`, "CNY"},
	}
	symbols = map[string]string{"€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR", "₩": "KRW"}

	// An amount: digits with grouping / decimal marks between them. A space
	// (plain, no-break or thin) only joins groups of digits.
	amountRe = regexp.MustCompile(`\d(?:[\d.,'’]|[ \x{00a0}\x{202f}]\d)*`)
	sciRe    = regexp.MustCompile(`^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$`)
	// words that introduce an amount that is not the price
	notPriceRe = regexp.MustCompile(`(?i)\b(save[sd]?|saving|off|was|reg(?:ular)?\.?|list(?: price)?|rrp|msrp)\b[^0-9]*$`)
)

// NormalizeCurrency turns a currency as a person or a page writes it ("US$",
// "usd", "€") into its ISO code, or "" when it names none.
func NormalizeCurrency(s string) string {
	up := strings.ToUpper(strings.TrimSpace(s))
	if len(up) == 3 && strings.Trim(up, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") == "" {
		return up
	}
	for _, p := range prefixed {
		if regexp.MustCompile(p.re).MatchString(up) {
			return p.code
		}
	}
	if m := currencyCodes.FindStringSubmatch(up); m != nil {
		if m[1] == "US" {
			return "USD"
		}
		return m[1]
	}
	for sym, code := range symbols {
		if strings.Contains(s, sym) {
			return code
		}
	}
	return ""
}

// ParseAmount reads the first amount in text, whatever the locale:
// "1,299.00", "1.299,50 €", "1 299,50", "1'299.50", "₹1,29,900", "Rs. 54,990"
// and "1299 (2 units)" all give the obvious number. When both marks appear
// the last one is the decimal mark; a single mark followed by exactly three
// digits groups thousands ("1.299" is 1299), any other single mark is the
// decimal mark ("45,5").
func ParseAmount(text string) (float64, bool) {
	t := strings.TrimSpace(text)
	if sciRe.MatchString(t) {
		f, err := strconv.ParseFloat(t, 64)
		return f, err == nil
	}
	return parseAmountToken(amountRe.FindString(t))
}

func parseAmountToken(tok string) (float64, bool) {
	tok = strings.TrimRight(tok, ".,'’")
	if tok == "" {
		return 0, false
	}
	tok = strings.NewReplacer("'", "", "’", "", "\u00a0", " ", "\u202f", " ").Replace(tok)
	if groups := strings.Split(tok, " "); len(groups) > 1 {
		thousands := true
		for _, g := range groups[1:] {
			thousands = thousands && len(strings.SplitN(strings.SplitN(g, ",", 2)[0], ".", 2)[0]) == 3
		}
		switch {
		case thousands: // "1 299,50"
			tok = strings.Join(groups, "")
		case len(groups) == 2 && len(groups[1]) == 2 && !strings.ContainsAny(tok, ".,"): // "599 99": cents set apart
			tok = groups[0] + "." + groups[1]
		default:
			tok = groups[0]
		}
	}
	comma, dot := strings.LastIndex(tok, ","), strings.LastIndex(tok, ".")
	single := func(mark string) string {
		i := strings.Index(tok, mark)
		switch {
		case strings.Count(tok, mark) > 1: // "1.299.000", "1,29,900"
			return strings.ReplaceAll(tok, mark, "")
		case len(tok)-i-1 == 3 && tok[:i] != "0": // "1.299", "1,299"
			return strings.Replace(tok, mark, "", 1)
		}
		return strings.Replace(tok, mark, ".", 1) // "45,5", "0.999"
	}
	switch {
	case comma >= 0 && dot >= 0 && comma > dot: // "1.299,50"
		tok = strings.Replace(strings.ReplaceAll(tok, ".", ""), ",", ".", 1)
	case comma >= 0 && dot >= 0: // "1,299.00"
		tok = strings.ReplaceAll(tok, ",", "")
	case comma >= 0:
		tok = single(",")
	case dot >= 0:
		tok = single(".")
	}
	f, err := strconv.ParseFloat(tok, 64)
	if err != nil {
		return 0, false
	}
	return f, true
}

// ParsePrice reads a listing price ("US $599.00", "1.299,50 €", "487.99")
// and its currency, defaulting to def when the text names none. An amount
// introduced as a saving or a former price ("Save $200.00 $1,799.00") is
// passed over for the one after it.
func ParsePrice(text, currency, def string) (float64, string, bool) {
	cur := NormalizeCurrency(currency)
	if cur == "" {
		cur = NormalizeCurrency(text)
	}
	if cur == "" {
		cur = def
	}
	locs := amountRe.FindAllStringIndex(text, -1)
	for i, loc := range locs {
		if i+1 < len(locs) && notPriceRe.MatchString(text[:loc[0]]) {
			continue
		}
		if f, ok := parseAmountToken(text[loc[0]:loc[1]]); ok && f > 0 {
			return f, cur, true
		}
	}
	return 0, cur, false
}

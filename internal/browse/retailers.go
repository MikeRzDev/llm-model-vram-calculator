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
	currencyCodes = regexp.MustCompile(`(?:^|[^A-Z])(USD|US|EUR|GBP|CAD|AUD|MXN|COP|BRL|JPY|INR|CHF|CNY|ARS|CLP|PEN)(?:[^A-Z]|$)`)
	symbols       = map[string]string{"€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
)

// ParsePrice reads a listing price ("US $599.00", "1.299,50 €", "487.99")
// and its currency, defaulting to def when the text names none.
func ParsePrice(text, currency, def string) (float64, string, bool) {
	cur := strings.ToUpper(strings.TrimSpace(currency))
	if m := currencyCodes.FindStringSubmatch(strings.ToUpper(text)); m != nil && cur == "" {
		cur = m[1]
		if cur == "US" {
			cur = "USD"
		}
	}
	for sym, code := range symbols {
		if cur == "" && strings.Contains(text, sym) {
			cur = code
		}
	}
	if cur == "" {
		cur = def
	}
	num := regexp.MustCompile(`[0-9][0-9.,\s]*`).FindString(text)
	num = strings.TrimSpace(num)
	if num == "" {
		return 0, cur, false
	}
	comma, dot := strings.LastIndex(num, ","), strings.LastIndex(num, ".")
	switch {
	case comma > dot && len(num)-comma == 3: // 1.299,50
		num = strings.ReplaceAll(strings.ReplaceAll(num, ".", ""), ",", ".")
	default:
		num = strings.ReplaceAll(num, ",", "")
	}
	num = strings.ReplaceAll(num, " ", "")
	f, err := strconv.ParseFloat(num, 64)
	if err != nil || f <= 0 {
		return 0, cur, false
	}
	return f, cur, true
}

package browse

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

// Live test: needs uv and the Camoufox browser, and hits real sites.
// VRAMCALC_BROWSE=1 go test ./internal/browse/ -v
func TestLiveLookup(t *testing.T) {
	if os.Getenv("VRAMCALC_BROWSE") == "" {
		t.Skip("set VRAMCALC_BROWSE=1 to run the live Camoufox test")
	}
	b, err := Find()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	st, err := b.Status(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Log(st)
	rs, err := b.Lookup(ctx, Request{Region: "us-en", MaxResults: 2, Jobs: []Job{{ID: "p0", Query: "Corsair RM850e power supply"}}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(rs) != 1 || len(rs[0].Listings) == 0 {
		t.Fatalf("no listings: %+v", rs)
	}
	for _, l := range rs[0].Listings {
		t.Logf("%s | %s %s | %s | %s", l.Name, l.Price, l.Currency, l.How, l.URL)
	}
}

func TestParsePrice(t *testing.T) {
	for _, c := range []struct {
		text, cur, def, wantCur string
		want                    float64
	}{
		{"US $599.00", "", "USD", "USD", 599},
		{"$1,299.99", "", "USD", "USD", 1299.99},
		{"1.299,50 €", "", "USD", "EUR", 1299.5},
		{"487.99", "USD", "", "USD", 487.99},
		{"COP2,085,434.10", "", "USD", "COP", 2085434.10},
		{"$282.99   Sign in for", "", "USD", "USD", 282.99},
	} {
		got, cur, ok := ParsePrice(c.text, c.cur, c.def)
		if !ok || got != c.want || cur != c.wantCur {
			t.Errorf("ParsePrice(%q) = %v %s %v, want %v %s", c.text, got, cur, ok, c.want, c.wantCur)
		}
	}
	if _, _, ok := ParsePrice("Pricing Notice", "", "USD"); ok {
		t.Error("text without a number parsed")
	}
	if _, _, ok := ParsePrice("0.00", "ALL", ""); ok {
		t.Error("zero placeholder price accepted")
	}
}

func TestResolve(t *testing.T) {
	rs, err := Resolve([]string{"enterprise", "Walmart", "cdw.com"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, r := range rs {
		names = append(names, r.Name)
	}
	if got := strings.Join(names, ","); got != "CDW,B&H,Amazon,Newegg,Walmart" {
		t.Errorf("resolved %s", got)
	}
	custom := []Retailer{{Name: "Acme IT", Domain: "acme.example", Search: "https://acme.example/s?q={q}"}}
	if rs, err := Resolve([]string{"acme it"}, custom); err != nil || rs[0].Domain != "acme.example" {
		t.Errorf("custom: %v %v", rs, err)
	}
	if _, err := Resolve([]string{"Insight"}, nil); err == nil {
		t.Error("unsupported retailer accepted")
	}
}

func TestParseProxy(t *testing.T) {
	p, err := ParseProxy("http://u:s3cret@proxy.corp:8080")
	if err != nil || p.Server != "http://proxy.corp:8080" || p.Username != "u" || p.Password != "s3cret" {
		t.Errorf("%+v %v", p, err)
	}
	if p, err := ParseProxy(""); p != nil || err != nil {
		t.Error("empty proxy")
	}
	if _, err := ParseProxy("ftp://x"); err == nil {
		t.Error("bad scheme accepted")
	}
}

func TestLineWriter(t *testing.T) {
	var got []string
	w := NewLineWriter(func(s string) { got = append(got, s) })
	w.Write([]byte("Downloading 10%\rDownloading 50%\r"))
	w.Write([]byte("done\n\nnext"))
	w.Write([]byte(" line\n"))
	if strings.Join(got, "|") != "Downloading 10%|Downloading 50%|done|next line" {
		t.Errorf("%q", got)
	}
}

func TestParseAmount(t *testing.T) {
	for in, want := range map[string]float64{
		"1,299.00":                  1299,
		"1.299,50 €":                1299.5,
		"1 299,50":                  1299.5,
		"1'299.50":                  1299.5,
		"Fr. 1'299.50":              1299.5,
		"₹1,29,900":                 129900,
		"1,299":                     1299,
		"1.299":                     1299,
		"1.299 €":                   1299,
		"1.299.000":                 1299000,
		"1.299,-":                   1299,
		"1.299,00 kr.":              1299,
		"45,5":                      45.5,
		"45,50":                     45.5,
		"0.999":                     0.999,
		"487.99":                    487.99,
		"Rs. 54,990":                54990,
		"approx. 1,299":             1299,
		"1299 (2 units)":            1299,
		"450 (x2)":                  450,
		"1,299 USD (RTX 4090 24GB)": 1299,
		"1e3":                       1000,
		"$599 99":                   599.99,
		"2 499 kr":                  2499,
		"12 345 678":                12345678,
		"1 299,00 €":                1299,
	} {
		if got, ok := ParseAmount(in); !ok || got != want {
			t.Errorf("ParseAmount(%q) = %v (%v), want %v", in, got, ok, want)
		}
	}
	if _, ok := ParseAmount("call for price"); ok {
		t.Error("text without an amount parsed")
	}
}

func TestParsePriceCurrenciesAndSavings(t *testing.T) {
	cases := []struct {
		text, def string
		price     float64
		cur       string
	}{
		{"US $599.00", "EUR", 599, "USD"},
		{"C $599.00", "USD", 599, "CAD"},
		{"AU $599.00", "USD", 599, "AUD"},
		{"MX$24,999", "USD", 24999, "MXN"},
		{"R$ 1.299,90", "USD", 1299.9, "BRL"},
		{"CN¥9,999", "USD", 9999, "CNY"},
		{"¥9,999", "USD", 9999, "JPY"},
		{"1.299,50 €", "USD", 1299.5, "EUR"},
		{"487.99", "USD", 487.99, "USD"},
		{"Save $200.00 $1,799.00", "USD", 1799, "USD"},
		{"Was $1,999.00 Now $1,799.00", "USD", 1799, "USD"},
		{"$1,799.00", "USD", 1799, "USD"},
	}
	for _, c := range cases {
		price, cur, ok := ParsePrice(c.text, "", c.def)
		if !ok || price != c.price || cur != c.cur {
			t.Errorf("ParsePrice(%q) = %v %s (%v), want %v %s", c.text, price, cur, ok, c.price, c.cur)
		}
	}
	for in, want := range map[string]string{"US$": "USD", "usd": "USD", "€": "EUR", "C$": "CAD", "": "", "dollars": ""} {
		if got := NormalizeCurrency(in); got != want {
			t.Errorf("NormalizeCurrency(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestReportLines(t *testing.T) {
	var events []string
	done, total := -1, -1
	req := Request{OnEvent: func(kind, text string) { events = append(events, kind+"|"+text) }}
	progress := func(d, n int) { done, total = d, n }
	for line, isReport := range map[string]bool{
		"progress 3 24": true,
		`event {"kind": "page", "text": "https://www.bhphotovideo.com/c/product/1"}`: true,
		`event {"kind": "price", "text": "1999.00 USD at B&H: RTX 5090"}`:            true,
		"event not json":                     true, // ours, though unreadable: not an error to show
		"skip https://x.example/p: Timeout":  false,
		"Traceback (most recent call last):": false,
	} {
		if got := report(line, req, progress); got != isReport {
			t.Errorf("report(%q) = %v", line, got)
		}
	}
	if done != 3 || total != 24 || len(events) != 2 {
		t.Errorf("progress %d/%d, events %q", done, total, events)
	}
	// No listener: still recognized, nothing to call.
	if !report(`event {"kind":"page","text":"x"}`, Request{}, nil) || !report("progress 1 2", Request{}, nil) {
		t.Error("lines without listeners")
	}
}

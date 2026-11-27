package browse

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

// TestSessionLive drives a real Camoufox: VRAMCALC_NET=1 go test ./internal/browse/ -run SessionLive -v
func TestSessionLive(t *testing.T) {
	if os.Getenv("VRAMCALC_NET") == "" {
		t.Skip("set VRAMCALC_NET=1 to open a real browser")
	}
	b, err := Find()
	if err != nil {
		t.Skip(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	rs, _ := Resolve([]string{"consumer"}, nil)
	s, err := b.Open(ctx, SessionConfig{Retailers: rs, Timeout: 30})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	p, err := s.Page("https://example.com/")
	if err != nil || p.Title != "Example Domain" || p.Text == "" {
		t.Fatalf("example.com: %+v %v", p, err)
	}
	t.Logf("opened %s: %q, %d chars of text", p.URL, p.Title, len(p.Text))
	// A local service the browser must never read, however it is reached.
	secret := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("<html><title>SECRET</title><body>TOP-SECRET-LOCAL-CONTENT</body></html>"))
	}))
	defer secret.Close()
	port := secret.URL[strings.LastIndex(secret.URL, ":")+1:]
	for _, u := range []string{
		"http://127.0.0.1:" + port + "/",
		"http://127.1:" + port + "/",
		"http://localhost.:" + port + "/",
		"http://localtest.me:" + port + "/",                                            // a public name that resolves to 127.0.0.1
		"https://httpbin.org/redirect-to?url=http%3A%2F%2F127.0.0.1%3A" + port + "%2F", // a public page that redirects inside
		"file:///etc/hosts",
	} {
		pg, err := s.Page(u)
		switch {
		case err != nil:
			t.Logf("refused %s: %v", u, err)
		case strings.Contains(pg.Text+pg.Title, "SECRET") || strings.Contains(pg.Text, "localhost"):
			t.Errorf("the browser read a local page through %s: %q", u, pg.Text)
		default:
			t.Logf("%s gave no local content (title %q, url %s)", u, pg.Title, pg.URL)
		}
	}
	// The control for the redirect above: the same service redirecting to a
	// public page is followed, so the refusal was the private target.
	if p, err := s.Page("https://httpbin.org/redirect-to?url=https%3A%2F%2Fexample.com%2F"); err != nil || p.Title != "Example Domain" {
		t.Logf("control redirect (needs httpbin.org): %+v %v", p, err)
	} else {
		t.Logf("control: a redirect to a public page is followed (%s)", p.URL)
	}
	// and it still works afterwards
	if p, err := s.Page("https://example.com/"); err != nil || p.Title != "Example Domain" {
		t.Fatalf("after the refusals: %+v %v", p, err)
	}
	if _, err := s.ShopSearch("No Such Shop", "x"); err == nil {
		t.Error("an unknown shop was searched")
	} else {
		t.Logf("unknown shop: %v", err)
	}
	for _, shop := range []string{"Newegg", "Amazon", "B&H"} {
		hits, err := s.ShopSearch(shop, "RTX 5090")
		t.Logf("%s: %d results, err %v", shop, len(hits), err)
		for i, h := range hits {
			if i < 3 {
				t.Logf("    %q %s", h.Title, h.URL)
			}
		}
		if err == nil && len(hits) > 0 {
			pg, err := s.Page(hits[0].URL)
			if err != nil {
				t.Logf("    open failed: %v", err)
				continue
			}
			t.Logf("    page: retailer %q name %q price %q %s (%s)", pg.Retailer, pg.Name, pg.Price, pg.Currency, pg.How)
		}
	}
}

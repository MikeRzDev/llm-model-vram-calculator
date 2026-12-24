package quote

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"vramcalc/internal/browse"
)

// Two products of a shop that tells them apart in the query are two pages:
// each part gets the price of its own.
func TestApplyPagesKeepsProductParameters(t *testing.T) {
	pages := []browse.Page{
		{URL: "https://shop.example/product?id=1", Retailer: "Shop", Name: "GPU", Price: "300", Currency: "USD"},
		{URL: "https://shop.example/product?id=2", Retailer: "Shop", Name: "CPU", Price: "150", Currency: "USD"},
	}
	q := &Quote{Currency: "USD", Builds: []Build{{Parts: []Part{
		{Category: "GPU", Qty: 1, URL: "https://www.shop.example/product?utm_source=x&id=1"},
		{Category: "CPU", Qty: 1, URL: "https://shop.example/product?id=2"},
		{Category: "RAM", Qty: 1, UnitPrice: 90, URL: "https://shop.example/product?id=3"},
	}}}}
	applyPages(q, pages, Request{Live: &Live{}})
	p := q.Builds[0].Parts
	if p[0].UnitPrice != 300 || p[1].UnitPrice != 150 {
		t.Errorf("prices %v and %v, want 300 and 150", p[0].UnitPrice, p[1].UnitPrice)
	}
	if p[2].Live || p[2].UnitPrice != 90 {
		t.Errorf("a page that was never opened priced a part: %+v", p[2])
	}
}

func TestNotNewMatchesWords(t *testing.T) {
	for name, want := range map[string]bool{
		"Dell PSU 750W (Used)": true, "RTX 3090 refurbished": true, "GPU open-box": true, "Renewed SSD": true,
		"Case with diffused RGB fans": false, "Focused airflow cooler": false, "fused PDU": false,
	} {
		if got := notNew(browse.Listing{Name: name}); got != want {
			t.Errorf("notNew(%q) = %v", name, got)
		}
	}
	for cond, want := range map[string]bool{"https://schema.org/UsedCondition": true, "https://schema.org/RefurbishedCondition": true,
		"https://schema.org/DamagedCondition": true, "https://schema.org/NewCondition": false} {
		if got := notNew(browse.Listing{Condition: cond}); got != want {
			t.Errorf("notNew(%s) = %v", cond, got)
		}
	}
}

// A key goes to the host it was meant for and nowhere else.
func TestKeyStaysWithItsHost(t *testing.T) {
	t.Setenv("VRAMCALC_LLM_KEY", "")
	t.Setenv("ANTHROPIC_API_KEY", "vendor-secret")
	if c, _ := (LLM{URL: "http://api.anthropic.com/v1"}).Resolve(); c.APIKey != "" {
		t.Error("the vendor's key would travel over plain http")
	}

	var got string
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got += r.Header.Get("x-api-key") + r.Header.Get("Authorization")
		w.Write([]byte(`{"data":[]}`))
	}))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, strings.Replace(other.URL, "127.0.0.1", "localhost", 1), http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	be, err := New(LLM{Provider: "anthropic", URL: srv.URL, APIKey: "k", Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	be.(*httpBackend).listModels(context.Background())
	be.Complete(context.Background(), "s", "p")
	if got != "" {
		t.Errorf("a redirect took the key to another host: %q", got)
	}
}

// A reply cut at the token limit says so: "no JSON object in the reply"
// tells nobody what to change.
func TestReplyCutAtTokenLimit(t *testing.T) {
	for provider, body := range map[string]string{
		"openai":    `{"choices":[{"finish_reason":"length","message":{"content":"{\"country\":"}}]}`,
		"anthropic": `{"stop_reason":"max_tokens","content":[{"type":"text","text":"{\"country\":"}]}`,
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte(body)) }))
		be, _ := New(LLM{Provider: provider, URL: srv.URL, Model: "m"})
		_, err := Run(context.Background(), be, Request{Country: "MX"})
		srv.Close()
		if err == nil || !strings.Contains(err.Error(), "token limit") {
			t.Errorf("%s: err = %v", provider, err)
		}
	}
}

// Cancelling a quote ends the agent and what it started: a CLI that is a
// wrapper script leaves the real program running otherwise, and the quote
// waits for it.
func TestCancelStopsTheWholeAgent(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs sh")
	}
	dir := t.TempDir()
	done := filepath.Join(dir, "still-ran")
	script := "#!/bin/sh\n(sleep 3; touch '" + done + "') &\nwait\n"
	if err := os.WriteFile(filepath.Join(dir, "codex"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	be, err := New(LLM{Provider: "codex"})
	if err != nil {
		t.Fatal(err)
	}
	for name, call := range map[string]func(context.Context) error{
		"quote":  func(ctx context.Context) error { _, err := be.Complete(ctx, "s", "p"); return err },
		"models": func(ctx context.Context) error { _, err := CLIModels(ctx, "codex"); return err },
	} {
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		start := time.Now()
		err := call(ctx)
		cancel()
		if err == nil || !strings.Contains(err.Error(), "timed out") || time.Since(start) > 2*time.Second {
			t.Errorf("%s: err = %v after %v", name, err, time.Since(start).Round(time.Millisecond))
		}
	}
	time.Sleep(3500 * time.Millisecond)
	if _, err := os.Stat(done); err == nil {
		t.Error("the agent's child went on after the quote was cancelled")
	}
}

func TestSettingsSave(t *testing.T) {
	p := filepath.Join(t.TempDir(), "dir", "config.json")
	t.Setenv("VRAMCALC_CONFIG", p)
	if _, err := (Settings{Country: "Mexico"}).Save(); err != nil {
		t.Fatal(err)
	}
	os.Chmod(p, 0o644) // written by an editor, say; it can hold a proxy password
	want := Settings{Country: "Germany", LivePrices: LivePrices{Proxy: "http://u:p@h:1"}}
	if _, err := want.Save(); err != nil {
		t.Fatal(err)
	}
	if got, err := LoadSettings(); err != nil || got.Country != "Germany" || got.LivePrices.Proxy != want.LivePrices.Proxy {
		t.Errorf("loaded %+v, %v", got, err)
	}
	if st, _ := os.Stat(p); runtime.GOOS != "windows" && st.Mode().Perm() != 0o600 {
		t.Errorf("mode %v, want 0600", st.Mode().Perm())
	}
	if es, _ := os.ReadDir(filepath.Dir(p)); len(es) != 1 {
		t.Errorf("left %d files behind", len(es))
	}
}

// Names and notes come from web pages and models; none may steer the
// terminal, or be cut in the middle of a character.
func TestTextIsSafeToPrint(t *testing.T) {
	q := &Quote{Country: "MX", Currency: "MXN", Builds: []Build{{Target: "cheapest", Title: "a\x1b]0;pwned\ab",
		Parts: []Part{{Category: "GPU", Item: "RTX\x1b[2J 5090", Qty: 1, UnitPrice: 1}}}}, Notes: []string{"x\x1b[31my"}}
	if out := q.String(); strings.ContainsAny(out, "\x1b\a") {
		t.Errorf("control characters reach the terminal: %q", out)
	}
	var said string
	(&toolbox{emit: func(a Activity) { said = a.Text }}).say("price", "RTX\x1b[2J 5090")
	if strings.Contains(said, "\x1b") {
		t.Errorf("activity: %q", said)
	}
	for n := 5; n < 12; n++ {
		if s := truncate("Kühler™ für Prozessoren", n); !utf8.ValidString(s) {
			t.Errorf("truncate to %d: %q", n, s)
		}
	}
	if s := snippet([]byte(strings.Repeat("é", 300) + "x")); !utf8.ValidString(s) {
		t.Errorf("snippet cuts a character")
	}
	if s := snippet([]byte("x" + strings.Repeat("é", 300))); !utf8.ValidString(s) {
		t.Errorf("snippet cuts a character")
	}
}

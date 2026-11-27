package quote

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

const sample = `{"country":"Mexico","currency":"MXN","price_basis":"model knowledge","quotes":[
 {"target":"cheapest","tier":"expert_offload","title":"Budget MoE box","parts":[
   {"category":"GPU","item":"RTX 3060 12GB","qty":1,"unit_price":"$6,499.00"},
   {"category":"RAM","item":"2x32GB DDR5","qty":2,"unit_price":2100}],
  "total":1,"expected_speed":"~20 tokens/s"},
 {"target":"full_gpu","tier":"full_gpu","title":"4090 box","parts":[{"category":"GPU","item":"RTX 4090","unit_price":45000}],"total":45000}]}`

func TestParse(t *testing.T) {
	for name, reply := range map[string]string{
		"bare":   sample,
		"fenced": "Here you go:\n```json\n" + sample + "\n```\nEnjoy {not json}",
		"think":  "<think>maybe {\"quotes\": []} hmm</think>" + sample,
	} {
		q, err := Parse(reply)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(q.Builds) != 2 || q.Currency != "MXN" {
			t.Fatalf("%s: %+v", name, q)
		}
		// Total recomputed from parts: 6499 + 2×2100.
		if got := float64(q.Builds[0].Total); got != 10699 {
			t.Errorf("%s: total = %v", name, got)
		}
		if q.Builds[1].Parts[0].Qty != 1 {
			t.Errorf("%s: missing qty not defaulted to 1", name)
		}
	}
	if _, err := Parse("I cannot help with that."); err == nil {
		t.Error("prose parsed as a quote")
	}
	if _, err := Parse(`{"country":"x","quotes":[]}`); err == nil {
		t.Error("empty quotes accepted")
	}
}

func TestNum(t *testing.T) {
	for in, want := range map[string]float64{
		`12`: 12, `"1,299.50"`: 1299.5, `"$45"`: 45, `"45,50"`: 45.5, `"1.299,50 €"`: 1299.5, `"12,345"`: 12345, `null`: 0,
	} {
		var n Num
		if err := json.Unmarshal([]byte(in), &n); err != nil || float64(n) != want {
			t.Errorf("%s -> %v (%v), want %v", in, float64(n), err, want)
		}
	}
}

func TestEndpoints(t *testing.T) {
	cases := []struct{ provider, in, chat, models string }{
		{"openai", "http://localhost:8080", "http://localhost:8080/v1/chat/completions", "http://localhost:8080/v1/models"},
		{"openai", "http://localhost:11434/v1/", "http://localhost:11434/v1/chat/completions", "http://localhost:11434/v1/models"},
		{"openai", "http://h:1234/v1/chat/completions", "http://h:1234/v1/chat/completions", "http://h:1234/v1/models"},
		{"openai", "https://x.example/v1beta/openai", "https://x.example/v1beta/openai/chat/completions", "https://x.example/v1beta/openai/models"},
		{"anthropic", "http://localhost:8080", "http://localhost:8080/v1/messages", "http://localhost:8080/v1/models"},
		{"anthropic", "https://api.anthropic.com/v1/messages", "https://api.anthropic.com/v1/messages", "https://api.anthropic.com/v1/models"},
	}
	for _, c := range cases {
		u, _ := url.Parse(c.in)
		chat, models := endpoints(c.provider, u)
		if chat != c.chat || models != c.models {
			t.Errorf("%s %s -> %s, %s", c.provider, c.in, chat, models)
		}
	}
}

func TestResolve(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "vendor-secret")
	t.Setenv("VRAMCALC_LLM_KEY", "")
	c, err := LLM{URL: "http://localhost:8080/v1"}.Resolve()
	if err != nil || c.Provider != "openai" {
		t.Fatalf("%+v %v", c, err)
	}
	if c.APIKey != "" {
		t.Error("vendor key sent to a local endpoint")
	}
	c, _ = LLM{URL: "https://api.openai.com/v1"}.Resolve()
	if c.APIKey != "vendor-secret" {
		t.Error("vendor key not used for the vendor's own host")
	}
	c, _ = LLM{URL: "http://localhost:8080/v1/messages"}.Resolve()
	if c.Provider != "anthropic" {
		t.Errorf("provider from /messages URL = %s", c.Provider)
	}
	if _, err := (LLM{}).Resolve(); err == nil {
		t.Error("empty config accepted")
	}
	if _, err := (LLM{Provider: "bard"}).Resolve(); err == nil {
		t.Error("unknown provider accepted")
	}
}

func TestOpenAIBackendRepairs(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Write([]byte(`{"data":[{"id":"qwen3:8b"}]}`))
		case "/v1/chat/completions":
			calls++
			var body struct {
				Model    string `json:"model"`
				Messages []struct{ Role, Content string }
			}
			json.NewDecoder(r.Body).Decode(&body)
			if body.Model != "qwen3:8b" {
				t.Errorf("model = %q, want discovered qwen3:8b", body.Model)
			}
			if r.Header.Get("Authorization") != "Bearer k" {
				t.Errorf("auth header = %q", r.Header.Get("Authorization"))
			}
			content := "Sure! Here is a quote: (no json)"
			if calls == 2 {
				if n := len(body.Messages); n != 4 || body.Messages[0].Role != "system" || body.Messages[2].Role != "assistant" {
					t.Errorf("repair turn messages = %+v", body.Messages)
				}
				content = sample
			}
			json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": content}}}})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	be, err := New(LLM{Provider: "openai", URL: srv.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	q, err := Run(context.Background(), be, Request{Country: "Mexico"})
	if err != nil {
		t.Fatal(err)
	}
	if calls != 2 || len(q.Builds) != 2 || !strings.Contains(q.Backend, "qwen3:8b") {
		t.Errorf("calls %d, quote %+v", calls, q)
	}
}

func TestAnthropicBackend(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("anthropic-version") == "" || r.Header.Get("x-api-key") != "k" {
			t.Errorf("headers: %v", r.Header)
		}
		var body struct {
			System    string `json:"system"`
			MaxTokens int    `json:"max_tokens"`
			Messages  []struct{ Role, Content string }
		}
		json.NewDecoder(r.Body).Decode(&body)
		if body.System == "" || body.MaxTokens == 0 || len(body.Messages) != 1 || body.Messages[0].Role != "user" {
			t.Errorf("body: %+v", body)
		}
		if !strings.Contains(body.Messages[0].Content, "cannot browse") {
			t.Error("HTTP backend prompt should say it cannot browse")
		}
		json.NewEncoder(w).Encode(map[string]any{
			"stop_reason": "end_turn",
			"content":     []any{map[string]string{"type": "text", "text": sample}},
		})
	}))
	defer srv.Close()
	be, err := New(LLM{Provider: "anthropic", URL: srv.URL, Model: "local", APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	q, err := Run(context.Background(), be, Request{Country: "Mexico"})
	if err != nil || len(q.Builds) != 2 {
		t.Fatalf("%v %+v", err, q)
	}
}

func TestHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"model not loaded"}`, http.StatusServiceUnavailable)
	}))
	defer srv.Close()
	be, _ := New(LLM{Provider: "openai", URL: srv.URL, Model: "m"})
	if _, err := Run(context.Background(), be, Request{Country: "MX"}); err == nil || !strings.Contains(err.Error(), "model not loaded") {
		t.Errorf("err = %v", err)
	}
}

func TestClaudeResult(t *testing.T) {
	events := `[{"type":"system","subtype":"init"},{"type":"assistant"},{"type":"result","is_error":false,"result":"{\"ok\":true}"}]`
	if s, err := claudeResult([]byte(events)); err != nil || s != `{"ok":true}` {
		t.Errorf("%q %v", s, err)
	}
	if s, err := claudeResult([]byte(`{"type":"result","result":"x"}`)); err != nil || s != "x" {
		t.Errorf("single object: %q %v", s, err)
	}
	if _, err := claudeResult([]byte(`{"type":"result","is_error":true,"result":"rate limited"}`)); err == nil {
		t.Error("error result accepted")
	}
}

func TestMoney(t *testing.T) {
	for v, want := range map[float64]string{1234567: "1,234,567 MXN", 45.5: "45.50 MXN", 999: "999 MXN"} {
		if got := Money(v, "MXN"); got != want {
			t.Errorf("Money(%v) = %q, want %q", v, got, want)
		}
	}
}

func TestRenderLinks(t *testing.T) {
	q, err := Parse(`{"currency":"MXN","quotes":[{"target":"cheapest","title":"x","parts":[
	  {"category":"GPU","item":"RTX 3060","qty":2,"unit_price":6000,"source":"[Shop MX](https://shop.example/p?id=1)"}]}],
	  "notes":["see [bench](https://b.example/x)"]}`)
	if err != nil {
		t.Fatal(err)
	}
	q.Backend = "test"
	out := q.String()
	for _, want := range []string{"12,000", "2× RTX 3060 [1]", "[1] Shop MX (https://shop.example/p?id=1)", "see bench (https://b.example/x)", "12,000 MXN"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}

func TestProbe(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("probe hit %s; it must not call the chat endpoint", r.URL.Path)
		}
		w.Write([]byte(`{"data":[{"id":"a"},{"id":"b"}]}`))
	}))
	defer srv.Close()
	info, ids, err := Probe(context.Background(), LLM{URL: srv.URL})
	if err != nil || len(ids) != 2 || !strings.Contains(info, "2 model") {
		t.Errorf("%q %v %v", info, ids, err)
	}
	if _, _, err := Probe(context.Background(), LLM{URL: "http://127.0.0.1:1"}); err == nil {
		t.Error("unreachable endpoint probed fine")
	}
}

func TestNumLocalesAndRemarks(t *testing.T) {
	for in, want := range map[string]float64{
		`"1,299.00"`: 1299, `"1.299,50 €"`: 1299.5, `"1299 (2 units)"`: 1299, `"Rs. 54,990"`: 54990,
		`"1.299"`: 1299, `"45,5"`: 45.5, `"1.299.000"`: 1299000, `"Fr. 1'299.50"`: 1299.5,
		`1299.5`: 1299.5, `null`: 0, `""`: 0, `"n/a"`: 0,
	} {
		var n Num
		if err := json.Unmarshal([]byte(in), &n); err != nil || float64(n) != want {
			t.Errorf("Num(%s) = %v (%v), want %v", in, float64(n), err, want)
		}
	}
}

func TestTotalLeavesUnpricedPartsOut(t *testing.T) {
	b := Build{Parts: []Part{{Item: "GPU", Qty: 2, UnitPrice: 1500}, {Item: "Case"}}}
	b.normalize()
	if b.Total != 3000 || b.Unpriced != 1 {
		t.Errorf("total %v, unpriced %d", b.Total, b.Unpriced)
	}
	if got := Money(12999.5, "USD"); got != "12,999.50 USD" {
		t.Errorf("Money keeps cents above 10,000: %q", got)
	}
}

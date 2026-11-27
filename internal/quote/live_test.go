package quote

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"vramcalc/internal/browse"
)

type fakeShop struct{ req browse.Request }

func (f *fakeShop) Lookup(_ context.Context, req browse.Request, progress func(int, int)) ([]browse.Result, error) {
	f.req = req
	var out []browse.Result
	for _, j := range req.Jobs {
		r := browse.Result{ID: j.ID}
		switch {
		case strings.Contains(j.Query, "4060"):
			r.Listings = []browse.Listing{
				{Retailer: "Amazon", Name: "MSI GeForce RTX 4060 Ventus 2X 8G", Price: "$299.99", URL: "https://www.amazon.com/dp/B0C7W8GZMJ"},
				{Retailer: "eBay", Name: "MSI RTX 4060 Ventus (used)", Price: "US $199.00", Condition: "https://schema.org/UsedCondition", URL: "https://www.ebay.com/itm/1"},
			}
		case strings.Contains(j.Query, "Ryzen"):
			r.Listings = []browse.Listing{{Retailer: "CDW", Name: "AMD Ryzen 5 7600", Price: "COP 900,000", URL: "https://www.cdw.com/product/x/1"}}
			r.Blocked = []string{"Best Buy"}
		}
		out = append(out, r)
	}
	if progress != nil {
		progress(len(req.Jobs), len(req.Jobs))
	}
	return out, nil
}

func TestLivePrices(t *testing.T) {
	draft := `{"country":"United States","currency":"USD","price_basis":"estimates","quotes":[
	  {"target":"cheapest","tier":"full_gpu","title":"a","parts":[
	    {"category":"GPU","item":"RTX 4060 8GB","qty":1,"unit_price":350,"query":"MSI RTX 4060 Ventus 2X 8GB"},
	    {"category":"CPU","item":"Ryzen 5 7600","qty":1,"unit_price":200,"query":"AMD Ryzen 5 7600"},
	    {"category":"Case","item":"Some case","qty":1,"unit_price":80}]},
	  {"target":"full_gpu","tier":"full_gpu","title":"b","parts":[
	    {"category":"GPU","item":"RTX 4060 8GB","qty":2,"unit_price":350,"query":"MSI RTX 4060 Ventus 2X 8GB"}]}]}`
	var prompts []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Messages []struct{ Content string } }
		json.NewDecoder(r.Body).Decode(&body)
		prompt := body.Messages[len(body.Messages)-1].Content
		prompts = append(prompts, prompt)
		reply := draft
		if strings.Contains(prompt, "Match each part") {
			// j0 -> the Amazon listing; j1 -> the CDW one (wrong currency);
			// a pick for another part's listing must be ignored.
			reply = `{"picks":[{"part":"j0","listing":"L0"},{"part":"j1","listing":"L1"},{"part":"j2","listing":"L0"}]}`
		}
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": reply}}}})
	}))
	defer srv.Close()
	be, _ := New(LLM{Provider: "openai", URL: srv.URL, Model: "m"})
	shop := &fakeShop{}
	var stages []string
	q, err := Run(context.Background(), be, Request{Country: "United States", Buyer: "enterprise", Today: time.Date(2026, 11, 26, 0, 0, 0, 0, time.UTC),
		Live:     &Live{Browser: shop, Retailers: []browse.Retailer{{Name: "Amazon", Currency: "USD"}, {Name: "CDW", Currency: "USD"}}},
		Progress: func(s string) { stages = append(stages, s) }})
	if err != nil {
		t.Fatal(err)
	}
	if len(shop.req.Jobs) != 3 { // the GPU is shared by both builds: one lookup
		t.Errorf("jobs = %+v", shop.req.Jobs)
	}
	if !strings.Contains(prompts[0], "enterprise") || !strings.Contains(prompts[0], `"query"`) {
		t.Error("draft prompt lacks the enterprise rules or the query field")
	}
	if !strings.Contains(prompts[1], "never pick used") {
		t.Error("pick prompt lacks the enterprise rule")
	}
	if strings.Contains(prompts[1], "(used)") {
		t.Error("used listing offered to an enterprise buyer")
	}
	gpu := q.Builds[0].Parts[0]
	if !gpu.Live || float64(gpu.UnitPrice) != 299.99 || gpu.URL != "https://www.amazon.com/dp/B0C7W8GZMJ" || gpu.Source != "Amazon" {
		t.Errorf("GPU not live-priced from the page: %+v", gpu)
	}
	if g2 := q.Builds[1].Parts[0]; !g2.Live || float64(q.Builds[1].Total) != 599.98 {
		t.Errorf("shared GPU in the second build: %+v total %v", g2, q.Builds[1].Total)
	}
	if cpu := q.Builds[0].Parts[1]; cpu.Live || float64(cpu.UnitPrice) != 200 {
		t.Errorf("COP listing applied to a USD quote: %+v", cpu)
	}
	if c := q.Builds[0].Parts[2]; c.Live {
		t.Errorf("listing from another part applied: %+v", c)
	}
	notes := strings.Join(q.Notes, " ")
	if !strings.Contains(notes, "Best Buy refused automated access") || !strings.Contains(notes, "COP") {
		t.Errorf("notes: %s", notes)
	}
	if !strings.Contains(q.PriceBasis, "live prices for 2 of 4 parts from Amazon") {
		t.Errorf("price basis: %s", q.PriceBasis)
	}
	if out := q.String(); !strings.Contains(out, "≈200") || !strings.Contains(out, "Amazon https://www.amazon.com/dp/B0C7W8GZMJ") {
		t.Errorf("render:\n%s", out)
	}
	if len(stages) < 3 {
		t.Errorf("progress: %v", stages)
	}
}

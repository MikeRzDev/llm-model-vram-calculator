package estimate

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"vramcalc/internal/gguf"
	"vramcalc/internal/model"
)

// kvFixture is one real model: its GGUF metadata and what llama.cpp allocates.
type kvFixture struct {
	Repo     string           `json:"repo"`
	Arch     string           `json:"architecture"`
	Verified string           `json:"verified"`
	Metadata map[string]any   `json:"metadata"`
	Total    int64            `json:"total_bytes"`
	Parts    map[string]int64 `json:"parts"`
}

// ggufValue converts decoded JSON into the types the GGUF reader produces.
func ggufValue(v any) any {
	switch x := v.(type) {
	case float64:
		if x == float64(int64(x)) {
			return int64(x)
		}
		return x
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = ggufValue(e)
		}
		return out
	}
	return v
}

// TestKVFixtures checks the KV cache / recurrent state estimate against what
// llama.cpp allocates for the metadata of real models (testdata/kv_fixtures.json).
func TestKVFixtures(t *testing.T) {
	raw, err := os.ReadFile("testdata/kv_fixtures.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Fixtures []kvFixture `json:"fixtures"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Fixtures) < 20 {
		t.Fatalf("only %d fixtures", len(doc.Fixtures))
	}
	for _, fx := range doc.Fixtures {
		md := map[string]any{"general.architecture": fx.Arch}
		for k, v := range fx.Metadata {
			md[k] = ggufValue(v)
		}
		a := model.ArchFromGGUF(&gguf.File{Metadata: md})
		kv := EstimateKV(a, Options{Context: 32768, Parallel: 1, KVType: f16(), UBatch: 512})
		if kv.TotalBytes != fx.Total {
			t.Errorf("%s (%s, %s): %.1f MiB, llama.cpp allocates %.1f MiB %v [%s]", fx.Repo, fx.Arch, strings.SplitN(fx.Verified, " ", 3)[0],
				float64(kv.TotalBytes)/miB, float64(fx.Total)/miB, fx.Parts, kv.Method)
		}
		var sum int64
		for _, b := range kv.PerLayer {
			sum += b
		}
		if sum != kv.TotalBytes {
			t.Errorf("%s: per-layer sum %d != total %d", fx.Repo, sum, kv.TotalBytes)
		}
	}
}

// TestKVConfigFixtures does the same from config.json excerpts of real
// checkpoints (the safetensors path).
func TestKVConfigFixtures(t *testing.T) {
	raw, err := os.ReadFile("testdata/kv_fixtures.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Configs []struct {
			Repo       string          `json:"repo"`
			Config     json.RawMessage `json:"config"`
			Total      int64           `json:"total_bytes"`
			MaxContext int             `json:"max_context"`
		} `json:"configs"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Configs) < 5 {
		t.Fatalf("only %d config fixtures", len(doc.Configs))
	}
	for _, fx := range doc.Configs {
		a, err := model.ArchFromConfig(fx.Config)
		if err != nil {
			t.Fatalf("%s: %v", fx.Repo, err)
		}
		kv := EstimateKV(a, Options{Context: 32768, Parallel: 1, KVType: f16(), UBatch: 512})
		if kv.TotalBytes != fx.Total {
			t.Errorf("%s: %.1f MiB, llama.cpp allocates %.1f MiB [%s]", fx.Repo, float64(kv.TotalBytes)/miB, float64(fx.Total)/miB, kv.Method)
		}
		if fx.MaxContext > 0 && a.MaxContext != fx.MaxContext {
			t.Errorf("%s: max context %d, want %d", fx.Repo, a.MaxContext, fx.MaxContext)
		}
	}
}

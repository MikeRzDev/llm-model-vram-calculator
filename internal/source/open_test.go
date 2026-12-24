package source

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"vramcalc/internal/hf"
)

// Without its config.json a checkpoint gets no KV cache, so a config that
// could not be fetched has to stop the estimate, not shrink it.
func TestOpenReportsUnreadableConfig(t *testing.T) {
	status := http.StatusForbidden
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.Contains(r.URL.Path, "/tree/"):
			w.Write([]byte(`[{"type":"file","path":"config.json","size":10},{"type":"file","path":"model.safetensors","size":10}]`))
		case strings.HasPrefix(r.URL.Path, "/api/models/"):
			w.Write([]byte(`{"id":"o/m"}`))
		case status == http.StatusOK:
			w.Write([]byte(`{"num_hidden_layers":2}`))
		default:
			w.WriteHeader(status)
		}
	}))
	defer srv.Close()
	c := hf.NewClient("")
	c.Endpoint = srv.URL
	ref := hf.Ref{Repo: "o/m", Revision: "main"}
	if _, err := Open(context.Background(), c, ref, nil); err == nil || !strings.Contains(err.Error(), "config.json") {
		t.Errorf("err = %v, want one about config.json", err)
	}
	status = http.StatusOK
	if r, err := Open(context.Background(), c, ref, nil); err != nil || r.Arch == nil || r.Arch.Layers != 2 {
		t.Errorf("Open = %+v, %v", r, err)
	}
}

// "Q4_K_M" is the plain quant when the repo has it and a UD- one too.
func TestFindVariantPrefersExactName(t *testing.T) {
	r := &Repo{Files: []hf.File{f("M-UD-Q4_K_M.gguf", 40), f("M-Q4_K_M.gguf", 41), f("M-UD-Q2_K.gguf", 20)}}
	r.group()
	for q, want := range map[string]string{"q4_k_m": "Q4_K_M", "UD-Q4_K_M": "UD-Q4_K_M", "Q2_K": "UD-Q2_K"} {
		if v, err := r.FindVariant(q); err != nil || v.Name != want {
			t.Errorf("FindVariant(%s) = %+v, %v, want %s", q, v, err, want)
		}
	}
}

// File names go to the terminal, so one with control characters (an escape
// sequence) is not offered as a variant.
func TestGroupSkipsControlCharacters(t *testing.T) {
	r := &Repo{Files: []hf.File{f("M-Q4_K_M.gguf", 40), f("\x1b[2J\x1b]0;x\a/M.gguf", 50), f("a/mmproj-\x1b[31m.gguf", 5)}}
	r.group()
	if len(r.Variants) != 1 || len(r.Extras) != 0 {
		t.Errorf("variants %d, extras %d, want 1 and 0", len(r.Variants), len(r.Extras))
	}
}

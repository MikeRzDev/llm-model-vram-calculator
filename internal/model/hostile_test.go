package model

import (
	"fmt"
	"testing"

	"vramcalc/internal/gguf"
)

// A layer count no model has makes the architecture unknown; it used to be
// allocated, or to panic when negative.
func TestImplausibleLayerCount(t *testing.T) {
	for _, n := range []int64{-1, maxLayers + 1, 1 << 40, -1 << 63} {
		a := ArchFromGGUF(&gguf.File{Metadata: map[string]any{
			"general.architecture": "llama", "llama.block_count": n, "llama.attention.head_count": int64(8),
			"llama.full_attention_interval": int64(4)}})
		if a.Layers != 0 {
			t.Errorf("GGUF block_count %d: %d layers", n, a.Layers)
		}
	}
	for _, n := range []string{"-1", "1e12", "1e300", "-1e300"} {
		a, err := ArchFromConfig([]byte(fmt.Sprintf(
			`{"model_type":"x","num_hidden_layers":%s,"num_attention_heads":8,"hidden_size":64,"full_attention_interval":4}`, n)))
		if err != nil || a.Layers != 0 {
			t.Errorf("config num_hidden_layers %s: %+v, %v", n, a, err)
		}
	}
}

// The architecture name is printed as it is, so it must not carry an escape
// sequence to the terminal.
func TestModelTypeIsPrintable(t *testing.T) {
	name := "ll\x1b[2Jama"
	if got := ArchFromGGUF(&gguf.File{Metadata: map[string]any{"general.architecture": name}}).ModelType; got != "ll[2Jama" {
		t.Errorf("GGUF: %q", got)
	}
	if a, err := ArchFromConfig([]byte(`{"model_type":"ll\u001b[2Jama"}`)); err != nil || a.ModelType != "ll[2Jama" {
		t.Errorf("config: %+v, %v", a, err)
	}
}

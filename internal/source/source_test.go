package source

import (
	"testing"

	"vramcalc/internal/hf"
)

func f(p string, size int64) hf.File { return hf.File{Type: "file", Path: p, Size: size} }

func TestGroupUnslothLayout(t *testing.T) {
	r := &Repo{Files: []hf.File{
		f("README.md", 1),
		f("UD-IQ1_S/M-UD-IQ1_S-00001-of-00002.gguf", 5),
		f("UD-IQ1_S/M-UD-IQ1_S-00002-of-00002.gguf", 100),
		f("UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf", 5),
		f("UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf", 300),
		f("dspark-M-Q8_0.gguf", 8),
		f("dspark/dspark-M-BF16.gguf", 9),
		f("engram/M-engram-Q6_K.gguf_file", 160),
		f("engram/set_split.py", 1),
		f("imatrix_unsloth.gguf_file", 1),
		f("mmproj-BF16.gguf", 2),
		f("mmproj-F16.gguf", 2),
	}}
	r.group()
	if len(r.Variants) != 2 {
		t.Fatalf("variants = %d", len(r.Variants))
	}
	if r.Variants[0].Name != "UD-IQ1_S" || r.Variants[0].Bytes != 105 || len(r.Variants[0].Files) != 2 {
		t.Errorf("variant 0 = %+v", r.Variants[0])
	}
	if r.Variants[1].Name != "UD-Q4_K_XL" {
		t.Errorf("variant 1 = %s", r.Variants[1].Name)
	}
	if n := len(r.ExtrasOf(ExtraMMProj)); n != 2 {
		t.Errorf("mmproj extras = %d", n)
	}
	if n := len(r.ExtrasOf(ExtraDraft)); n != 2 {
		t.Errorf("draft extras = %d", n)
	}
	if l := r.ExtrasOf(ExtraLookup); len(l) != 1 || l[0].Name != "Q6_K" {
		t.Errorf("lookup extras = %+v", l)
	}
	if v, err := r.FindVariant("q4_k_xl"); err != nil || v.Name != "UD-Q4_K_XL" {
		t.Errorf("FindVariant: %v %v", v, err)
	}
}

func TestGroupFlatAndSafetensors(t *testing.T) {
	r := &Repo{Files: []hf.File{
		f("M-Q4_K_M.gguf", 40),
		f("M-Q8_0.gguf", 80),
		f("M-Q4_0_4_4.gguf", 41),
		f("model-00001-of-00002.safetensors", 50),
		f("model-00002-of-00002.safetensors", 50),
		f("consolidated.safetensors", 100),
		f("original/model.safetensors", 100),
	}}
	r.group()
	names := []string{}
	for _, v := range r.Variants {
		names = append(names, v.Name)
	}
	want := []string{"safetensors", "safetensors (original)", "Q4_K_M", "Q4_0_4_4", "Q8_0"}
	if len(names) != len(want) {
		t.Fatalf("variants = %v", names)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Fatalf("variants = %v, want %v", names, want)
		}
	}
	if r.Variants[0].Bytes != 100 { // consolidated.safetensors dropped
		t.Errorf("root checkpoint bytes = %d", r.Variants[0].Bytes)
	}
	if _, err := r.FindVariant("q4"); err == nil {
		t.Error("ambiguous quant should error")
	}
}

func TestGroupMTP(t *testing.T) {
	// Gemma 4 layout: MTP heads next to the model, in the root and in MTP/.
	r := &Repo{Files: []hf.File{
		f("gemma-4-E2B-it-Q4_K_M.gguf", 2963),
		f("gemma-4-E2B-it-Q8_0.gguf", 4814),
		f("mtp-gemma-4-E2B-it.gguf", 93),
		f("MTP/mtp-gemma-4-E2B-it-Q8_0.gguf", 93),
		f("MTP/mtp-gemma-4-E2B-it-BF16.gguf", 162),
		f("mmproj-F16.gguf", 940),
	}}
	r.group()
	if len(r.Variants) != 2 || len(r.ExtrasOf(ExtraDraft)) != 3 {
		t.Fatalf("variants %d, drafts %d", len(r.Variants), len(r.ExtrasOf(ExtraDraft)))
	}
	if v, err := r.FindVariant("Q8_0"); err != nil || v.Bytes != 4814 {
		t.Errorf("FindVariant(Q8_0): %v %v", v, err)
	}

	// Whole models that include MTP layers are models, not add-ons.
	r = &Repo{Files: []hf.File{
		f("Qwen3.8-27B-NVFP4-MTP-LOW.gguf", 14815),
		f("Qwen3.8-27B-NVFP4-MTP-HIGH.gguf", 16757),
		f("mmproj-BF16.gguf", 888),
	}}
	r.group()
	if len(r.Variants) != 2 || len(r.ExtrasOf(ExtraDraft)) != 0 {
		t.Fatalf("MTP models: variants %d, drafts %d", len(r.Variants), len(r.ExtrasOf(ExtraDraft)))
	}

	// A small file with the marker in the middle, next to a big model, is an add-on.
	r = &Repo{Files: []hf.File{f("M-Q4_K_M.gguf", 4000), f("M-mtp-Q8_0.gguf", 90)}}
	r.group()
	if len(r.Variants) != 1 || len(r.ExtrasOf(ExtraDraft)) != 1 {
		t.Fatalf("mid marker: variants %d, drafts %d", len(r.Variants), len(r.ExtrasOf(ExtraDraft)))
	}
}

func TestDuplicateLabelsKeepCleanNames(t *testing.T) {
	r := &Repo{Files: []hf.File{f("a/M-Q8_0.gguf", 10), f("a/N-Q8_0.gguf", 20), f("a/N-Q4_0.gguf", 5)}}
	r.group()
	for _, v := range r.Variants {
		if len(v.Name) > 5 && v.Name[len(v.Name)-5:] == ".gguf" {
			t.Errorf("variant name keeps its extension: %q", v.Name)
		}
	}
	if _, err := r.FindVariant("M-Q8_0"); err != nil {
		t.Errorf("FindVariant(M-Q8_0): %v", err)
	}
}

package calc

import (
	"strings"
	"testing"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/model"
	"vramcalc/internal/source"
)

func TestYaRNCeilingAndCommand(t *testing.T) {
	// Qwen3-30B-A3B: trained for 40,960 tokens, 131,072 with YaRN 4x over 32,768.
	a := &model.Arch{MaxContext: 40960, RopeTheta: 1000000, YaRN: &model.YaRN{Factor: 4, OrigContext: 32768}}
	if got := ContextCeiling(a); got != 131072 {
		t.Errorf("ContextCeiling = %d, want 131072", got)
	}
	if got := MaxContextLimit(a); got != 40960 {
		t.Errorf("MaxContextLimit = %d, want the trained 40960", got)
	}
	// A file already extended (the -128K GGUF) offers nothing more.
	if got := YaRNContext(&model.Arch{MaxContext: 131072, YaRN: a.YaRN}); got != 0 {
		t.Errorf("YaRNContext of an extended file = %d, want 0", got)
	}

	gguf := Input{Repo: &source.Repo{Ref: hf.Ref{Repo: "unsloth/Qwen3-30B-A3B-GGUF"}}, Variant: &source.Variant{Name: "Q4_K_M", Format: source.FormatGGUF}, Arch: a}
	st := Input{Repo: &source.Repo{Ref: hf.Ref{Repo: "Qwen/Qwen3-30B-A3B"}}, Variant: &source.Variant{Format: source.FormatSafetensors}, Arch: a}
	// vLLM 0.35 has no --rope-scaling; its docs/features/context_extension.md
	// gives this form, base frequency included.
	for _, tc := range []struct {
		in        Input
		ctx       int
		want, not string
	}{
		{gguf, 32768, "", "--rope-scaling"},
		{gguf, 40960, "", "--rope-scaling"},
		{gguf, 65536, "-c 65536 -np 1 --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 32768", ""}, // the factor cut to what it needs
		{gguf, 131072, "--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768", ""},
		{gguf, 262144, "", "--rope-scaling"}, // past what the card documents
		{st, 131072, `--max-model-len 131072 --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":32768,"rope_theta":1000000}}'`, "--rope-scaling"},
	} {
		s := Settings{Context: tc.ctx, Parallel: 1, KVType: estimate.KVType{Name: "f16"}}
		s.HW.VRAM, s.HW.GPUs = 80*G, 1
		cmd := command(tc.in, s, Result{})
		if tc.want != "" && !strings.Contains(cmd, tc.want) {
			t.Errorf("%d tokens: %q lacks %q", tc.ctx, cmd, tc.want)
		}
		if tc.not != "" && strings.Contains(cmd, tc.not) {
			t.Errorf("%d tokens: %q has %q", tc.ctx, cmd, tc.not)
		}
	}
}

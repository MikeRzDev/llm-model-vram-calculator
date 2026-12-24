package calc

import (
	"strings"
	"testing"

	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
	"vramcalc/internal/source"
)

// vLLM's --cpu-offload-gb is "the space in GiB to offload to CPU, per GPU"
// (vllm/config/offload.py).
func TestVLLMOffloadIsPerGPU(t *testing.T) {
	in := Input{Repo: &source.Repo{Ref: hf.Ref{Repo: "o/m"}}, Variant: &source.Variant{Format: source.FormatSafetensors}, Arch: &model.Arch{}}
	for _, c := range []struct {
		gpus  int
		total int64
		want  string
	}{
		{1, 30 * G, " --cpu-offload-gb 6"},
		{1, 24*G + 1, " --cpu-offload-gb 1"},
		{4, 104 * G, " --cpu-offload-gb 2"},
		{4, 97 * G, " --cpu-offload-gb 1"},
	} {
		cap := int64(c.gpus) * 24 * G
		cmd := command(in, Settings{Context: 4096, Parallel: 1, HW: hw.Hardware{VRAM: cap, GPUs: c.gpus}},
			Result{Total: c.total, Plan: planner.Plan{Verdict: planner.FitsOffload, VRAMCap: cap}})
		if !strings.HasSuffix(cmd, c.want) {
			t.Errorf("%d GPUs, %d bytes: %q, want %q", c.gpus, c.total, cmd, c.want)
		}
	}
}

// Names in the suggested command come from the repo, and the command is
// there to be pasted into a shell.
func TestCommandQuotesRepoNames(t *testing.T) {
	in := Input{Repo: &source.Repo{Ref: hf.Ref{Repo: "o/m"}}, Variant: &source.Variant{Name: "Q4$(id)", Format: source.FormatGGUF}, Arch: &model.Arch{}}
	s := Settings{Context: 4096, Parallel: 1, LookupAlt: &source.Extra{Path: "engram/a b's.gguf"}, Draft: &source.Extra{Path: "MTP/mtp;reboot.gguf"}}
	cmd := command(in, s, Result{Weights: &model.Weights{}})
	for _, want := range []string{`-hf 'o/m:Q4$(id)' `, ` --ple 'engram/a b'\''s.gguf'`, ` -md 'mtp;reboot.gguf'`} {
		if !strings.Contains(cmd, want) {
			t.Errorf("%q lacks %q", cmd, want)
		}
	}
	in.Variant.Name, s.LookupAlt, s.Draft = "UD-Q4_K_XL", nil, nil
	if cmd := command(in, s, Result{Weights: &model.Weights{}}); !strings.HasPrefix(cmd, "llama-server -hf o/m:UD-Q4_K_XL -c") {
		t.Errorf("an ordinary name is quoted: %q", cmd)
	}
}

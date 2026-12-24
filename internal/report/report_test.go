package report

import (
	"strings"
	"testing"

	"vramcalc/internal/calc"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/source"
)

func result(a *model.Arch, h hw.Hardware) calc.Result {
	w := &model.Weights{Exact: true}
	for i := 0; i < 32; i++ {
		w.Layers = append(w.Layers, model.LayerStat{Dense: model.Stat{Params: 2e8, Bytes: hw.GB / 8}})
	}
	w.Groups[model.GroupDense] = model.Stat{Params: 64e8, Bytes: 4 * hw.GB}
	w.Groups[model.GroupEmbed] = model.Stat{Params: 5e8, Bytes: hw.GB / 4}
	return calc.Run(calc.Input{Repo: &source.Repo{Ref: hf.Ref{Repo: "o/m"}}, Variant: &source.Variant{Name: "Q4_K_M", Format: source.FormatGGUF, Weights: w}, Arch: a},
		calc.Settings{Context: 8192, HW: h})
}

var arch = &model.Arch{ModelType: "llama", Layers: 32, Hidden: 4096, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128, Vocab: 128256, MaxContext: 131072}

func TestDetail(t *testing.T) {
	var b strings.Builder
	Detail(&b, result(arch, hw.Hardware{VRAM: 24 * hw.GB, GPUs: 1, RAM: 64 * hw.GB}))
	for _, want := range []string{"o/m  [Q4_K_M, gguf]", "32 heads / 8 KV × 128", "context 8K × 1 seq", "1 GPU with 24.0 GiB VRAM",
		"KV cache (128 KiB/token)", "All layers fit on the GPU", "Max context: 128K fully on GPU, 128K with offload", "llama-server -hf o/m:Q4_K_M -c 8192 -np 1 -ngl 999"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("the report lacks %q:\n%s", want, b.String())
		}
	}
}

// With no architecture there is no KV cache in the numbers, so they say
// nothing about the largest context.
func TestDetailUnknownArchitecture(t *testing.T) {
	var b strings.Builder
	Detail(&b, result(&model.Arch{}, hw.Hardware{VRAM: 24 * hw.GB, GPUs: 1, RAM: 64 * hw.GB}))
	if out := b.String(); !strings.Contains(out, "KV cache not estimated") || strings.Contains(out, "Max context") || strings.Contains(out, "Max parallel") {
		t.Errorf("report:\n%s", out)
	}
}

// Every table renders for every kind of machine, one row per variant.
func TestTables(t *testing.T) {
	for _, h := range []hw.Hardware{{RAM: 8 * hw.GB}, {VRAM: 4 * hw.GB, GPUs: 2, RAM: 2 * hw.GB}, {Unified: true, GPUs: 1, RAM: 16 * hw.GB, VRAM: hw.MetalBudget(16 * hw.GB)}} {
		rs := []calc.Result{result(arch, h), result(arch, h)}
		var b strings.Builder
		Summary(&b, rs)
		MinSummary(&b, rs)
		SpeedSummary(&b, rs)
		if n := strings.Count(b.String(), "Q4_K_M"); n != 6 {
			t.Errorf("%+v: %d variant rows, want 6:\n%s", h, n, b.String())
		}
		b.Reset()
		MinSpecs(&b, rs[0])
		SpeedTable(&b, rs[0])
		for _, bad := range []string{"NaN", "Inf", "%!"} {
			if strings.Contains(b.String(), bad) {
				t.Errorf("%+v: %s in\n%s", h, bad, b.String())
			}
		}
	}
}

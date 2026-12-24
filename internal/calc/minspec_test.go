package calc

import (
	"reflect"
	"testing"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
	"vramcalc/internal/source"
)

const G = hw.GB

func synth(n int, dense, experts, embed, output int64) *model.Weights {
	w := &model.Weights{Exact: true}
	for i := 0; i < n; i++ {
		w.Layers = append(w.Layers, model.LayerStat{Dense: model.Stat{Bytes: dense}, Experts: model.Stat{Bytes: experts}})
	}
	w.Groups[model.GroupDense].Bytes = dense * int64(n)
	w.Groups[model.GroupExperts].Bytes = experts * int64(n)
	w.Groups[model.GroupEmbed].Bytes = embed
	w.Groups[model.GroupOutput].Bytes = output
	return w
}

func synthKV(n int, perLayer int64) estimate.KV {
	k := estimate.KV{PerLayer: make([]int64, n)}
	for i := range k.PerLayer {
		k.PerLayer[i] = perLayer
		k.TotalBytes += perLayer
	}
	return k
}

func planAt(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64, h hw.Hardware) planner.Plan {
	s.HW = h
	return place(in, s, w, kv, compute)
}

func TestMinSpecsDense(t *testing.T) {
	w := synth(32, G/4, 0, G/2, G/2) // 8 GiB layers + 0.5 embed + 0.5 output
	kv := synthKV(32, G/32)          // 1 GiB
	compute := int64(G / 4)
	in := Input{Variant: &source.Variant{Format: source.FormatGGUF, Weights: w}}
	s := Settings{GPUOverhead: G / 2}
	ms := minSpecs(in, s, w, kv, compute)

	// Everything except the embeddings, plus overhead, on one GPU.
	want := int64(8*G + G/2 + G + G/4 + G/2)
	if ms.FullGPU.VRAM != want {
		t.Errorf("full GPU VRAM = %.3f GiB, want %.3f", float64(ms.FullGPU.VRAM)/G, float64(want)/G)
	}
	if p := planAt(in, s, w, kv, compute, hw.Hardware{VRAM: ms.FullGPU.VRAM - mib, GPUs: 1}); p.Verdict == planner.FitsGPU {
		t.Errorf("1 MiB less still fits fully on GPU: not minimal")
	}
	if want := int64(G/2 + planner.MinOSReserve); ms.FullGPU.RAM != want {
		t.Errorf("full GPU RAM = %d, want embeddings + 1 GiB for the OS (%d)", ms.FullGPU.RAM, want)
	}
	if ms.ExpertOffload != nil {
		t.Errorf("dense model got an expert-offload tier")
	}
	// CPU only: everything in RAM, plus the OS share (8%, at least 1 GiB).
	total := w.Total().Bytes + kv.TotalBytes + compute
	if want := total + planner.MinOSReserve; ms.CPURAM < want || ms.CPURAM > want+mib {
		t.Errorf("CPU RAM = %d for total %d, want %d", ms.CPURAM, total, want)
	}
	// 10.25 GiB: smallest single card is 12 GB, and 2× 8 GB also works.
	opts := ms.DisplayOptions()
	if len(opts) == 0 || opts[0].Count != 1 || opts[0].GB != 12 {
		t.Fatalf("display options = %+v", opts)
	}
	if len(opts) < 2 || opts[1].GB != 8 || opts[1].Count != 2 {
		t.Errorf("multi-GPU option = %+v", opts)
	}
	// Apple: 9.75 GiB working set (no per-GPU overhead) <= 2/3 of 16 GB.
	if ms.Unified.Mac != 16 {
		t.Errorf("smallest Mac = %d GB, want 16", ms.Unified.Mac)
	}
	if p := planAt(in, s, w, kv, compute, hw.Hardware{Unified: true, GPUs: 1, RAM: ms.Unified.RAM, VRAM: hw.MetalBudget(ms.Unified.RAM)}); p.Verdict != planner.FitsGPU {
		t.Errorf("unified minimum does not fit: %s", p.Summary)
	}
	if ms.Unified.RAMRaisedLimit == 0 || ms.Unified.RAMRaisedLimit >= ms.Unified.RAM {
		t.Errorf("raised-limit RAM = %d, unified RAM = %d", ms.Unified.RAMRaisedLimit, ms.Unified.RAM)
	}
}

func TestMinSpecsMoE(t *testing.T) {
	w := synth(40, G/8, 2*G, G/2, G/2) // 5 GiB dense, 80 GiB experts
	kv := synthKV(40, G/40)
	compute := int64(G / 2)
	in := Input{Variant: &source.Variant{Format: source.FormatGGUF, Weights: w}}
	s := Settings{GPUOverhead: G / 2}
	ms := minSpecs(in, s, w, kv, compute)

	off := ms.ExpertOffload
	if off == nil {
		t.Fatal("no expert-offload tier for a MoE model")
	}
	// Dense layers + output + KV + compute + overhead.
	want := int64(5*G + G/2 + G + G/2 + G/2)
	if off.VRAM != want {
		t.Errorf("offload VRAM = %.3f GiB, want %.3f", float64(off.VRAM)/G, float64(want)/G)
	}
	if off.RAM < 80*G+G/2 {
		t.Errorf("offload RAM %d does not hold the experts", off.RAM)
	}
	p := planAt(in, s, w, kv, compute, hw.Hardware{VRAM: off.VRAM, GPUs: 1})
	if p.NCPUMoE != 40 || p.NGL != 40 {
		t.Errorf("at offload VRAM: ngl %d, n-cpu-moe %d", p.NGL, p.NCPUMoE)
	}
	if ms.FullGPU.VRAM <= off.VRAM {
		t.Errorf("full GPU %d <= offload %d", ms.FullGPU.VRAM, off.VRAM)
	}
	// ~87.5 GiB needs a 96 GB card, or 2× 48 GB.
	opts := ms.DisplayOptions()
	if len(opts) < 2 || opts[0].GB != 96 || opts[1].GB != 80 || opts[1].Count != 2 {
		t.Errorf("display options = %+v", opts)
	}
}

func TestSearchMin(t *testing.T) {
	if got := searchMin(10*G, func(b int64) bool { return b >= 3*G+1 }); got != 3*G+mib {
		t.Errorf("searchMin = %d", got)
	}
	if got := searchMin(G, func(int64) bool { return false }); got != 0 {
		t.Errorf("never true: %d", got)
	}
	if got := searchMin(G, func(int64) bool { return true }); got != mib {
		t.Errorf("always true: %d", got)
	}
}

func TestCardsUseReportedMemory(t *testing.T) {
	// 46 GiB needed on the GPU: an L40S (46068 MiB) is too small, an RTX
	// A6000 (49140 MiB) is not, though both are sold as 48 GB.
	w := synth(40, G, 0, G/2, G/2) // 40 GiB of layers + 0.5 output
	kv := synthKV(40, G/10)        // 4 GiB
	in := Input{Variant: &source.Variant{Format: source.FormatGGUF, Weights: w}}
	ms := minSpecs(in, Settings{GPUOverhead: G / 2}, w, kv, G/2)
	var l40s, a6000 int
	for _, o := range ms.GPUOptions {
		switch o.Card {
		case "48 GB (L40S / A40)":
			l40s = o.Count
		case "48 GB (RTX A6000)":
			a6000 = o.Count
		}
	}
	if a6000 != 1 || l40s == 1 {
		t.Errorf("45.5 GiB on GPU: %d L40S, %d RTX A6000 (want 2+ and 1)", l40s, a6000)
	}
}

// The minimum hardware and the reference machines describe the model, not
// the machine in the settings: a second local GPU must not change them (its
// larger multi-GPU compute buffer used to leak into both).
func TestMinSpecsIgnoreLocalMachine(t *testing.T) {
	in := Input{
		Repo:    &source.Repo{},
		Variant: &source.Variant{Name: "Q4", Format: source.FormatGGUF, Weights: withParams(synth(32, G/4, G/4, G/2, G/2))},
		Arch: &model.Arch{ModelType: "llama", Layers: 32, Hidden: 4096, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128,
			FFN: 14336, Vocab: 128000, MaxContext: 131072, Experts: 8, ExpertsUsed: 2},
	}
	run := func(h hw.Hardware) Result { return Run(in, Settings{Context: 32768, HW: h}) }
	want := run(hw.Hardware{RAM: 64 * G})
	for _, h := range []hw.Hardware{
		{VRAM: 24 * G, GPUs: 1, RAM: 64 * G},
		{VRAM: 48 * G, GPUs: 2, RAM: 64 * G},
		{VRAM: 192 * G, GPUs: 8, RAM: 64 * G},
	} {
		got := run(h)
		if !reflect.DeepEqual(got.MinSpec, want.MinSpec) {
			t.Errorf("%d GPUs: minimum hardware %+v, want %+v", h.GPUs, got.MinSpec, want.MinSpec)
		}
		if n := len(Ladder); !reflect.DeepEqual(got.Speed[:n], want.Speed[:n]) {
			t.Errorf("%d GPUs: reference machines %+v, want %+v", h.GPUs, got.Speed[:n], want.Speed[:n])
		}
		if ms := MinSpecs(in, Settings{Context: 32768, HW: h}); !reflect.DeepEqual(ms, want.MinSpec) {
			t.Errorf("%d GPUs: MinSpecs differs", h.GPUs)
		}
	}
}

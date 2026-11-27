package planner

import (
	"testing"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
)

const G = hw.GB

// moe builds a model with n layers, each with dense/expert bytes, plus
// embeddings, lookup tables and an output head.
func moe(n int, dense, experts, embed, lookup, output int64) *model.Weights {
	w := &model.Weights{Exact: true}
	for i := 0; i < n; i++ {
		w.Layers = append(w.Layers, model.LayerStat{Dense: model.Stat{Bytes: dense}, Experts: model.Stat{Bytes: experts}})
	}
	w.Groups[model.GroupDense].Bytes = dense * int64(n)
	w.Groups[model.GroupExperts].Bytes = experts * int64(n)
	w.Groups[model.GroupEmbed].Bytes = embed
	w.Groups[model.GroupLookup].Bytes = lookup
	w.Groups[model.GroupOutput].Bytes = output
	return w
}

func kv(n int, perLayer int64) estimate.KV {
	k := estimate.KV{PerLayer: make([]int64, n)}
	for i := range k.PerLayer {
		k.PerLayer[i] = perLayer
		k.TotalBytes += perLayer
	}
	return k
}

func TestDenseFitsGPU(t *testing.T) {
	w := moe(32, G/4, 0, G/2, 0, G/2) // 8 GiB layers + 0.5 embed + 0.5 output
	p := Place(Request{W: w, KV: kv(32, G/32), Compute: G / 4, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}})
	if p.Verdict != FitsGPU || p.NGL != 32 {
		t.Fatalf("verdict %v ngl %d: %s", p.Verdict, p.NGL, p.Summary)
	}
	if p.RAMUsed != G/2 { // only token embeddings stay in RAM
		t.Errorf("RAM used %d", p.RAMUsed)
	}
}

func TestDensePartialOffload(t *testing.T) {
	w := moe(40, G, 0, G/2, 0, G/2) // 40 GiB of layers
	p := Place(Request{W: w, KV: kv(40, 0), Compute: G / 2, HW: hw.Hardware{VRAM: 16 * G, GPUs: 1, RAM: 128 * G}, GPUOverhead: G / 2})
	if p.Verdict != FitsOffload {
		t.Fatalf("verdict %v: %s", p.Verdict, p.Summary)
	}
	// budget 16 - 0.5 overhead - 0.5 compute = 15 GiB -> 15 layers
	if p.NGL != 15 {
		t.Errorf("ngl = %d, want 15", p.NGL)
	}
	if p.VRAMUsed > p.VRAMCap {
		t.Errorf("VRAM over capacity: %d > %d", p.VRAMUsed, p.VRAMCap)
	}
}

func TestMoEExpertOffload(t *testing.T) {
	// 10 layers: 0.5 GiB dense + 4 GiB experts each; lookup table 100 GiB
	w := moe(10, G/2, 4*G, G/2, 100*G, G/2)
	p := Place(Request{W: w, KV: kv(10, G/10), Compute: G / 2, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 256 * G}, GPUOverhead: G / 2})
	if p.Verdict != FitsOffload {
		t.Fatalf("verdict %v: %s", p.Verdict, p.Summary)
	}
	// GPU must: compute .5 + output .5 + KV 1 + dense 5 + overhead .5 = 7.5 -> 16.5 free -> 4 expert layers
	if p.NCPUMoE != 6 {
		t.Errorf("n-cpu-moe = %d, want 6", p.NCPUMoE)
	}
	if p.RAMUsed != 100*G+G/2+6*4*G {
		t.Errorf("RAM used %.1f GiB", float64(p.RAMUsed)/G)
	}
}

func TestDoesNotFitAndLookupHint(t *testing.T) {
	w := moe(10, G/2, 4*G, G/2, 100*G, G/2)
	p := Place(Request{W: w, KV: kv(10, 0), Compute: G / 2, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}})
	if p.Verdict != DoesNotFit || p.ShortBy <= 0 {
		t.Fatalf("verdict %v short %d", p.Verdict, p.ShortBy)
	}
	if len(p.Hints) == 0 {
		t.Fatal("expected hints")
	}
}

func TestCPUOnly(t *testing.T) {
	w := moe(4, G, 0, 0, 0, 0)
	p := Place(Request{W: w, KV: kv(4, 0), Compute: G / 4, HW: hw.Hardware{RAM: 16 * G}})
	if p.Verdict != FitsCPU || p.RAMUsed != 4*G+G/4 {
		t.Fatalf("verdict %v RAM %d", p.Verdict, p.RAMUsed)
	}
}

func TestUnified(t *testing.T) {
	// 20 GiB model, lookup 30 GiB, on a 64 GiB Mac with a 48 GiB GPU limit.
	w := moe(10, G, G, 0, 30*G, 0)
	h := hw.Hardware{RAM: 64 * G, VRAM: 48 * G, Unified: true, GPUs: 1}
	p := Place(Request{W: w, KV: kv(10, 0), Compute: G / 2, HW: h})
	if p.Verdict != FitsGPU {
		t.Fatalf("verdict %v: %s", p.Verdict, p.Summary)
	}
	if p.RAMUsed != 50*G+G/2 {
		t.Errorf("unified RAM used %.1f GiB (should count everything)", float64(p.RAMUsed)/G)
	}
	// Lower GPU limit: offload some experts.
	h.VRAM = 12 * G
	p = Place(Request{W: w, KV: kv(10, 0), Compute: G / 2, HW: h})
	if p.Verdict != FitsOffload || p.NCPUMoE == 0 {
		t.Fatalf("verdict %v n-cpu-moe %d: %s", p.Verdict, p.NCPUMoE, p.Summary)
	}
	// Too small.
	h.RAM, h.VRAM = 32*G, 24*G
	p = Place(Request{W: w, KV: kv(10, 0), Compute: G / 2, HW: h})
	if p.Verdict != DoesNotFit {
		t.Fatalf("verdict %v", p.Verdict)
	}
}

func TestLookupTablesSpillToGPU(t *testing.T) {
	// 40 layers: 7 GiB dense, 270 GiB experts, 189 GiB engram tables.
	w := moe(40, 7*G/40, 270*G/40, G, 189*G, G)
	req := Request{W: w, KV: kv(40, 3*G/40), Compute: G / 2, GPUOverhead: G / 2}

	// Small RAM, huge GPU: the tables must go to VRAM.
	req.HW = hw.Hardware{VRAM: 768 * G, GPUs: 1, RAM: 64 * G}
	p := Place(req)
	if p.Verdict != FitsGPU || !p.LookupOnGPU || p.RAMUsed > 2*G {
		t.Fatalf("768 GiB VRAM / 64 GiB RAM: verdict %v lookupOnGPU %v RAM %d: %s", p.Verdict, p.LookupOnGPU, p.RAMUsed/G, p.Summary)
	}
	if p.VRAMUsed > p.VRAMCap {
		t.Errorf("over VRAM: %d > %d", p.VRAMUsed, p.VRAMCap)
	}

	// Enough RAM: the tables stay in RAM (llama.cpp's default).
	req.HW.RAM = 256 * G
	if p := Place(req); p.LookupOnGPU || p.Verdict != FitsGPU {
		t.Errorf("256 GiB RAM: lookupOnGPU %v verdict %v", p.LookupOnGPU, p.Verdict)
	}

	// Neither fits: still does not fit (the mmap hint applies).
	req.HW = hw.Hardware{VRAM: 320 * G, GPUs: 1, RAM: 64 * G}
	if p := Place(req); p.LookupOnGPU || p.Verdict != DoesNotFit {
		t.Errorf("320 GiB VRAM: lookupOnGPU %v verdict %v", p.LookupOnGPU, p.Verdict)
	}
}

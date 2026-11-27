package planner

import (
	"strings"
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
	// budget 16 - 0.5 overhead - 0.5 compute = 15 GiB. llama.cpp's -ngl
	// offloads the output head (0.5 GiB) first, then 14 whole layers: -ngl 15.
	if p.NGL != 14 || !p.OutputOnGPU || p.NGLFlag() != 15 {
		t.Errorf("ngl = %d, output on GPU %v, flag %d; want 14, true, 15", p.NGL, p.OutputOnGPU, p.NGLFlag())
	}
	// 26 layers, a second compute buffer and the embeddings stay in RAM.
	if want := int64(26*G + G/2 + G/2); p.RAMUsed != want {
		t.Errorf("RAM used %.2f GiB, want %.2f", float64(p.RAMUsed)/G, float64(want)/G)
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
	// lookup tables, embeddings, the experts of 6 layers, and a compute
	// buffer for the CPU that runs them
	if p.RAMUsed != 100*G+G/2+6*4*G+G/2 {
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

func TestOutputHeadGoesFirst(t *testing.T) {
	// 4 layers of 2 GiB and a 1 GiB output head; 0.5 GiB compute, no overhead.
	w := moe(4, 2*G, 0, G/2, 0, G)
	req := Request{W: w, KV: kv(4, 0), Compute: G / 2, GPUOverhead: 1}
	at := func(vram int64) Plan {
		req.HW = hw.Hardware{VRAM: vram, GPUs: 1, RAM: 64 * G}
		return Place(req)
	}
	// 1 GiB: the output head does not fit, so nothing is offloaded.
	if p := at(G); p.OutputOnGPU || p.NGL != 0 || p.NGLFlag() != 0 || p.Verdict != FitsOffload {
		t.Errorf("1 GiB: %+v", p)
	}
	// 3 GiB: output head only (-ngl 1).
	if p := at(3 * G); !p.OutputOnGPU || p.NGL != 0 || p.NGLFlag() != 1 {
		t.Errorf("3 GiB: output %v ngl %d flag %d", p.OutputOnGPU, p.NGL, p.NGLFlag())
	}
	// 6 GiB: output head + 2 layers (-ngl 3).
	if p := at(6 * G); p.NGL != 2 || p.NGLFlag() != 3 || p.VRAMUsed > p.VRAMCap {
		t.Errorf("6 GiB: ngl %d flag %d used %d", p.NGL, p.NGLFlag(), p.VRAMUsed)
	}
	// 10 GiB: everything (-ngl 5 = 4 layers + output).
	if p := at(10 * G); p.Verdict != FitsGPU || p.NGL != 4 || p.NGLFlag() != 5 {
		t.Errorf("10 GiB: verdict %v ngl %d flag %d", p.Verdict, p.NGL, p.NGLFlag())
	}
}

func TestUnifiedTiedEmbeddingsCountOnce(t *testing.T) {
	// 8 GiB of layers and 1 GiB of tied token embeddings (no separate output
	// head). Metal maps the file, so the output matrix is the same memory.
	w := moe(8, G, 0, G, 0, 0)
	h := hw.Hardware{RAM: 32 * G, VRAM: 24 * G, Unified: true, GPUs: 1}
	p := Place(Request{W: w, KV: kv(8, G/8), Compute: G / 2, HW: h})
	if p.Verdict != FitsGPU {
		t.Fatalf("verdict %v: %s", p.Verdict, p.Summary)
	}
	if want := int64(8*G + G + G + G/2); p.RAMUsed != want {
		t.Errorf("unified RAM used %.2f GiB, want %.2f (embeddings once)", float64(p.RAMUsed)/G, float64(want)/G)
	}
	// The GPU working set still holds the output matrix.
	if want := int64(8*G + G + G + G/2); p.VRAMUsed != want {
		t.Errorf("GPU working set %.2f GiB, want %.2f", float64(p.VRAMUsed)/G, float64(want)/G)
	}
	var items int64
	for _, it := range p.Items {
		items += it.GPU + it.CPU
	}
	if items != p.RAMUsed {
		t.Errorf("items sum to %d, RAM used %d", items, p.RAMUsed)
	}
	// On a discrete GPU the two copies are real: one in VRAM, one in RAM.
	d := Place(Request{W: w, KV: kv(8, G/8), Compute: G / 2, GPUOverhead: 1, HW: hw.Hardware{RAM: 32 * G, VRAM: 24 * G, GPUs: 1}})
	if d.RAMUsed != G || d.VRAMUsed != 8*G+G+G+G/2+1 {
		t.Errorf("discrete: RAM %d VRAM %d", d.RAMUsed, d.VRAMUsed)
	}
}

func itemBytes(p Plan) (gpu, cpu int64) {
	for _, it := range p.Items {
		gpu += it.GPU
		cpu += it.CPU
	}
	return
}

func TestVisionTowerInFileGoesToGPU(t *testing.T) {
	// A checkpoint with its vision tower inside: 8 GiB of layers, 1 GiB tower.
	w := moe(8, G, 0, G/2, 0, G/2)
	w.Groups[model.GroupVision].Bytes = G
	p := Place(Request{W: w, KV: kv(8, 0), Compute: G / 2, GPUOverhead: -1, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}})
	if want := int64(8*G + G/2 + G + G/2); p.VRAMUsed != want || p.Verdict != FitsGPU {
		t.Errorf("VRAM %.2f GiB, want %.2f (layers + head + tower + compute)", float64(p.VRAMUsed)/G, float64(want)/G)
	}
	if gpu, cpu := itemBytes(p); gpu != p.VRAMUsed || cpu != p.RAMUsed {
		t.Errorf("items %d / %d, totals %d / %d", gpu, cpu, p.VRAMUsed, p.RAMUsed)
	}
	// 9 GiB: the tower still has to fit, so one layer less than without it.
	p = Place(Request{W: w, KV: kv(8, 0), Compute: G / 2, GPUOverhead: -1, HW: hw.Hardware{VRAM: 9 * G, GPUs: 1, RAM: 64 * G}})
	if p.NGL != 7 {
		t.Errorf("9 GiB with a 1 GiB tower: %d layers on GPU, want 7", p.NGL)
	}
}

func TestUnloadedAndLazyBytesTakeNoMemory(t *testing.T) {
	// 3 GiB of MTP layers llama.cpp does not load, and a 100 GiB lookup
	// table it reads from disk on demand.
	w := moe(8, G, 0, G/2, 100*G, G/2)
	w.Groups[model.GroupDraft].Bytes = 3 * G
	w.Unloaded = 3 * G
	w.LazyBytes, w.LazyCapable = 100*G, 100*G
	gpu := Place(Request{W: w, KV: kv(8, 0), Compute: G / 2, GPUOverhead: -1, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 16 * G}})
	if gpu.Verdict != FitsGPU || gpu.RAMUsed != G/2 || gpu.VRAMUsed != 8*G+G/2+G/2 {
		t.Errorf("GPU: verdict %v, RAM %.2f, VRAM %.2f GiB", gpu.Verdict, float64(gpu.RAMUsed)/G, float64(gpu.VRAMUsed)/G)
	}
	cpu := Place(Request{W: w, KV: kv(8, 0), Compute: G / 2, HW: hw.Hardware{RAM: 16 * G}})
	if want := int64(8*G + G/2 + G/2 + G/2); cpu.Verdict != FitsCPU || cpu.RAMUsed != want {
		t.Errorf("CPU: verdict %v, RAM %.2f GiB, want %.2f", cpu.Verdict, float64(cpu.RAMUsed)/G, float64(want)/G)
	}
	found := false
	for _, h := range gpu.Hints {
		found = found || strings.Contains(h, "read from disk on demand")
	}
	if !found {
		t.Errorf("no note about the lazily read table: %v", gpu.Hints)
	}
	// A 3 GiB table is resident by default; -lzm on is the way out when RAM is short.
	small := moe(8, G, 0, G/2, 3*G, G/2)
	small.LazyCapable = 3 * G
	p := Place(Request{W: small, KV: kv(8, 0), Compute: G / 2, HW: hw.Hardware{RAM: 12 * G}})
	if p.Verdict != DoesNotFit || len(p.Hints) == 0 || !strings.Contains(p.Hints[0], "-lzm on") {
		t.Errorf("small table: verdict %v, hints %v", p.Verdict, p.Hints)
	}
}

func TestAllOnGPUEngine(t *testing.T) {
	// vLLM keeps embeddings on the GPU and ties them without a second copy.
	w := moe(8, G, 0, G, 0, 0)
	r := Request{W: w, KV: kv(8, G/8), Compute: G / 2, GPUOverhead: -1, HW: hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}}
	llama := Place(r)
	r.AllOnGPU = true
	vllm := Place(r)
	if llama.VRAMUsed != 8*G+G+G+G/2 || llama.RAMUsed != G { // tied copy on the GPU, embeddings in RAM
		t.Errorf("llama.cpp: VRAM %d RAM %d", llama.VRAMUsed, llama.RAMUsed)
	}
	if vllm.VRAMUsed != 8*G+G+G+G/2 || vllm.RAMUsed != 0 {
		t.Errorf("vLLM: VRAM %.2f GiB, RAM %d", float64(vllm.VRAMUsed)/G, vllm.RAMUsed)
	}
	// With a separate output head the difference shows in VRAM: the embeddings join it.
	w2 := moe(8, G, 0, G, 0, G)
	r.W, r.AllOnGPU = w2, false
	a := Place(r)
	r.AllOnGPU = true
	b := Place(r)
	if b.VRAMUsed != a.VRAMUsed+G || b.RAMUsed != 0 {
		t.Errorf("untied: llama.cpp %d, vLLM %d", a.VRAMUsed, b.VRAMUsed)
	}
}

func TestMoEAttentionDoesNotFit(t *testing.T) {
	// 10 layers of 1 GiB attention + 4 GiB experts, 1 GiB KV: attention and
	// KV alone need 12 GiB. On 8 GiB every expert stays in RAM and whole
	// layers of attention go to the GPU.
	w := moe(10, G, 4*G, G/2, 0, G/2)
	p := Place(Request{W: w, KV: kv(10, G/10), Compute: G / 2, GPUOverhead: -1, HW: hw.Hardware{VRAM: 8 * G, GPUs: 1, RAM: 128 * G}})
	if p.Verdict != FitsOffload || p.NCPUMoE != 10 || !p.OutputOnGPU {
		t.Fatalf("verdict %v, n-cpu-moe %d, output on GPU %v: %s", p.Verdict, p.NCPUMoE, p.OutputOnGPU, p.Summary)
	}
	// 8 - 0.5 compute - 0.5 head = 7 GiB -> 6 layers of 1.1 GiB (attention + KV)
	if p.NGL != 6 || p.VRAMUsed > p.VRAMCap {
		t.Errorf("%d layers on GPU (want 6), VRAM %.2f GiB", p.NGL, float64(p.VRAMUsed)/G)
	}
	if gpu, cpu := itemBytes(p); gpu != p.VRAMUsed || cpu != p.RAMUsed {
		t.Errorf("items %d / %d, totals %d / %d", gpu, cpu, p.VRAMUsed, p.RAMUsed)
	}
}

func TestGPUTooSmallForComputeRunsOnCPU(t *testing.T) {
	w := moe(4, G, 0, G/2, 0, G/2)
	p := Place(Request{W: w, KV: kv(4, 0), Compute: G, GPUOverhead: G / 2, HW: hw.Hardware{VRAM: G, GPUs: 1, RAM: 32 * G}})
	if p.Verdict != FitsCPU || p.VRAMUsed != 0 || p.NGLFlag() != 0 {
		t.Errorf("verdict %v, VRAM used %d: %s", p.Verdict, p.VRAMUsed, p.Summary)
	}
}

func TestMultiGPUAllowance(t *testing.T) {
	// 40 layers of 1 GiB + 0.5 GiB head and 1 GiB of KV: 41.5 GiB of tensors.
	w := moe(40, G, 0, G/2, 0, G/2)
	r := Request{W: w, KV: kv(40, G/40), Compute: G / 2, GPUOverhead: G / 2}
	one := func(vram int64, gpus int) Verdict {
		r.HW = hw.Hardware{VRAM: vram, GPUs: gpus, RAM: 256 * G}
		return Place(r).Verdict
	}
	// One 43 GiB card holds it (41.5 + 0.5 compute + 0.5 overhead).
	if one(43*G, 1) != FitsGPU {
		t.Error("one 43 GiB card should hold everything")
	}
	// Two cards with the same total do not: a second overhead, and whole
	// layers leave a gap on each card ((2+1) x 1 GiB / 2 by llama.cpp's rule).
	if one(43*G, 2) == FitsGPU {
		t.Error("2 x 21.5 GiB should not count as one 43 GiB pool")
	}
	if one(46*G, 2) != FitsGPU {
		t.Error("2 x 23 GiB should hold it")
	}
}

func TestUnifiedCountsBothComputeBuffers(t *testing.T) {
	// Partial offload on unified memory needs the CPU's compute buffer too:
	// what is reported as used must fit, not just the tensor total.
	w := moe(16, G, 0, 0, 0, G/2)
	h := hw.Hardware{RAM: 20 * G, VRAM: 8 * G, Unified: true, GPUs: 1}
	p := Place(Request{W: w, KV: kv(16, 0), Compute: G, HW: h})
	if p.Verdict != DoesNotFit && p.RAMUsed > RAMBudget(h.RAM) {
		t.Errorf("verdict %v with %.2f GiB used of a %.2f GiB budget", p.Verdict, float64(p.RAMUsed)/G, float64(RAMBudget(h.RAM))/G)
	}
}

func TestSpillTiedEmbeddingsIsFree(t *testing.T) {
	// Tied embeddings are already on the GPU as the output matrix: when RAM
	// cannot hold the CPU-side copy, dropping it costs no extra VRAM.
	w := moe(8, G, 0, 2*G, 0, 0)
	base := Request{W: w, KV: kv(8, 0), Compute: G / 2, GPUOverhead: -1}
	base.HW = hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}
	roomy := Place(base)
	base.HW.RAM = 2 * G // budget 1 GiB: the 2 GiB embeddings do not fit
	tight := Place(base)
	if tight.Verdict != FitsGPU || !tight.EmbedOnGPU || tight.RAMUsed != 0 || tight.VRAMUsed != roomy.VRAMUsed {
		t.Errorf("verdict %v, embed on GPU %v, RAM %d, VRAM %d vs %d", tight.Verdict, tight.EmbedOnGPU, tight.RAMUsed, tight.VRAMUsed, roomy.VRAMUsed)
	}
}

func TestRAMBudgetAndOverhead(t *testing.T) {
	for _, c := range []struct{ ram, budget int64 }{
		{8 * G, 7 * G},              // at least 1 GiB for the OS
		{64 * G, 64*G - 64*G*8/100}, // 8% above 12.5 GiB
		{0, 0}, {G / 2, 0},
	} {
		if got := RAMBudget(c.ram); got < c.budget-1 || got > c.budget+1 {
			t.Errorf("RAMBudget(%d) = %d, want %d", c.ram, got, c.budget)
		}
	}
	for _, used := range []int64{G / 4, 3 * G, 20 * G, 200 * G} {
		if need := RAMFor(used); RAMBudget(need) < used-1 || RAMBudget(need-G/100) >= used {
			t.Errorf("RAMFor(%d) = %d: budget %d", used, need, RAMBudget(need))
		}
	}
	if Overhead(0) != DefaultGPUOverhead || Overhead(-1) != 0 || Overhead(G) != G {
		t.Error("Overhead")
	}
	// A shortfall never reads as zero.
	w := moe(4, G, 0, 0, 0, 0)
	// 4.25 GiB needed, budget 10 MiB short of it
	p := Place(Request{W: w, KV: kv(4, 0), Compute: G / 4, HW: hw.Hardware{RAM: 5*G + G/4 - 10<<20}})
	if p.Verdict != DoesNotFit || strings.Contains(p.Summary, "needs 0") || !strings.Contains(p.Summary, "10 MiB") {
		t.Errorf("%v: %s", p.Verdict, p.Summary)
	}
}

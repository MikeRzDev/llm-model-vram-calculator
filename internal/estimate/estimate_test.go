package estimate

import (
	"testing"

	"vramcalc/internal/model"
)

func f16() KVType { t, _ := LookupKVType("f16"); return t }

func TestKVKnownModels(t *testing.T) {
	cases := []struct {
		name   string
		arch   model.Arch
		perTok float64
	}{
		{"Llama-3-8B", model.Arch{Layers: 32, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128}, 131072},
		{"Mistral-7B", model.Arch{Layers: 32, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128}, 131072},
		{"Qwen3-8B", model.Arch{Layers: 36, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128}, 147456},
		{"DeepSeek-V3 MLA", model.Arch{Layers: 61, Heads: 128, KVHeads: 128, HeadDimK: 192, HeadDimV: 128, KVLoraRank: 512, QKRopeDim: 64}, 70272},
	}
	for _, c := range cases {
		kv := EstimateKV(&c.arch, Options{Context: 8192, KVType: f16()})
		if kv.BytesPerToken != c.perTok {
			t.Errorf("%s: %v bytes/token, want %v", c.name, kv.BytesPerToken, c.perTok)
		}
		if want := int64(c.perTok * 8192); kv.TotalBytes != want {
			t.Errorf("%s: total %d, want %d", c.name, kv.TotalBytes, want)
		}
	}
}

func TestKVQuantTypeAndParallel(t *testing.T) {
	a := model.Arch{Layers: 32, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128}
	q8, _ := LookupKVType("q8_0")
	kv := EstimateKV(&a, Options{Context: 4096, Parallel: 2, KVType: q8})
	want := int64(131072.0 / 2 * 34 / 32 * 4096 * 2)
	if kv.TotalBytes != want {
		t.Errorf("q8_0 ×2: %d, want %d", kv.TotalBytes, want)
	}
}

func TestKVSlidingWindow(t *testing.T) {
	// Gemma-2 style: alternating SWA (window 4096) and full layers.
	kinds := make([]model.LayerKind, 4)
	kinds[0], kinds[2] = model.LayerSliding, model.LayerSliding
	a := model.Arch{Layers: 4, Heads: 8, KVHeads: 4, HeadDimK: 64, HeadDimV: 64, Window: 4096, LayerKinds: kinds}
	kv := EstimateKV(&a, Options{Context: 32768, KVType: f16(), UBatch: 512})
	perLayerTok := int64(4 * 128 * 2)
	want := 2*perLayerTok*32768 + 2*perLayerTok*(4096+512)
	if kv.TotalBytes != want {
		t.Errorf("SWA total %d, want %d", kv.TotalBytes, want)
	}
	// Short context: SWA layers cannot exceed the context.
	kv = EstimateKV(&a, Options{Context: 1024, KVType: f16(), UBatch: 512})
	if want := 4 * perLayerTok * 1024; kv.TotalBytes != want {
		t.Errorf("short ctx total %d, want %d", kv.TotalBytes, want)
	}
}

func TestKVDeepSeekV41(t *testing.T) {
	ratios := make([]int, 43)
	for i := 2; i < 20; i++ {
		ratios[i] = 2
	}
	for i := 20; i < 40; i++ {
		ratios[i] = 1
	}
	a := model.Arch{Layers: 40, Heads: 64, KVHeads: 1, HeadDimK: 512, Window: 128, DSV4: true,
		CompressRatios: ratios, KVSourceLayers: []int{2, 8, 14, 20},
		IndexSourceLayers: []int{2, 8, 14, 20, 24, 28, 32, 36}, IndexHeadDim: 128}
	kv := EstimateKV(&a, Options{Context: 1 << 20, KVType: f16()})
	// each source stores key + indexer (640 elements) per compressed row:
	// three at ratio 2 and one at ratio 1, 2 bytes each
	if want := float64((3*320 + 640) * 2); kv.BytesPerToken != want {
		t.Errorf("bytes/token %v, want %v", kv.BytesPerToken, want)
	}
	// 40 backbone layers keep window + ubatch = 640 -> 768 raw cells, plus
	// the compressor states of the four sources
	if want := int64(40*768*512*2 + 3*8*2*512 + 8*1*512); kv.FixedBytes != want {
		t.Errorf("fixed bytes %d, want %d", kv.FixedBytes, want)
	}
	var sum int64
	for _, b := range kv.PerLayer {
		sum += b
	}
	if sum != kv.TotalBytes {
		t.Errorf("per-layer sum %d != total %d", sum, kv.TotalBytes)
	}
	// 128K: 400 MiB of compressed KV + 30 MiB of windows (llama.cpp: 430.0 MiB)
	kv = EstimateKV(&a, Options{Context: 131072, KVType: f16()})
	if got := float64(kv.TotalBytes) / miB; got < 430 || got > 430.1 {
		t.Errorf("128K: %.2f MiB, want 430.0", got)
	}
}

func TestKVDeepSeekV4(t *testing.T) {
	// V4 has no KV source list: every compressed layer owns its rows. The
	// sizes are llama.cpp's for context 524288 and -ub 8192 (issue #27872):
	// raw 354.75 MiB, ratio-4 KV + indexer 2688 + 672 MiB, ratio-128 80 MiB,
	// states 1.31 + 0.33 + 10.00 MiB.
	ratios := make([]int, 43)
	for i := 0; i < 43; i++ {
		switch {
		case i >= 2 && i < 23:
			ratios[i] = 4
		case i >= 23 && i < 43:
			ratios[i] = 128
		}
	}
	a := model.Arch{Layers: 43, Heads: 64, KVHeads: 1, HeadDimK: 512, Window: 128, DSV4: true, CompressRatios: ratios, IndexHeadDim: 128}
	kv := EstimateKV(&a, Options{Context: 524288, UBatch: 8192, KVType: f16()})
	want := 354.75 + 2688 + 672 + 80 + 1.3125 + 0.328125 + 10
	if got := float64(kv.TotalBytes) / miB; got != want {
		t.Errorf("V4 at 512K: %.4f MiB, want %.4f", got, want)
	}
	if kv.Approx {
		t.Error("V4 layout follows llama.cpp and should not be marked approximate")
	}
}

func TestKVOverrideAndRecurrent(t *testing.T) {
	a := model.Arch{Layers: 4, Heads: 8, KVHeads: 8, HeadDimK: 64, HeadDimV: 64}
	kv := EstimateKV(&a, Options{Context: 1000, KVType: f16(), KVBytesPerTokenOverride: 10})
	if kv.TotalBytes != 10000 {
		t.Errorf("override total %d", kv.TotalBytes)
	}
	m := model.Arch{Layers: 3, LayerKinds: []model.LayerKind{model.LayerRecurrent, model.LayerRecurrent, model.LayerRecurrent}, RecurrentStateBytes: 1 << 20}
	kv = EstimateKV(&m, Options{Context: 1 << 20, Parallel: 2, KVType: f16()})
	if kv.TotalBytes != 6<<20 || kv.BytesPerToken != 0 {
		t.Errorf("mamba: total %d per token %v", kv.TotalBytes, kv.BytesPerToken)
	}
}

// The sizes below were read from llama-server b12803 logs (llama_kv_cache
// "size =" lines and sched_reserve "compute buffer size" lines).

const miB = 1 << 20

// sparkArch is Spark-X2.6-4B: 36 layers, every 4th full, window 512.
func sparkArch() *model.Arch {
	kinds := make([]model.LayerKind, 36)
	for i := range kinds {
		if (i+1)%4 != 0 {
			kinds[i] = model.LayerSliding
		}
	}
	return &model.Arch{Layers: 36, Hidden: 2560, Heads: 16, KVHeads: 4, HeadDimK: 256, HeadDimV: 256,
		Window: 512, LayerKinds: kinds, Vocab: 131072, FFN: 10240}
}

// gemma4Arch is Gemma 4 E2B: 35 layers, the last 20 reuse earlier KV, every
// 5th of the rest is full, sliding-window layers use 256-wide heads.
func gemma4Arch() *model.Arch {
	kinds := make([]model.LayerKind, 35)
	for i := range kinds {
		if (i+1)%5 != 0 {
			kinds[i] = model.LayerSliding
		}
	}
	return &model.Arch{Layers: 35, Hidden: 1536, Heads: 8, KVHeads: 1, HeadDimK: 512, HeadDimV: 512,
		HeadDimKSWA: 256, HeadDimVSWA: 256, Window: 512, LayerKinds: kinds, SharedKVLayers: 20,
		Vocab: 262144, FFN: 12288, PerLayerEmbd: 256}
}

func miniCPMArch() *model.Arch {
	return &model.Arch{Layers: 42, Hidden: 2048, Heads: 16, KVHeads: 2, HeadDimK: 128, HeadDimV: 128, Vocab: 130560, FFN: 6144}
}

func TestKVSlidingWindowMeasured(t *testing.T) {
	q8, _ := LookupKVType("q8_0")
	cases := []struct {
		name string
		arch *model.Arch
		o    Options
		mib  float64
	}{
		{"spark 4K", sparkArch(), Options{Context: 4096, KVType: f16()}, 144 + 108},
		{"spark 8K q8_0", sparkArch(), Options{Context: 8192, KVType: q8}, 153 + 57.375},
		// each sequence gets its own window + batch cells
		{"spark 4K x2", sparkArch(), Options{Context: 4096, Parallel: 2, KVType: f16()}, 288 + 216},
		{"spark 2K x4", sparkArch(), Options{Context: 2048, Parallel: 4, KVType: f16()}, 288 + 432},
		// 512 + 128 cells round up to 768
		{"spark 4K -ub 128", sparkArch(), Options{Context: 4096, UBatch: 128, KVType: f16()}, 144 + 81},
		{"spark 4K -ub 2048", sparkArch(), Options{Context: 4096, UBatch: 2048, KVType: f16()}, 144 + 270},
		// narrower heads in the sliding-window layers, KV shared by the last 20
		{"gemma4 4K", gemma4Arch(), Options{Context: 4096, KVType: f16()}, 24 + 12},
		{"gemma4 4K -ub 2048", gemma4Arch(), Options{Context: 4096, UBatch: 2048, KVType: f16()}, 24 + 30},
	}
	for _, c := range cases {
		kv := EstimateKV(c.arch, c.o)
		if got := float64(kv.TotalBytes) / miB; got != c.mib {
			t.Errorf("%s: %.3f MiB, llama.cpp allocates %.3f", c.name, got, c.mib)
		}
		var sum int64
		for _, b := range kv.PerLayer {
			sum += b
		}
		if sum != kv.TotalBytes {
			t.Errorf("%s: per-layer sum %d != total %d", c.name, sum, kv.TotalBytes)
		}
	}
}

func TestKVContextPadding(t *testing.T) {
	// llama.cpp rounds the context up to a multiple of 256 cells.
	a := miniCPMArch()
	if got, want := EstimateKV(a, Options{Context: 5000, KVType: f16()}).TotalBytes, EstimateKV(a, Options{Context: 5120, KVType: f16()}).TotalBytes; got != want {
		t.Errorf("context 5000: %d bytes, want the 5120-cell size %d", got, want)
	}
}

func TestComputeMeasured(t *testing.T) {
	// measured = device + host compute buffers, MiB
	cases := []struct {
		name     string
		arch     *model.Arch
		o        Options
		measured float64
	}{
		{"minicpm 4K", miniCPMArch(), Options{Context: 4096}, 56 + 20},
		{"minicpm 48K", miniCPMArch(), Options{Context: 49152}, 124 + 64},
		{"minicpm 4K -ub 128", miniCPMArch(), Options{Context: 4096, UBatch: 128}, 18 + 5},
		{"minicpm 4K -ub 2048", miniCPMArch(), Options{Context: 4096, UBatch: 2048}, 224 + 80},
		{"minicpm 8K x4", miniCPMArch(), Options{Context: 8192, Parallel: 4}, 93 + 24},
		{"spark 4K", sparkArch(), Options{Context: 4096}, 86 + 25},
		{"spark 8K", sparkArch(), Options{Context: 8192}, 106 + 29},
		{"spark 2K x4", sparkArch(), Options{Context: 2048, Parallel: 4}, 152 + 23},
		{"spark 4K -ub 2048", sparkArch(), Options{Context: 4096, UBatch: 2048}, 346 + 106},
		{"gemma4 4K", gemma4Arch(), Options{Context: 4096}, 123 + 35},
	}
	for _, c := range cases {
		c.o.KVType = f16()
		got := float64(Compute(c.arch, c.o)) / miB
		// a heuristic: allow 15 MiB under and the larger of 50 MiB / 20% over
		if lo, hi := c.measured-15, c.measured+max(50, c.measured*0.2); got < lo || got > hi {
			t.Errorf("%s: %.0f MiB, measured %.0f (want %.0f..%.0f)", c.name, got, c.measured, lo, hi)
		}
	}
}

func TestComputeMoE(t *testing.T) {
	// Routed experts in use run side by side: 8 experts of width 768 are
	// wider than three 6144-wide tensors would suggest for one expert, and
	// far narrower than 8 full-width ones.
	dense := &model.Arch{Layers: 48, Hidden: 2048, Vocab: 151936, FFN: 6144}
	moe := &model.Arch{Layers: 48, Hidden: 2048, Vocab: 151936, FFN: 6144, Experts: 128, ExpertsUsed: 8, ExpertFFN: 768}
	o := Options{Context: 8192, KVType: f16()}
	d, m := Compute(dense, o), Compute(moe, o)
	if m <= d || m > 2*d {
		t.Errorf("MoE compute %d vs dense %d", m, d)
	}
}

func TestComputeTwoGPUs(t *testing.T) {
	// llama-server b12803 on two RTX 3090s, 8K context: both cards' compute
	// buffers plus the host's, MiB.
	granite := &model.Arch{Layers: 40, Hidden: 4096, Heads: 32, KVHeads: 8, HeadDimK: 128, HeadDimV: 128, Vocab: 100352, FFN: 12800}
	cases := []struct {
		name     string
		arch     *model.Arch
		measured float64
	}{
		{"minicpm", miniCPMArch(), 132 + 96 + 72},
		{"spark", sparkArch(), 171 + 126 + 86},
		{"granite 8b", granite, 235 + 163 + 112},
	}
	for _, c := range cases {
		got := float64(Compute(c.arch, Options{Context: 8192, KVType: f16(), GPUs: 2})) / miB
		if got < c.measured*0.95 || got > c.measured*1.2 {
			t.Errorf("%s on 2 GPUs: %.0f MiB, measured %.0f", c.name, got, c.measured)
		}
		one := float64(Compute(c.arch, Options{Context: 8192, KVType: f16()})) / miB
		if got < 2*one {
			t.Errorf("%s: 2 GPUs %.0f MiB should be over twice one GPU's %.0f", c.name, got, one)
		}
	}
	// The masks dominate at long contexts: at 262K on two cards they take
	// 24 bytes per cell (512 x 262144 cells = 3 GiB).
	if got := float64(Compute(granite, Options{Context: 262144, KVType: f16(), GPUs: 2})) / (1 << 30); got < 3.2 || got > 3.8 {
		t.Errorf("262K on 2 GPUs: %.2f GiB", got)
	}
}

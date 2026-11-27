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

func TestKVDeepSeekV4(t *testing.T) {
	ratios := make([]int, 43)
	for i := 2; i < 20; i++ {
		ratios[i] = 2
	}
	for i := 20; i < 40; i++ {
		ratios[i] = 1
	}
	a := model.Arch{Layers: 40, Heads: 64, KVHeads: 1, HeadDimK: 512, Window: 128,
		CompressRatios: ratios, KVSourceLayers: []int{2, 8, 14, 20},
		IndexSourceLayers: []int{2, 8, 14, 20, 24, 28, 32, 36}, IndexHeadDim: 128}
	kv := EstimateKV(&a, Options{Context: 1 << 20, KVType: f16()})
	// sources at ratio 2 (×3) and 1 (×1): KV 3*256+512 elems, indexer 3*64+128 elems, ×2 bytes
	if want := float64((3*256+512)*2 + (3*64+128)*2); kv.BytesPerToken != want {
		t.Errorf("bytes/token %v, want %v", kv.BytesPerToken, want)
	}
	if want := int64(43 * 128 * 512 * 2); kv.FixedBytes != want {
		t.Errorf("window bytes %d, want %d", kv.FixedBytes, want)
	}
	var sum int64
	for _, b := range kv.PerLayer {
		sum += b
	}
	if sum != kv.TotalBytes {
		t.Errorf("per-layer sum %d != total %d", sum, kv.TotalBytes)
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

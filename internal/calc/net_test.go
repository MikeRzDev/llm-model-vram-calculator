package calc

import (
	"context"
	"math"
	"os"
	"testing"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/source"
)

// Network tests hit huggingface.co; run with VRAMCALC_NET=1 go test ./internal/calc/
func netOnly(t *testing.T) {
	if os.Getenv("VRAMCALC_NET") == "" {
		t.Skip("set VRAMCALC_NET=1 to run network tests")
	}
}

func open(t *testing.T, url string) *source.Repo {
	ref, err := hf.ParseURL(url)
	if err != nil {
		t.Fatal(err)
	}
	r, err := source.Open(context.Background(), hf.NewClient(""), ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestNetDeepSeekSafetensors(t *testing.T) {
	netOnly(t)
	r := open(t, "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash")
	v := r.Variants[0]
	if err := r.Load(context.Background(), v, nil); err != nil {
		t.Fatal(err)
	}
	tot := v.Weights.Total()
	// header byte sizes must add up to the file sizes minus the headers
	if diff := v.Bytes - tot.Bytes; diff < 0 || diff > 64<<20 {
		t.Errorf("weights %d vs files %d", tot.Bytes, v.Bytes)
	}
	if r.Info.Safetensors != nil {
		api := float64(r.Info.Safetensors.Total)
		if math.Abs(float64(tot.Params)-api)/api > 0.02 {
			t.Errorf("params %d vs HF API %d", tot.Params, r.Info.Safetensors.Total)
		}
	}
	if v.Weights.Groups[model.GroupLookup].Bytes < 150*hw.GB {
		t.Errorf("engram tables not detected: %+v", v.Weights.Groups)
	}
	res := Run(Input{Repo: r, Variant: v, Arch: r.ArchFor(v)}, Settings{Context: 1 << 20, KVType: estimate.KVTypes[0],
		HW: hw.Hardware{VRAM: 80 * hw.GB, GPUs: 1, RAM: 1024 * hw.GB}})
	if res.KV.TotalBytes > 8*hw.GB || res.KV.TotalBytes < hw.GB {
		t.Errorf("1M-token KV = %d bytes, expected a few GiB for compressed attention", res.KV.TotalBytes)
	}
}

func TestNetUnslothGGUF(t *testing.T) {
	netOnly(t)
	r := open(t, "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
	v, err := r.FindVariant("UD-Q4_K_XL")
	if err != nil {
		t.Fatal(err)
	}
	if err := r.Load(context.Background(), v, nil); err != nil {
		t.Fatal(err)
	}
	tot := v.Weights.Total().Bytes
	if diff := v.Bytes - tot; diff < 0 || diff > 64<<20 {
		t.Errorf("tensor bytes %d vs shard sizes %d", tot, v.Bytes)
	}
	if len(r.ExtrasOf(source.ExtraLookup)) == 0 || len(r.ExtrasOf(source.ExtraMMProj)) == 0 {
		t.Errorf("extras not detected: %+v", r.Extras)
	}
	if a := r.ArchFor(v); a.Layers != 40 || len(a.KVSourceLayers) == 0 {
		t.Errorf("arch from GGUF = %+v", a)
	}
}

// The YaRN recipe comes from the model card, or from the base model's card
// when a quantizer's own card leaves it out.
func TestNetYaRNFromCards(t *testing.T) {
	netOnly(t)
	for url, want := range map[string]int{
		"https://huggingface.co/Qwen/Qwen3-8B-GGUF":              131072, // its own card: llama.cpp flags
		"https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF":    131072, // no recipe of its own: base_model Qwen/Qwen3-8B
		"https://huggingface.co/bartowski/Qwen_QwQ-32B-GGUF":     0,      // recipe from Qwen/QwQ-32B, but the file already says 131072
		"https://huggingface.co/unsloth/Qwen3-30B-A3B-128K-GGUF": 0,      // the file is already extended
	} {
		r := open(t, url)
		v := r.PreferredVariant()
		if v == nil {
			v = r.DefaultVariant()
		}
		if err := r.Load(context.Background(), v, nil); err != nil {
			t.Fatal(err)
		}
		if got := YaRNContext(r.ArchFor(v)); got != want {
			t.Errorf("%s: YaRN context %d, want %d (recipe %+v, trained %d)", url, got, want, r.YaRN, r.ArchFor(v).MaxContext)
		}
	}
}

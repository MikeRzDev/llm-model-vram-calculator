package calc

import (
	"math"
	"testing"

	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/source"
)

func speedFor(w *model.Weights, a *model.Arch, mc Machine) SpeedRow {
	in := Input{Variant: &source.Variant{Format: source.FormatGGUF, Weights: w}, Arch: a}
	s := Settings{Context: 8192, GPUOverhead: G / 2}
	kv := synthKV(len(w.Layers), G/64)
	si := newSpeedInputs(in, s, w, kv, G/4)
	return si.onMachine(mc)
}

func withParams(w *model.Weights) *model.Weights {
	for g := model.Group(0); g < model.NumGroups; g++ {
		w.Groups[g].Params = w.Groups[g].Bytes * 2 // ~4 bits per weight
	}
	return w
}

func TestSpeedBandwidthBound(t *testing.T) {
	// 8 GiB dense model on a 1000 GB/s GPU: ~8.6 GB per token at 75%
	// efficiency -> ~11 ms + overhead -> ~80 tok/s.
	w := withParams(synth(32, G/4, 0, G/2, G/2))
	a := &model.Arch{Layers: 32}
	gpu := Machine{Tier: "t", PerGPU: 24, MaxGPUs: 1, GPUBW: 1000, GPUTFLOPS: 100, RAMBW: 90, CPUTFLOPS: 2}
	r := speedFor(w, a, gpu)
	if r.Placement != "all on GPU" || r.GenEmpty < 60 || r.GenEmpty > 100 {
		t.Errorf("dense on GPU: %+v", r)
	}
	if r.GenFull >= r.GenEmpty {
		t.Errorf("full context not slower: %v >= %v", r.GenFull, r.GenEmpty)
	}
	fast := gpu
	fast.GPUBW = 3000
	if f := speedFor(w, a, fast); f.GenEmpty <= r.GenEmpty {
		t.Errorf("3x bandwidth not faster: %v <= %v", f.GenEmpty, r.GenEmpty)
	}
	cpu := Machine{Tier: "c", RAMBW: 50, CPUTFLOPS: 1}
	c := speedFor(w, a, cpu)
	if c.Placement != "CPU only" || c.GenEmpty > r.GenEmpty/5 {
		t.Errorf("CPU only: %+v", c)
	}
	small := gpu
	small.PerGPU = 4
	if s := speedFor(w, a, small); s.GenEmpty >= r.GenEmpty || s.Placement == "all on GPU" {
		t.Errorf("partial offload: %+v", s)
	}
}

func TestSpeedMoE(t *testing.T) {
	// 40 layers, 80 GiB experts with 8 of 128 active: only ~5 GiB of experts
	// per token, so it runs far faster than an 85 GiB dense model would.
	w := withParams(synth(40, G/8, 2*G, G/2, G/2))
	a := &model.Arch{Layers: 40, Experts: 128, ExpertsUsed: 8}
	big := Machine{Tier: "b", PerGPU: 141, MaxGPUs: 1, GPUBW: 4800, GPUTFLOPS: 400, RAMBW: 300, CPUTFLOPS: 4}
	r := speedFor(w, a, big)
	if r.Placement != "all on GPU" || r.GenEmpty < 120 {
		t.Errorf("MoE on a big GPU: %+v", r)
	}
	dense := speedFor(w, &model.Arch{Layers: 40}, big) // the same bytes, all read for every token
	if r.GenEmpty < 3*dense.GenEmpty {
		t.Errorf("MoE %.0f tok/s should be several times the dense %.0f", r.GenEmpty, dense.GenEmpty)
	}
	// Experts offloaded: generation bound by RAM, prompts by PCIe.
	mid := Machine{Tier: "m", PerGPU: 24, MaxGPUs: 1, GPUBW: 1000, GPUTFLOPS: 165, RAMBW: 90, CPUTFLOPS: 2}
	o := speedFor(w, a, mid)
	if o.GenEmpty >= r.GenEmpty || o.Prompt >= r.Prompt/10 {
		t.Errorf("expert offload not slower: %+v vs %+v", o, r)
	}
}

func TestYourMachine(t *testing.T) {
	mc, assumed := YourMachine(hw.Hardware{Unified: true, GPUName: "Apple M3 Max", RAM: 36 * G, VRAM: 27 * G}, 0, 0)
	if mc.RAMBW != 300 || assumed != "" {
		t.Errorf("binned M3 Max: %+v %q", mc, assumed)
	}
	mc, _ = YourMachine(hw.Hardware{Unified: true, GPUName: "Apple M3 Max", RAM: 64 * G}, 0, 0)
	if mc.RAMBW != 400 {
		t.Errorf("full M3 Max: %v", mc.RAMBW)
	}
	mc, assumed = YourMachine(hw.Hardware{VRAM: 24 * G, GPUs: 1, GPUName: "NVIDIA GeForce RTX 4060 Ti"}, 0, 0)
	if mc.GPUBW != 288 || assumed == "" {
		t.Errorf("4060 Ti: %+v %q", mc, assumed)
	}
	mc, assumed = YourMachine(hw.Hardware{VRAM: 24 * G, GPUs: 1, GPUName: "Mystery GPU"}, 700, 120)
	if mc.GPUBW != 700 || mc.RAMBW != 120 || assumed != "" {
		t.Errorf("overrides: %+v %q", mc, assumed)
	}
}

func TestFindChip(t *testing.T) {
	cases := []struct {
		name string
		want string // "" = no match
	}{
		{"NVIDIA GeForce RTX 4090", "RTX 4090"},
		{"NVIDIA GeForce RTX 4060 Ti", "RTX 4060 Ti"},
		{"NVIDIA GeForce RTX 4070 Ti SUPER", "RTX 4070 Ti SUPER"},
		{"NVIDIA GeForce RTX 2060 SUPER", "RTX 2060 SUPER"},
		{"2× NVIDIA GeForce RTX 3090", "RTX 3090"},
		{"NVIDIA RTX A6000", "RTX A6000"},
		{"NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada"},
		{"NVIDIA A100-SXM4-80GB", "A100-SXM4-80GB"},
		{"NVIDIA A100-PCIE-40GB", "A100"},
		{"NVIDIA H100 80GB HBM3", "H100"},
		{"NVIDIA L40S", "L40S"},
		{"Tesla T4", "T4"},
		// names that only contain another card's name
		{"NVIDIA RTX A1000", ""},
		{"NVIDIA T400 4GB", ""},
		{"NVIDIA RTX A4000", ""},
		{"NVIDIA GeForce RTX 5090 Laptop GPU", ""},
		{"NVIDIA GeForce RTX 4050", ""},
	}
	for _, c := range cases {
		got, ok := findChip(c.name, nvidiaChips)
		if (c.want == "") == ok || got.match != c.want {
			t.Errorf("findChip(%q) = %q (%v), want %q", c.name, got.match, ok, c.want)
		}
	}
	for name, want := range map[string]string{"Apple M3 Max": "M3 Max", "Apple M5 Ultra": "M5 Ultra", "Apple M5": "M5", "Apple M6": "M6", "Apple M9 Max": ""} {
		got, ok := findAppleChip(name)
		if (want == "") == ok || got.match != want {
			t.Errorf("findAppleChip(%q) = %q (%v), want %q", name, got.match, ok, want)
		}
	}
	// The 30-core-GPU M3 Max is sold with 36 or 96 GB.
	for gb, bw := range map[int64]float64{36: 300, 96: 300, 48: 400, 128: 400} {
		if mc, _ := YourMachine(hw.Hardware{Unified: true, GPUName: "Apple M3 Max", RAM: gb * G, VRAM: G}, 0, 0); mc.RAMBW != bw {
			t.Errorf("M3 Max %d GB: %v GB/s, want %v", gb, mc.RAMBW, bw)
		}
	}
}

func TestSpeedNeverInfinite(t *testing.T) {
	// A header-less checkpoint: bytes but no parameter counts and no layers.
	w := &model.Weights{}
	w.Groups[model.GroupDense].Bytes = 13 * G
	in := Input{Variant: &source.Variant{Format: source.FormatPyTorch, Weights: w}, Arch: &model.Arch{}}
	s := Settings{Context: 4096, GPUOverhead: G / 2}
	si := newSpeedInputs(in, s, w, synthKV(0, 0), G/4)
	for _, mc := range Ladder {
		r := si.onMachine(mc)
		for _, v := range []float64{r.GenEmpty, r.GenFull, r.Prompt} {
			if math.IsInf(v, 0) || math.IsNaN(v) || v <= 0 {
				t.Errorf("%s: %+v", mc.Tier, r)
			}
		}
	}
}

// usersOn is the speed row for n parallel users, each with its own cache.
func usersOn(w *model.Weights, a *model.Arch, mc Machine, n int) SpeedRow {
	in := Input{Variant: &source.Variant{Format: source.FormatGGUF, Weights: w}, Arch: a}
	s := Settings{Context: 8192, Parallel: n, GPUOverhead: G / 2}
	kv := synthKV(len(w.Layers), int64(n)*G/16)
	return newSpeedInputs(in, s, w, kv, G/4).onMachine(mc)
}

// The figures are what each user gets with all users active on full
// contexts: the level the machine can promise to every one of them.
func TestSpeedParallelUsers(t *testing.T) {
	gpu := Machine{Tier: "t", PerGPU: 96, MaxGPUs: 1, GPUBW: 1000, GPUTFLOPS: 100, RAMBW: 90, CPUTFLOPS: 2}
	dense := withParams(synth(32, G/4, 0, G/2, G/2))
	a := &model.Arch{Layers: 32}
	one, eight := usersOn(dense, a, gpu, 1), usersOn(dense, a, gpu, 8)
	if one.Users != 1 || eight.Users != 8 || one.Placement != "all on GPU" || eight.Placement != "all on GPU" {
		t.Fatalf("rows: %+v / %+v", one, eight)
	}
	// Every user's cache is read on every step: a user gets less than alone.
	if eight.GenFull >= one.GenFull*0.6 {
		t.Errorf("8 users on full contexts: %.1f tok/s each, alone %.1f", eight.GenFull, one.GenFull)
	}
	// The machine as a whole still does more, though not 8 times more.
	if total := 8 * eight.GenFull; total <= one.GenFull || total >= 8*one.GenFull {
		t.Errorf("total with 8 users %.1f tok/s, one user %.1f", total, one.GenFull)
	}
	// With empty contexts a dense model shares its weights across the batch:
	// only the arithmetic for the other tokens is added.
	if eight.GenEmpty >= one.GenEmpty || eight.GenEmpty < one.GenEmpty*0.7 {
		t.Errorf("empty contexts: %.1f tok/s each with 8 users, %.1f alone", eight.GenEmpty, one.GenEmpty)
	}
	// A prompt batch is shared by the users.
	if d := eight.Prompt*8 - one.Prompt; math.Abs(d) > one.Prompt*0.01 {
		t.Errorf("prompt: %.1f tok/s each with 8 users, %.1f alone", eight.Prompt, one.Prompt)
	}

	// MoE: every user's token routes to its own experts, so more of them are
	// read per step, up to all of them.
	moe := withParams(synth(40, G/8, 2*G, G/2, G/2))
	am := &model.Arch{Layers: 40, Experts: 128, ExpertsUsed: 8}
	big := gpu
	big.PerGPU = 192
	m1, m16, m512 := usersOn(moe, am, big, 1), usersOn(moe, am, big, 16), usersOn(moe, am, big, 512)
	if m16.GenEmpty >= m1.GenEmpty*0.5 || m512.GenEmpty >= m16.GenEmpty {
		t.Errorf("MoE, empty contexts: %.1f alone, %.1f with 16, %.2f with 512", m1.GenEmpty, m16.GenEmpty, m512.GenEmpty)
	}
	si := newSpeedInputs(Input{Arch: am}, Settings{Parallel: 16}, moe, synthKV(40, G), 0)
	if want := 1 - math.Pow(1-8.0/128, 16); math.Abs(si.fracLoad-want) > 1e-9 || si.frac != 8.0/128 {
		t.Errorf("experts read per step: %.4f, want %.4f (one token: %.4f)", si.fracLoad, want, si.frac)
	}
	if one := newSpeedInputs(Input{Arch: am}, Settings{Parallel: 1}, moe, synthKV(40, G), 0); one.fracLoad != one.frac {
		t.Errorf("one user reads %.4f of the experts, not %.4f", one.fracLoad, one.frac)
	}
}

package calc

import (
	"testing"

	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/source"
)

func speedFor(w *model.Weights, a *model.Arch, mc Machine) SpeedRow {
	in := Input{Variant: &source.Variant{Weights: w}, Arch: a}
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
	if r.Placement != "all on GPU" || r.GenEmpty < 150 {
		t.Errorf("MoE on a big GPU: %+v", r)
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

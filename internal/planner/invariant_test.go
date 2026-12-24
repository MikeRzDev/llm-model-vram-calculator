package planner

import (
	"math/rand"
	"testing"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
)

// Whatever the model and the machine: every byte is placed once, the items
// add up to the totals, and a plan that claims to fit does.
func TestPlacementAddsUp(t *testing.T) {
	rnd := rand.New(rand.NewSource(1))
	size := func(max int64) int64 { return rnd.Int63n(max + 1) }
	some := func(max int64) int64 { return size(max) * int64(rnd.Intn(2)) }
	for i := 0; i < 20000; i++ {
		n := rnd.Intn(5)
		w := &model.Weights{}
		kv := estimate.KV{}
		moe := rnd.Intn(2) == 0
		for l := 0; l < n; l++ {
			ls := model.LayerStat{Dense: model.Stat{Bytes: size(4 << 30)}}
			if moe && l > 0 {
				ls.Experts.Bytes = size(8 << 30)
			}
			w.Layers = append(w.Layers, ls)
			w.Groups[model.GroupDense].Bytes += ls.Dense.Bytes
			w.Groups[model.GroupExperts].Bytes += ls.Experts.Bytes
			kv.PerLayer = append(kv.PerLayer, size(2<<30))
			kv.TotalBytes += kv.PerLayer[l]
		}
		w.Groups[model.GroupDense].Bytes += some(1 << 30)
		w.Groups[model.GroupEmbed].Bytes = some(2 << 30)
		w.Groups[model.GroupLookup].Bytes = some(8 << 30)
		w.Groups[model.GroupOutput].Bytes = some(2 << 30)
		w.Groups[model.GroupVision].Bytes = some(1 << 30)
		w.Groups[model.GroupDraft].Bytes = some(1 << 30)
		if rnd.Intn(4) == 0 {
			w.LazyBytes = w.Groups[model.GroupLookup].Bytes
			w.Unloaded = w.Groups[model.GroupDraft].Bytes
		}
		kv.TotalBytes += some(1 << 20)
		h := hw.Hardware{VRAM: some(48 << 30), RAM: some(64 << 30)}
		if h.VRAM > 0 {
			h.GPUs = 1 + rnd.Intn(4)
		}
		if rnd.Intn(3) == 0 && h.RAM > 0 {
			h = hw.Hardware{Unified: true, GPUs: 1, RAM: h.RAM, VRAM: hw.MetalBudget(h.RAM)}
		}
		r := Request{W: w, KV: kv, Compute: size(1 << 30), MMProj: some(1 << 30), Draft: some(1 << 30), HW: h, AllOnGPU: rnd.Intn(4) == 0}
		p := Place(r)

		var gpu, cpu int64
		for _, it := range p.Items {
			if it.GPU < 0 || it.CPU < 0 {
				t.Fatalf("case %d: negative item %+v in %+v", i, it, p)
			}
			gpu += it.GPU
			cpu += it.CPU
		}
		ram := p.RAMUsed
		if h.Unified {
			ram -= p.VRAMUsed // the pool's figure includes the GPU side
			if p.tiedGPU > 0 {
				ram += p.tiedGPU - w.Groups[model.GroupEmbed].Bytes // the shared embeddings are listed once
			}
		}
		if gpu != p.VRAMUsed || cpu != ram {
			t.Fatalf("case %d (%+v): items add up to %d GPU + %d RAM, totals say %d + %d\n%+v", i, h, gpu, cpu, p.VRAMUsed, ram, p)
		}
		if p.Verdict != DoesNotFit && (p.VRAMUsed > h.VRAM || h.RAM > 0 && p.RAMUsed > RAMBudget(h.RAM)) {
			t.Fatalf("case %d (%+v): claims to fit with %d VRAM and %d RAM used", i, h, p.VRAMUsed, p.RAMUsed)
		}
		if p.Verdict == DoesNotFit && p.ShortBy <= 0 {
			t.Fatalf("case %d: does not fit, but is short by %d", i, p.ShortBy)
		}
		// nothing is lost: what is resident is somewhere (the CPU's own
		// compute buffer and the tied output copy come on top)
		if need := resident(r) + kv.TotalBytes + r.Compute; gpu-p.tiedGPU+cpu < need-w.Groups[model.GroupEmbed].Bytes*int64(b2i(p.tiedGPU > 0)) {
			t.Fatalf("case %d (%+v): %d bytes needed, %d placed\n%+v", i, h, need, gpu+cpu, p)
		}
	}
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

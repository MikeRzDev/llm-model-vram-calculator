package calc

import (
	"sort"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
)

// MinSpec is the smallest hardware that runs a configuration (model variant,
// context, parallel sequences, KV type, extras), worked out with the same
// placement rules as the fit verdict, independent of the local machine.
type MinSpec struct {
	// FullGPU: everything on one discrete GPU (RAM only holds embeddings /
	// lookup tables).
	FullGPU Tier `json:"full_gpu"`
	// ExpertOffload (MoE only): attention, dense weights and KV on the GPU,
	// every routed expert in RAM (llama.cpp --n-cpu-moe).
	ExpertOffload *Tier `json:"expert_offload,omitempty"`
	// GPUOptions lists, for common cards, the fewest GPUs that run fully on GPU.
	GPUOptions []GPUOption `json:"gpu_options"`
	// Unified: Apple Silicon unified memory.
	Unified UnifiedTier `json:"apple_silicon"`
	// CPURAM: system RAM to run on the CPU alone.
	CPURAM int64 `json:"cpu_only_ram_bytes"`
}

// Tier is a GPU VRAM + system RAM requirement.
type Tier struct {
	VRAM int64 `json:"vram_bytes"`
	RAM  int64 `json:"ram_bytes"`
}

// GPUOption is a card count that runs the configuration fully on GPU.
type GPUOption struct {
	Card   string `json:"card"`
	GB     int    `json:"nominal_gb"` // the size the card is sold as
	PerGPU int64  `json:"vram_per_gpu_bytes"`
	Count  int    `json:"count"`
	RAM    int64  `json:"ram_bytes"`
}

// UnifiedTier is the Apple Silicon requirement.
type UnifiedTier struct {
	// RAM fully GPU-accelerated at the default Metal working-set limit.
	RAM int64 `json:"ram_bytes"`
	// RAMRaisedLimit runs fully on GPU after raising iogpu.wired_limit_mb;
	// 0 if it is not below RAM.
	RAMRaisedLimit int64 `json:"ram_raised_limit_bytes,omitempty"`
	// Mac is the smallest standard Mac memory size (GB) covering RAM.
	Mac int `json:"smallest_mac_gb,omitempty"`
}

// Card is a GPU model offered as an example.
type Card struct {
	Name string
	GB   int   // the size it is sold as
	MiB  int64 // what nvidia-smi reports as its total (the smaller card of a pair)
}

// Cards are common GPUs. Their usable memory is a little below the nominal
// size; an L40S or A40 has 45 GiB, not 48.
var Cards = []Card{
	{"8 GB (RTX 4060 / 3070)", 8, 8188},
	{"12 GB (RTX 3060 / 4070)", 12, 12282},
	{"16 GB (RTX 4080 / 5080)", 16, 16303},
	{"24 GB (RTX 3090 / 4090)", 24, 24564},
	{"32 GB (RTX 5090)", 32, 32607},
	{"48 GB (L40S / A40)", 48, 46068},
	{"48 GB (RTX A6000)", 48, 49140},
	{"80 GB (A100 / H100)", 80, 81559},
	{"96 GB (RTX PRO 6000)", 96, 97887},
	{"141 GB (H200)", 141, 143771},
	{"180 GB (B200)", 180, 183359},
	{"192 GB (MI300X)", 192, 196608},
	{"288 GB (B300 / MI355X)", 288, 294912},
}

// MaxGPUs is the largest card count considered (one node).
const MaxGPUs = 8

// MacSizes are the unified memory sizes (GB) Apple Silicon Macs ship with.
var MacSizes = []int{8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512}

const mib = 1 << 20

// MinSpecs computes the minimum hardware for in under s (s.HW is ignored).
func MinSpecs(in Input, s Settings) MinSpec {
	w := in.Weights(s)
	kv := estimate.EstimateKV(in.Arch, s.opts())
	compute := estimate.Compute(in.Arch, s.opts())
	return minSpecs(in, s, w, kv, compute)
}

func minSpecs(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64) MinSpec {
	planOn := func(h hw.Hardware) planner.Plan {
		s2 := s
		s2.HW = h
		return place(in, s2, w, kv, compute)
	}
	discrete := func(vram int64, gpus int) planner.Plan {
		// RAM 0 = unlimited: the planner reports what it would use.
		return planOn(hw.Hardware{VRAM: vram, GPUs: gpus})
	}
	// Upper bound for every search: all bytes, with a tied output head
	// duplicated, plus overhead.
	total := w.Resident() + in.extraBytes(s.MMProj) + in.draftBytes(s) + kv.TotalBytes + compute
	// ... and the multi-GPU compute buffers and split allowance.
	hi := 4*total + planner.Overhead(s.GPUOverhead)*MaxGPUs + 16*hw.GB

	var ms MinSpec
	fullGPU := func(p planner.Plan) bool { return p.Verdict == planner.FitsGPU }
	if v := searchMin(hi, func(b int64) bool { return fullGPU(discrete(b, 1)) }); v > 0 {
		ms.FullGPU = Tier{VRAM: v, RAM: ramFor(discrete(v, 1).RAMUsed)}
	}
	if w.HasExperts() {
		// The smallest VRAM where every layer's attention is on the GPU.
		allLayers := func(p planner.Plan) bool { return p.Verdict != planner.DoesNotFit && p.NGL == p.Layers && p.Layers > 0 }
		if v := searchMin(hi, func(b int64) bool { return allLayers(discrete(b, 1)) }); v > 0 && v < ms.FullGPU.VRAM {
			ms.ExpertOffload = &Tier{VRAM: v, RAM: ramFor(discrete(v, 1).RAMUsed)}
		}
	}
	for _, c := range Cards {
		per := c.MiB * mib
		for n := 1; n <= MaxGPUs; n++ {
			if p := discrete(per*int64(n), n); fullGPU(p) {
				ms.GPUOptions = append(ms.GPUOptions, GPUOption{Card: c.Name, GB: c.GB, PerGPU: per, Count: n, RAM: ramFor(p.RAMUsed)})
				break
			}
		}
	}

	unified := func(ram int64) planner.Plan {
		return planOn(hw.Hardware{Unified: true, GPUs: 1, RAM: ram, VRAM: hw.MetalBudget(ram)})
	}
	ms.Unified.RAM = searchMin(hi*2, func(b int64) bool { return fullGPU(unified(b)) })
	// Raised limit: the working set may grow to the pool minus 2 GiB of
	// headroom (the planner's iogpu.wired_limit_mb hint uses the same margin).
	raised := func(ram int64) planner.Plan {
		limit := max(planner.RAMBudget(ram)-2*hw.GB, hw.MetalBudget(ram))
		return planOn(hw.Hardware{Unified: true, GPUs: 1, RAM: ram, VRAM: limit})
	}
	if r := searchMin(hi*2, func(b int64) bool { return fullGPU(raised(b)) }); r > 0 && r < ms.Unified.RAM {
		ms.Unified.RAMRaisedLimit = r
	}
	for _, gb := range MacSizes {
		if int64(gb)*hw.GB >= ms.Unified.RAM {
			ms.Unified.Mac = gb
			break
		}
	}

	ms.CPURAM = ramFor(planOn(hw.Hardware{}).RAMUsed)
	return ms
}

// ramFor is the system RAM needed for used bytes once the OS has its share,
// rounded up to a whole MiB.
func ramFor(used int64) int64 {
	if used <= 0 {
		return 0
	}
	return roundUpMiB(planner.RAMFor(used))
}

func roundUpMiB(b int64) int64 { return (b + mib - 1) / mib * mib }

// searchMin returns the smallest byte count (MiB granularity) in (0, hi]
// for which ok holds, assuming ok is monotone; 0 if ok(hi) is false.
func searchMin(hi int64, ok func(int64) bool) int64 {
	lo, top := int64(0), (hi+mib-1)/mib
	if !ok(top * mib) {
		return 0
	}
	for lo < top {
		mid := (lo + top) / 2
		if mid > 0 && ok(mid*mib) {
			top = mid
		} else {
			lo = mid + 1
		}
	}
	return top * mib
}

// DisplayOptions picks a short list of GPU options to show: the smallest card
// that fits on its own, then multi-GPU setups of up to three smaller cards.
func (ms MinSpec) DisplayOptions() []GPUOption {
	var single *GPUOption
	var multi []GPUOption
	for i, o := range ms.GPUOptions {
		if o.Count == 1 {
			if single == nil {
				single = &ms.GPUOptions[i]
			}
			continue
		}
		multi = append(multi, o)
	}
	var out []GPUOption
	if single != nil {
		out = append(out, *single)
		var smaller []GPUOption
		for _, o := range multi {
			if o.PerGPU < single.PerGPU {
				smaller = append(smaller, o)
			}
		}
		multi = smaller
	}
	// Largest cards first: fewer GPUs is the more practical setup.
	sort.SliceStable(multi, func(i, j int) bool { return multi[i].PerGPU > multi[j].PerGPU })
	if len(multi) > 3 {
		multi = multi[:3]
	}
	return append(out, multi...)
}

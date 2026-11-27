package calc

import (
	"fmt"
	"strings"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
)

// Speed model (an estimate, roughly ±30%):
//
//   - Generating a token reads every active weight once plus this sequence's
//     KV cache, so it is memory-bandwidth bound: time per token = bytes on
//     GPU / GPU bandwidth + bytes in RAM / RAM bandwidth + a fixed launch /
//     sync overhead. MoE models read only the routed experts in use.
//   - Prompt processing is compute bound: 2 FLOPs per active parameter per
//     token. Weights left in RAM are copied to the GPU for every ubatch
//     (llama.cpp does this for large batches), limited by PCIe.

// Machine is a reference machine for the speed ladder.
type Machine struct {
	Tier      string  `json:"tier"`
	Name      string  `json:"name"`
	PerGPU    float64 `json:"vram_per_gpu_gib,omitempty"` // 0 = no GPU
	MaxGPUs   int     `json:"max_gpus,omitempty"`         // >1: as many as needed to fit, up to this
	GPUBW     float64 `json:"gpu_bandwidth_gbs,omitempty"`
	GPUTFLOPS float64 `json:"gpu_tflops,omitempty"` // dense fp16 TFLOPS llama.cpp can use (calibrated, below datacenter peaks)
	RAMBW     float64 `json:"ram_bandwidth_gbs"`
	CPUTFLOPS float64 `json:"cpu_tflops"`
	Unified   bool    `json:"unified_memory,omitempty"`
}

// Ladder are the reference machines from slowest to very fast.
var Ladder = []Machine{
	{Tier: "slowest", Name: "Desktop CPU only, 2-ch DDR4-3200", RAMBW: 51.2, CPUTFLOPS: 1},
	{Tier: "slow", Name: "RTX 3060 12 GB + 2-ch DDR5-5600", PerGPU: 12, MaxGPUs: 1, GPUBW: 360, GPUTFLOPS: 25, RAMBW: 89.6, CPUTFLOPS: 1.5},
	{Tier: "normal", Name: "RTX 4090 24 GB + 2-ch DDR5-5600", PerGPU: 24, MaxGPUs: 1, GPUBW: 1008, GPUTFLOPS: 165, RAMBW: 89.6, CPUTFLOPS: 2},
	{Tier: "fast", Name: "RTX PRO 6000 96 GB + 8-ch DDR5-4800", PerGPU: 96, MaxGPUs: 1, GPUBW: 1792, GPUTFLOPS: 250, RAMBW: 307, CPUTFLOPS: 4},
	{Tier: "very fast", Name: "H100 80 GB SXM", PerGPU: 80, MaxGPUs: 8, GPUBW: 3350, GPUTFLOPS: 400, RAMBW: 460, CPUTFLOPS: 6},
}

// Efficiency factors: the share of peak that llama.cpp reaches.
const (
	effGPUBW     = 0.75
	effRAMBW     = 0.6 // CPU matmuls rarely saturate RAM
	effUnifiedBW = 0.7
	effGPUFlops  = 0.8 // of the dense fp16 figure (int8 MMQ kernels beat it)
	effCPUFlops  = 0.5
	pcieGBs      = 25.0 // PCIe 4.0 x16, effective
)

// SpeedRow is the estimate for one machine.
type SpeedRow struct {
	Tier      string  `json:"tier"`
	Machine   string  `json:"machine"`
	Placement string  `json:"placement"`
	GenEmpty  float64 `json:"gen_tps_empty_ctx"` // tokens/s at the start of a conversation
	GenFull   float64 `json:"gen_tps_full_ctx"`  // tokens/s with the context full
	Prompt    float64 `json:"prompt_tps"`        // prompt processing tokens/s
	Fits      bool    `json:"fits"`
	Assumed   string  `json:"assumed,omitempty"` // bandwidth assumptions for "yours"
}

// speedInputs are the context-dependent pieces shared by every machine.
type speedInputs struct {
	in      Input
	s       Settings
	w       *model.Weights
	kvFull  estimate.KV
	kvEmpty estimate.KV
	compute int64
	frac    float64 // share of routed experts active per token
}

func newSpeedInputs(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64) speedInputs {
	si := speedInputs{in: in, s: s, w: w, kvFull: kv, compute: compute, frac: 1}
	e := s
	e.Context = 1
	si.kvEmpty = estimate.EstimateKV(in.Arch, e.opts())
	if a := in.Arch; a != nil && a.Experts > 0 && a.ExpertsUsed > 0 {
		si.frac = float64(a.ExpertsUsed) / float64(a.Experts)
	}
	return si
}

// SpeedLadder estimates tokens/s on the reference machines and on h.
func speedLadder(si speedInputs, yours planner.Plan, h hw.Hardware) []SpeedRow {
	var rows []SpeedRow
	for _, mc := range Ladder {
		rows = append(rows, si.onMachine(mc))
	}
	rows = append(rows, si.onYours(yours, h))
	return rows
}

func (si speedInputs) onMachine(mc Machine) SpeedRow {
	row := SpeedRow{Tier: mc.Tier, Machine: mc.Name, Fits: true}
	if mc.PerGPU == 0 {
		p := si.plan(hw.Hardware{})
		si.fill(&row, p, mc, 1)
		return row
	}
	var p planner.Plan
	n := 1
	for ; n <= max(mc.MaxGPUs, 1); n++ {
		p = si.plan(hw.Hardware{VRAM: int64(float64(n) * mc.PerGPU * hw.GB), GPUs: n})
		if p.Verdict == planner.FitsGPU {
			break
		}
	}
	n = min(n, max(mc.MaxGPUs, 1))
	if n > 1 {
		row.Machine = fmt.Sprintf("%d× %s", n, mc.Name)
	}
	si.fill(&row, p, mc, n)
	return row
}

func (si speedInputs) plan(h hw.Hardware) planner.Plan {
	s := si.s
	s.HW = h // RAM 0: assume enough RAM for whatever stays CPU-side
	return place(si.in, s, si.w, si.kvFull, si.compute)
}

// onYours uses the actual placement on the configured hardware.
func (si speedInputs) onYours(p planner.Plan, h hw.Hardware) SpeedRow {
	mc, assumed := YourMachine(h, si.s.GPUBW, si.s.RAMBW)
	row := SpeedRow{Tier: "yours", Machine: mc.Name, Assumed: assumed, Fits: p.Verdict != planner.DoesNotFit}
	if !row.Fits {
		row.Placement = "does not fit"
		return row
	}
	si.fill(&row, p, mc, max(h.GPUs, 1))
	return row
}

// fill computes the speeds for plan p on machine mc with n GPUs.
func (si speedInputs) fill(row *SpeedRow, p planner.Plan, mc Machine, n int) {
	w := si.w
	g := w.Groups
	L := len(w.Layers)
	hasGPU := (mc.PerGPU > 0 || mc.Unified) && p.VRAMCap > 0
	gpuFrom, cpuExperts := L, L // layers >= gpuFrom on GPU; experts of layers < cpuExperts in RAM
	if hasGPU {
		gpuFrom = L - min(p.NGL, L)
		cpuExperts = p.NCPUMoE
	}
	allOnGPU := hasGPU && p.NGL >= p.Layers

	var sumD, sumE int64
	for _, l := range w.Layers {
		sumD += l.Dense.Bytes
		sumE += l.Experts.Bytes
	}
	output := g[model.GroupOutput].Bytes
	if output == 0 {
		output = g[model.GroupEmbed].Bytes // tied embeddings double as the output head
	}
	nonLayer := float64(g[model.GroupDense].Bytes-sumD) + float64(output) + float64(g[model.GroupExperts].Bytes-sumE)*si.frac
	extras := float64(si.in.extraBytes(si.s.Draft)) // a draft model runs every token too (roughly)

	par := float64(max(si.s.Parallel, 1))
	kvAt := func(kv estimate.KV, i int) float64 {
		if i < len(kv.PerLayer) {
			return float64(kv.PerLayer[i]) / par
		}
		return 0
	}
	// Bytes read per token, split by where they live. Empty and full context.
	var gpuE, cpuE, gpuF, cpuF float64
	var cpuResident float64 // weights in RAM copied over PCIe per ubatch
	for i, l := range w.Layers {
		dense, exp := float64(l.Dense.Bytes), float64(l.Experts.Bytes)
		onGPU := i >= gpuFrom
		expOnGPU := onGPU && i >= cpuExperts
		ke, kf := kvAt(si.kvEmpty, i), kvAt(si.kvFull, i)
		if onGPU {
			gpuE += dense + ke
			gpuF += dense + kf
		} else {
			cpuE += dense + ke
			cpuF += dense + kf
			cpuResident += dense
		}
		if expOnGPU {
			gpuE += exp * si.frac
			gpuF += exp * si.frac
		} else {
			cpuE += exp * si.frac
			cpuF += exp * si.frac
			cpuResident += exp
		}
	}
	if L == 0 { // no per-layer info: everything follows the verdict
		kvE, kvF := float64(si.kvEmpty.TotalBytes)/par, float64(si.kvFull.TotalBytes)/par
		all := float64(w.Total().Bytes - g[model.GroupEmbed].Bytes - g[model.GroupLookup].Bytes)
		if allOnGPU {
			gpuE, gpuF = all+kvE, all+kvF
		} else {
			cpuE, cpuF, cpuResident = all+kvE, all+kvF, all
		}
		nonLayer = 0
	}
	if allOnGPU {
		gpuE, gpuF = gpuE+nonLayer+extras, gpuF+nonLayer+extras
	} else {
		cpuE, cpuF = cpuE+nonLayer+extras, cpuF+nonLayer+extras
	}

	gpuBW, ramBW := mc.GPUBW*effGPUBW, mc.RAMBW*effRAMBW
	if mc.Unified {
		gpuBW = mc.RAMBW * effUnifiedBW
	}
	// Fixed cost per token: graph setup plus kernel launches per layer
	// (dominant for small models on fast GPUs), multi-GPU hops, and the
	// GPU <-> CPU sync when part of the model runs on the CPU.
	layers := float64(max(L, 1))
	overhead := 0.0005 + 0.00002*layers
	if hasGPU {
		perLayer := 0.00004
		if mc.Unified {
			perLayer = 0.00006 // Metal dispatch is slower than CUDA graphs
		}
		overhead = 0.0005 + perLayer*layers + 0.0003*float64(n-1)
		if cpuE > 0 {
			overhead += 0.001
		}
	}
	tps := func(gpuB, cpuB float64) float64 {
		t := overhead + cpuB/(ramBW*1e9)
		if gpuB > 0 {
			t += gpuB / (gpuBW * 1e9)
		}
		return 1 / t
	}
	row.GenEmpty, row.GenFull = tps(gpuE, cpuE), tps(gpuF, cpuF)

	// Prompt processing.
	active := float64(g[model.GroupDense].Params+g[model.GroupOutput].Params+g[model.GroupVision].Params) +
		float64(g[model.GroupExperts].Params)*si.frac
	if g[model.GroupOutput].Params == 0 {
		active += float64(g[model.GroupEmbed].Params)
	}
	flops := 2 * active
	if flops <= 0 {
		flops = 2 * float64(w.Total().Params)
	}
	switch {
	case !hasGPU:
		row.Prompt = mc.CPUTFLOPS * effCPUFlops * 1e12 / flops
	default:
		tf := mc.GPUTFLOPS * effGPUFlops * float64(n) * 1e12
		ub := float64(max(si.s.UBatch, 1))
		if si.s.UBatch <= 0 {
			ub = 512
		}
		t := ub * flops / tf
		if !mc.Unified { // weights in RAM cross PCIe for every ubatch
			t += cpuResident / (pcieGBs * 1e9)
		}
		row.Prompt = ub / t
	}
	row.Placement = placement(p, hasGPU, n)
}

func placement(p planner.Plan, hasGPU bool, n int) string {
	gpus := ""
	if n > 1 {
		gpus = fmt.Sprintf(" (%d GPUs)", n)
	}
	switch {
	case !hasGPU:
		return "CPU only"
	case p.Verdict == planner.FitsGPU:
		return "all on GPU" + gpus
	case p.NCPUMoE > 0:
		return fmt.Sprintf("experts of %d/%d layers in RAM%s", p.NCPUMoE, p.Layers, gpus)
	case p.NGL == 0:
		return "runs from RAM (GPU for prompts)"
	}
	return fmt.Sprintf("%d/%d layers on GPU%s", p.NGL, p.Layers, gpus)
}

// chip is a known GPU / SoC: memory bandwidth and dense fp16 TFLOPS.
type chip struct {
	match  string
	bw, tf float64
}

// Longest names first so "4060 Ti" wins over "4060".
var nvidiaChips = []chip{
	{"RTX PRO 6000", 1792, 250}, {"RTX 6000 Ada", 960, 364}, {"RTX A6000", 768, 155}, {"A6000", 768, 155},
	{"H100 PCIe", 2000, 300}, {"H100", 3350, 400}, {"H200", 4800, 400}, {"GH200", 4000, 400},
	{"B200", 8000, 900}, {"B300", 8000, 900}, {"A100-SXM4-80GB", 2039, 200}, {"A100 80GB", 1935, 200}, {"A100", 1555, 200},
	{"L40S", 864, 200}, {"L40", 864, 150}, {"L4", 300, 60}, {"A10G", 600, 70}, {"A10", 600, 70}, {"T4", 320, 30}, {"V100", 900, 60},
	{"5090", 1792, 210}, {"5080", 960, 113}, {"5070 Ti", 896, 88}, {"5070", 672, 62}, {"5060 Ti", 448, 47}, {"5060", 448, 38},
	{"4090", 1008, 165}, {"4080 SUPER", 736, 104}, {"4080", 717, 97}, {"4070 Ti SUPER", 672, 88}, {"4070 Ti", 504, 80},
	{"4070 SUPER", 504, 71}, {"4070", 504, 58}, {"4060 Ti", 288, 44}, {"4060", 272, 30},
	{"3090 Ti", 1008, 80}, {"3090", 936, 71}, {"3080 Ti", 912, 68}, {"3080", 760, 59}, {"3070 Ti", 608, 43}, {"3070", 448, 40},
	{"3060 Ti", 448, 32}, {"3060", 360, 25}, {"2080 Ti", 616, 54}, {"2080", 448, 40}, {"2070", 448, 30}, {"2060", 336, 26},
}

var appleChips = []chip{
	{"M1 Ultra", 800, 21}, {"M1 Max", 400, 10.4}, {"M1 Pro", 200, 5.2}, {"M1", 68, 2.6},
	{"M2 Ultra", 800, 27}, {"M2 Max", 400, 13.6}, {"M2 Pro", 200, 6.8}, {"M2", 100, 3.6},
	{"M3 Ultra", 819, 28}, {"M3 Max", 400, 16.4}, {"M3 Pro", 150, 7.4}, {"M3", 100, 4.1},
	{"M4 Max", 546, 18.4}, {"M4 Pro", 273, 9.2}, {"M4", 120, 4.6},
	{"M5 Max", 614, 24}, {"M5 Pro", 307, 12}, {"M5", 153, 5.7},
}

func findChip(name string, chips []chip) (chip, bool) {
	best, ok := chip{}, false
	for _, c := range chips {
		if strings.Contains(name, c.match) && len(c.match) > len(best.match) {
			best, ok = c, true
		}
	}
	return best, ok
}

// YourMachine describes h for the speed model. gpuBW / ramBW (GB/s)
// override the lookup; the second result lists what had to be assumed.
func YourMachine(h hw.Hardware, gpuBW, ramBW float64) (Machine, string) {
	mc := Machine{Tier: "yours", Name: "your hardware", CPUTFLOPS: 2}
	var assumed []string
	switch {
	case h.Unified:
		mc.Unified = true
		mc.PerGPU = float64(h.VRAM) / hw.GB
		mc.Name = strings.TrimSpace(strings.TrimPrefix(h.GPUName, "Apple "))
		if c, ok := findChip(h.GPUName, appleChips); ok {
			mc.RAMBW, mc.GPUTFLOPS = c.bw, c.tf
			// The binned Max chips (36 GB configs) have less bandwidth.
			if h.RAM <= 36*hw.GB {
				switch c.match {
				case "M3 Max":
					mc.RAMBW, mc.GPUTFLOPS = 300, 12.3
				case "M4 Max":
					mc.RAMBW, mc.GPUTFLOPS = 410, 14.7
				}
			}
		} else {
			mc.RAMBW, mc.GPUTFLOPS = 200, 7
			assumed = append(assumed, "200 GB/s unified memory")
		}
		if mc.Name == "" {
			mc.Name = "Apple Silicon"
		}
		mc.Name += fmt.Sprintf(" · %.0f GB", float64(h.RAM)/hw.GB)
	case h.VRAM > 0:
		mc.PerGPU = float64(h.VRAM) / hw.GB / float64(max(h.GPUs, 1))
		mc.Name = h.GPUName
		if c, ok := findChip(h.GPUName, nvidiaChips); ok {
			mc.GPUBW, mc.GPUTFLOPS = c.bw, c.tf
		} else {
			mc.GPUBW, mc.GPUTFLOPS = 500, 60
			assumed = append(assumed, "500 GB/s GPU")
		}
		if mc.Name == "" {
			mc.Name = fmt.Sprintf("%.0f GiB GPU", float64(h.VRAM)/hw.GB)
		}
		mc.RAMBW = 89.6
		assumed = append(assumed, "2-ch DDR5 RAM (90 GB/s)")
	default:
		mc.Name = "CPU only"
		mc.RAMBW = 89.6
		assumed = append(assumed, "2-ch DDR5 RAM (90 GB/s)")
	}
	if gpuBW > 0 {
		if mc.Unified {
			mc.RAMBW = gpuBW
		} else {
			mc.GPUBW = gpuBW
		}
		assumed = dropPrefix(assumed, "500 GB/s", "200 GB/s")
	}
	if ramBW > 0 && !mc.Unified {
		mc.RAMBW = ramBW
		assumed = dropPrefix(assumed, "2-ch DDR5")
	}
	return mc, strings.Join(assumed, ", ")
}

func dropPrefix(list []string, prefixes ...string) []string {
	var out []string
	for _, s := range list {
		keep := true
		for _, p := range prefixes {
			keep = keep && !strings.HasPrefix(s, p)
		}
		if keep {
			out = append(out, s)
		}
	}
	return out
}

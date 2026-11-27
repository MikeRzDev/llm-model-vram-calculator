package calc

import (
	"fmt"
	"math"
	"regexp"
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
//     GPU / GPU bandwidth + bytes in RAM / RAM bandwidth + a fixed cost per
//     layer. MoE models read only the routed experts in use. A byte of KV
//     costs about 2.5 times a byte of weights (attention does more work on
//     it), which is what makes a full context slower.
//   - Prompt processing is compute bound: 2 FLOPs per active parameter per
//     token, plus a fixed cost per batch. The output head runs only for the
//     last token and is not counted. Weights left in RAM are copied to the
//     GPU for every ubatch (llama.cpp does this for large batches), limited
//     by PCIe.
//
// The constants are fitted to llama-bench runs: the llama.cpp scoreboards
// for NVIDIA and Apple GPUs (github.com/ggml-org/llama.cpp discussions
// 15013, 4167, 15396) and runs of build b12803 on an RTX 3090, an M3 Max
// and an i9-13900K.

// Machine is a reference machine for the speed ladder.
type Machine struct {
	Tier      string  `json:"tier"`
	Name      string  `json:"name"`
	PerGPU    float64 `json:"vram_per_gpu_gib,omitempty"` // 0 = no GPU
	MaxGPUs   int     `json:"max_gpus,omitempty"`         // >1: as many as needed to fit, up to this
	GPUBW     float64 `json:"gpu_bandwidth_gbs,omitempty"`
	GPUTFLOPS float64 `json:"gpu_tflops,omitempty"` // prompt-processing rate llama.cpp reaches, as TFLOPS (fitted to pp512, not a datasheet figure)
	RAMBW     float64 `json:"ram_bandwidth_gbs"`
	CPUTFLOPS float64 `json:"cpu_tflops"`
	Unified   bool    `json:"unified_memory,omitempty"`
}

// Ladder are the reference machines from slowest to very fast.
var Ladder = []Machine{
	{Tier: "slowest", Name: "Desktop CPU only, 2-ch DDR4-3200", RAMBW: 51.2, CPUTFLOPS: 1},
	{Tier: "slow", Name: "RTX 3060 12 GB + 2-ch DDR5-5600", PerGPU: 12, MaxGPUs: 1, GPUBW: 360, GPUTFLOPS: 40, RAMBW: 89.6, CPUTFLOPS: 1.5},
	{Tier: "normal", Name: "RTX 4090 24 GB + 2-ch DDR5-5600", PerGPU: 24, MaxGPUs: 1, GPUBW: 1008, GPUTFLOPS: 244, RAMBW: 89.6, CPUTFLOPS: 2},
	{Tier: "fast", Name: "RTX PRO 6000 96 GB + 8-ch DDR5-4800", PerGPU: 96, MaxGPUs: 1, GPUBW: 1792, GPUTFLOPS: 275, RAMBW: 307, CPUTFLOPS: 4},
	{Tier: "very fast", Name: "H100 80 GB SXM + 12-ch DDR5-4800", PerGPU: 80, MaxGPUs: 8, GPUBW: 2300, GPUTFLOPS: 186, RAMBW: 460, CPUTFLOPS: 6},
}

// Efficiency factors: the share of the nominal figure that llama.cpp reaches.
const (
	effGPUBW     = 0.90
	effRAMBW     = 0.70 // CPU matmuls rarely saturate RAM
	effUnifiedBW = 0.95
	effGPUFlops  = 0.8
	effCPUFlops  = 0.5
	pcieGBs      = 12.0 // PCIe 4.0 x16 as llama.cpp uses it (about 40% of the link)

	kvByteCost   = 2.5 // a byte of KV read costs this many bytes of weights
	moePromptGPU = 3.2 // routed experts run this much below dense speed in batches on a discrete GPU
)

// SpeedRow is the estimate for one machine. With several parallel users
// every figure is what EACH user gets while all of them are active at once,
// each with its own full context: the level the machine can promise to all
// of them together. The machine's total is Users times that.
type SpeedRow struct {
	Tier      string  `json:"tier"`
	Machine   string  `json:"machine"`
	Placement string  `json:"placement"`
	Users     int     `json:"users"`             // parallel users the figures are for
	GenEmpty  float64 `json:"gen_tps_empty_ctx"` // tokens/s per user at the start of a conversation
	GenFull   float64 `json:"gen_tps_full_ctx"`  // tokens/s per user with every context full
	Prompt    float64 `json:"prompt_tps"`        // prompt processing tokens/s per user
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
	// fracLoad is the share of routed experts read in one decoding step when
	// every parallel user generates a token: each token routes to its own
	// experts, and an expert picked by several is read once.
	fracLoad float64
}

func newSpeedInputs(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64) speedInputs {
	// kvEmpty stays zero: at the start of a conversation there is no cache
	// to read (sizing one token would count a whole padded block of cells).
	si := speedInputs{in: in, s: s, w: w, kvFull: kv, compute: compute, frac: 1, fracLoad: 1}
	if a := in.Arch; a != nil && a.Experts > 0 && a.ExpertsUsed > 0 {
		si.frac = float64(a.ExpertsUsed) / float64(a.Experts)
		si.fracLoad = 1 - math.Pow(1-min(si.frac, 1), float64(max(s.Parallel, 1)))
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
	n := max(h.GPUs, 1)
	if h.Unified {
		n = 1 // unified memory is one GPU, whatever the GPU count says
	}
	si.fill(&row, p, mc, n)
	return row
}

// fill computes the speeds for plan p on machine mc with n GPUs.
func (si speedInputs) fill(row *SpeedRow, p planner.Plan, mc Machine, n int) {
	w := si.w
	g := w.Groups
	L := len(w.Layers)
	hasGPU := (mc.PerGPU > 0 || mc.Unified) && p.VRAMCap > 0 && p.Verdict != planner.FitsCPU
	gpuFrom, cpuExperts := L, L // layers >= gpuFrom on GPU; experts of layers < cpuExperts in RAM
	if hasGPU {
		gpuFrom = L - min(p.NGL, L)
		cpuExperts = p.NCPUMoE
	}
	outOnGPU := hasGPU && p.OutputOnGPU // the output head runs on the GPU

	var sumD, sumE int64
	for _, l := range w.Layers {
		sumD += l.Dense.Bytes
		sumE += l.Experts.Bytes
	}
	output := g[model.GroupOutput].Bytes
	if output == 0 {
		output = g[model.GroupEmbed].Bytes // tied embeddings double as the output head
	}
	// One decoding step produces a token for every parallel user. It reads
	// the dense weights once (the batch shares them), the experts any of the
	// tokens routes to, and the cache of every user: kv covers all of them.
	// So the figures below are per user with all users active, which for one
	// user is the plain single-sequence speed.
	par := float64(max(si.s.Parallel, 1))
	row.Users = int(par)
	nonLayer := float64(g[model.GroupDense].Bytes-sumD) + float64(output) + float64(g[model.GroupExperts].Bytes-sumE)*si.fracLoad
	extras := float64(si.in.extraBytes(si.s.Draft)) // a draft model runs every token too (roughly)

	kvAt := func(kv estimate.KV, i int) float64 {
		if i < len(kv.PerLayer) {
			return kvByteCost * float64(kv.PerLayer[i])
		}
		return 0
	}
	// Bytes read per step, split by where they live. Empty and full context.
	var gpuE, cpuE, gpuF, cpuF float64
	var cpuResident float64 // weights in RAM copied over PCIe per ubatch
	var moeGPU, moeCPU int  // layers whose routed experts run on the GPU / on the CPU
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
		switch {
		case exp == 0:
		case expOnGPU:
			gpuE += exp * si.fracLoad
			gpuF += exp * si.fracLoad
			moeGPU++
		default:
			cpuE += exp * si.fracLoad
			cpuF += exp * si.fracLoad
			cpuResident += exp
			moeCPU++
		}
	}
	if L == 0 {
		// No per-layer sizes (e.g. .bin checkpoints): share everything out by
		// the planner's layer count, or by its verdict when it has none.
		share := 0.0
		switch {
		case !hasGPU:
		case p.Layers > 0:
			share = float64(min(p.NGL, p.Layers)) / float64(p.Layers)
		case p.Verdict == planner.FitsGPU:
			share = 1
		}
		kvE := kvByteCost * float64(si.kvEmpty.TotalBytes)
		kvF := kvByteCost * float64(si.kvFull.TotalBytes)
		body := float64(g[model.GroupDense].Bytes) + float64(g[model.GroupExperts].Bytes)*si.fracLoad
		gpuE, gpuF = share*(body+kvE), share*(body+kvF)
		cpuE, cpuF = (1-share)*(body+kvE), (1-share)*(body+kvF)
		cpuResident = (1 - share) * float64(g[model.GroupDense].Bytes+g[model.GroupExperts].Bytes)
		nonLayer = float64(output)
	}
	if outOnGPU {
		gpuE, gpuF = gpuE+nonLayer, gpuF+nonLayer
	} else {
		cpuE, cpuF = cpuE+nonLayer, cpuF+nonLayer
	}
	if hasGPU { // the planner always puts a draft model on the GPU
		gpuE, gpuF = gpuE+extras, gpuF+extras
	} else {
		cpuE, cpuF = cpuE+extras, cpuF+extras
	}

	gpuBW, ramBW := mc.GPUBW*effGPUBW, mc.RAMBW*effRAMBW
	if mc.Unified {
		gpuBW = mc.RAMBW * effUnifiedBW
	}
	// Fixed cost per token: graph setup plus kernel launches per layer
	// (dominant for small models on fast GPUs), more for layers that route
	// experts, multi-GPU hops, and the GPU <-> CPU hand-over when part of
	// the model runs on the CPU.
	layers := float64(max(L, p.Layers, 1))
	overhead := 0.0005 + 0.00002*layers
	if hasGPU {
		perLayer, perMoE := 0.00004, 0.00006
		if mc.Unified {
			perLayer, perMoE = 0.00006, 0.00018 // Metal dispatch is slower than CUDA graphs
		}
		overhead = 0.0005 + perLayer*layers + perMoE*float64(moeGPU) + 0.0003*float64(n-1)
		switch {
		case moeCPU > 0 && gpuFrom < L:
			overhead += 0.0005 * float64(moeCPU) // each such layer crosses to the CPU and back
		case cpuE > 0:
			overhead += 0.001
		}
	}
	// Prompt processing: FLOPs through the blocks. The output head runs only
	// for the last token; layers that reuse earlier KV (Gemma 3n / 4) are
	// skipped for all but that token; a vision tower runs once per image.
	dense := float64(g[model.GroupDense].Params)
	if a := si.in.Arch; a != nil && a.SharedKVLayers > 0 && a.SharedKVLayers < L {
		for _, l := range w.Layers[L-a.SharedKVLayers:] {
			dense -= float64(l.Dense.Params)
		}
	}
	experts := float64(g[model.GroupExperts].Params) * si.frac
	if dense+experts <= 0 {
		// no parameter counts (header-less checkpoint): assume 16-bit weights
		dense = float64(g[model.GroupDense].Bytes+g[model.GroupExperts].Bytes) / 2
	}
	// The arithmetic for every user's token beyond the first: reading the
	// weights is shared by the batch, multiplying by them is not. (One
	// user's own share is already in the fitted constants.)
	flops := mc.CPUTFLOPS * effCPUFlops * 1e12
	if hasGPU {
		flops = mc.GPUTFLOPS * effGPUFlops * 1e12
	}
	others := 0.0
	if flops > 0 {
		others = (par - 1) * 2 * (dense + experts) / flops
	}
	tps := func(gpuB, cpuB float64) float64 {
		t := overhead + others
		if cpuB > 0 && ramBW > 0 {
			t += cpuB / (ramBW * 1e9)
		}
		if gpuB > 0 && gpuBW > 0 {
			t += gpuB / (gpuBW * 1e9)
		}
		return finite(1 / t)
	}
	row.GenEmpty, row.GenFull = tps(gpuE, cpuE), tps(gpuF, cpuF)

	ub := float64(si.s.UBatch)
	if ub <= 0 {
		ub = 512
	}
	switch {
	case dense+experts <= 0:
		row.Prompt = 0
	case !hasGPU:
		row.Prompt = finite(mc.CPUTFLOPS * effCPUFlops * 1e12 / (2 * (dense + experts)))
	default:
		if !mc.Unified {
			experts *= moePromptGPU
		}
		// One GPU's rate: several cards run the layers one after another.
		tf := mc.GPUTFLOPS * effGPUFlops * 1e12
		t := ub*2*(dense+experts)/tf + 0.002 + 0.00012*layers // plus a fixed cost per batch
		if !mc.Unified {                                      // weights in RAM cross PCIe for every ubatch
			t += cpuResident / (pcieGBs * 1e9)
		}
		row.Prompt = finite(ub / t)
	}
	row.Prompt /= par // a batch is shared by the users whose prompts are being read
	row.Placement = placement(p, hasGPU, n)
}

// finite turns a non-finite or negative rate into 0 ("unknown").
func finite(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return 0
	}
	return v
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
	case p.NCPUMoE > 0 && p.NGL >= p.Layers:
		return fmt.Sprintf("experts of %d/%d layers in RAM%s", p.NCPUMoE, p.Layers, gpus)
	case p.NGL == 0:
		return "runs from RAM (GPU for prompts)"
	case p.NCPUMoE > 0:
		return fmt.Sprintf("attention of %d/%d layers on GPU, experts in RAM%s", p.NGL, p.Layers, gpus)
	}
	return fmt.Sprintf("%d/%d layers on GPU%s", p.NGL, p.Layers, gpus)
}

// chip is a known GPU / SoC: memory bandwidth (GB/s) and the prompt-
// processing rate llama.cpp reaches on it, as TFLOPS (pp512 of a 7B model
// x 0.0165; cards without a measurement are scaled from a sibling).
type chip struct {
	match  string
	bw, tf float64
}

// NVIDIA cards. GDDR cards carry their nominal bandwidth. HBM cards (A100,
// H100, H200, B200, V100) and the T4 reach about half of theirs in llama.cpp,
// so they carry the measured value instead.
var nvidiaChips = []chip{
	{"RTX PRO 6000", 1792, 275}, {"RTX 6000 Ada", 960, 175}, {"RTX A6000", 768, 94}, {"A6000", 768, 94},
	{"H100 PCIe", 1300, 140}, {"H100", 2300, 186}, {"H200", 3300, 186}, {"GH200", 2750, 186},
	{"B200", 5500, 420}, {"B300", 5500, 420},
	{"A100-SXM4-80GB", 1050, 87}, {"A100-PCIE-80GB", 1050, 87}, {"A100 80GB", 1050, 87}, {"A100", 1050, 87},
	{"L40S", 864, 175}, {"L40", 864, 167}, {"L4", 300, 45}, {"A10G", 600, 55}, {"A10", 600, 55}, {"T4", 200, 22}, {"V100", 600, 49},
	{"RTX 5090", 1792, 247}, {"RTX 5080", 960, 157}, {"RTX 5070 Ti", 896, 139}, {"RTX 5070", 672, 96}, {"RTX 5060 Ti", 448, 69}, {"RTX 5060", 448, 56},
	{"RTX 4090", 1008, 244}, {"RTX 4080 SUPER", 736, 156}, {"RTX 4080", 717, 152}, {"RTX 4070 Ti SUPER", 672, 126}, {"RTX 4070 Ti", 504, 112},
	{"RTX 4070 SUPER", 504, 99}, {"RTX 4070", 504, 81}, {"RTX 4060 Ti", 288, 63}, {"RTX 4060", 272, 42},
	{"RTX 3090 Ti", 1008, 114}, {"RTX 3090", 936, 92}, {"RTX 3080 Ti", 912, 95}, {"RTX 3080", 760, 92}, {"RTX 3070 Ti", 608, 60}, {"RTX 3070", 448, 56},
	{"RTX 3060 Ti", 448, 45}, {"RTX 3060", 360, 40},
	{"RTX 2080 Ti", 616, 51}, {"RTX 2080 SUPER", 496, 44}, {"RTX 2080", 448, 40}, {"RTX 2070 SUPER", 448, 40}, {"RTX 2070", 448, 38},
	{"RTX 2060 SUPER", 448, 30}, {"RTX 2060", 336, 26},
}

// Apple chips, for the largest GPU option of each. The Max chips with fewer
// GPU cores have less bandwidth too: see appleBinned.
var appleChips = []chip{
	{"M1 Ultra", 800, 16}, {"M1 Max", 400, 8}, {"M1 Pro", 200, 4}, {"M1", 68, 2},
	{"M2 Ultra", 800, 21}, {"M2 Max", 400, 10.4}, {"M2 Pro", 200, 5.2}, {"M2", 100, 2.8},
	{"M3 Ultra", 819, 25.8}, {"M3 Max", 400, 12.9}, {"M3 Pro", 150, 5.8}, {"M3", 100, 3.2},
	{"M4 Max", 546, 14.9}, {"M4 Pro", 273, 7.4}, {"M4", 120, 3.7},
	{"M5 Ultra", 1228, 82}, {"M5 Max", 614, 53}, {"M5 Pro", 307, 24}, {"M5", 153, 12},
	{"M6", 170, 16},
}

// appleBinned are the Max chips with the smaller GPU, identified by the
// memory sizes they are sold with.
var appleBinned = map[string]struct {
	ramGB  []int
	bw, tf float64
}{
	"M3 Max": {[]int{36, 96}, 300, 9.7}, // 14-core CPU, 30-core GPU
	"M4 Max": {[]int{36}, 410, 11.9},    // 14-core CPU, 32-core GPU
	"M5 Max": {[]int{36}, 460, 42},      // 32-core GPU
}

var (
	laptopRe = regexp.MustCompile(`(?i)\b(laptop|mobile|max-q|notebook)\b`)
	appleRe  = regexp.MustCompile(`\bM\d+( Pro| Max| Ultra)?\b`)
)

// findChip looks name up in chips. A match has to stand alone ("A100" does
// not match "RTX A1000", "T4" not "T400"), the longest one wins, and laptop
// variants, which share a name with a faster desktop card, match nothing.
func findChip(name string, chips []chip) (chip, bool) {
	if laptopRe.MatchString(name) {
		return chip{}, false
	}
	alnum := func(b byte) bool { return b >= '0' && b <= '9' || b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' }
	best, ok := chip{}, false
	for _, c := range chips {
		i := strings.Index(name, c.match)
		if i < 0 || len(c.match) <= len(best.match) {
			continue
		}
		if end := i + len(c.match); (i > 0 && alnum(name[i-1])) || (end < len(name) && alnum(name[end])) {
			continue
		}
		best, ok = c, true
	}
	return best, ok
}

// findAppleChip matches the exact chip name ("M5 Ultra" is not an "M5").
func findAppleChip(name string) (chip, bool) {
	key := appleRe.FindString(name)
	for _, c := range appleChips {
		if c.match == key {
			return c, true
		}
	}
	return chip{}, false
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
		if c, ok := findAppleChip(h.GPUName); ok {
			mc.RAMBW, mc.GPUTFLOPS = c.bw, c.tf
			if bin, ok := appleBinned[c.match]; ok {
				for _, gb := range bin.ramGB {
					if h.RAM == int64(gb)*hw.GB {
						mc.RAMBW, mc.GPUTFLOPS = bin.bw, bin.tf
					}
				}
			}
		} else {
			mc.RAMBW, mc.GPUTFLOPS = 200, 6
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
			mc.GPUBW, mc.GPUTFLOPS = 500, 70
			assumed = append(assumed, "500 GB/s GPU")
		}
		if mc.Name == "" {
			mc.Name = fmt.Sprintf("%.0f GiB GPU", mc.PerGPU)
			if h.GPUs > 1 {
				mc.Name = fmt.Sprintf("%d× %s", h.GPUs, mc.Name)
			}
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

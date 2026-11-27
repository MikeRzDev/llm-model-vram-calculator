// Package planner decides where each part of a model lives (GPU VRAM vs
// system RAM), mirroring how llama.cpp offloads, and produces a verdict.
package planner

import (
	"fmt"
	"math"
	"strings"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
)

// Verdict summarizes whether the model fits.
type Verdict int

const (
	FitsGPU     Verdict = iota // everything on the GPU
	FitsOffload                // runs with part of the model in system RAM
	FitsCPU                    // no GPU: runs from system RAM
	DoesNotFit
)

func (v Verdict) String() string {
	return [...]string{"fits-gpu", "fits-offload", "fits-cpu", "does-not-fit"}[v]
}

// Item is one placed component.
type Item struct {
	Name string `json:"name"`
	GPU  int64  `json:"gpu_bytes"`
	CPU  int64  `json:"cpu_bytes"`
}

// Plan is the placement result.
type Plan struct {
	Items    []Item  `json:"items"`
	VRAMUsed int64   `json:"vram_used"`
	VRAMCap  int64   `json:"vram_capacity"`
	RAMUsed  int64   `json:"ram_used"`
	RAMCap   int64   `json:"ram_capacity"`
	Unified  bool    `json:"unified_memory"`
	Verdict  Verdict `json:"-"`
	VerdictS string  `json:"verdict"`
	Summary  string  `json:"summary"`
	Layers   int     `json:"layers"`
	NGL      int     `json:"n_gpu_layers"` // transformer blocks on GPU
	// OutputOnGPU: the output head is on the GPU. llama.cpp's -ngl counts it
	// as a layer and offloads it first, so the flag value is NGL + 1.
	OutputOnGPU bool     `json:"output_on_gpu"`
	NCPUMoE     int      `json:"n_cpu_moe"` // layers whose experts stay in RAM
	ShortBy     int64    `json:"short_by,omitempty"`
	Hints       []string `json:"hints,omitempty"`
	// Moved to VRAM because RAM cannot hold them (llama.cpp -ot ...=CUDA0).
	LookupOnGPU bool `json:"lookup_on_gpu,omitempty"`
	EmbedOnGPU  bool `json:"embeddings_on_gpu,omitempty"`

	// tiedGPU is the size of the GPU-side copy of tied token embeddings
	// (used as the output matrix), when it was placed.
	tiedGPU int64
}

// NGLFlag is the value for llama.cpp's -ngl that gives this placement: the
// output head counts as one layer, ahead of the blocks.
func (p Plan) NGLFlag() int {
	if !p.OutputOnGPU {
		return 0
	}
	return p.NGL + 1
}

// Request is the input to Place.
type Request struct {
	W           *model.Weights
	KV          estimate.KV
	Compute     int64
	MMProj      int64
	Draft       int64
	HW          hw.Hardware
	GPUOverhead int64 // runtime/context overhead per GPU (CUDA context etc.); 0 = the default, negative = none
	// AllOnGPU: the engine keeps every tensor on the GPU (vLLM, PyTorch).
	// Embeddings and lookup tables are not left in RAM, and tied
	// embeddings are one tensor, not two.
	AllOnGPU bool
	// NoOutputHead: the model has no output matrix (encoders), so tied
	// embeddings are not duplicated onto the GPU.
	NoOutputHead bool
}

// DefaultGPUOverhead is reserved per discrete GPU for the runtime context.
// llama.cpp b12803 on two RTX 3090s (Linux, CUDA 12.8) used 0.30 to 0.34 GiB
// beyond its own buffers; desktops with a compositor on the card use more.
const DefaultGPUOverhead = 512 << 20

// OSReserve is the share of RAM left to the OS and other apps, and
// MinOSReserve its floor (llama.cpp's own margin against free memory).
const (
	OSReserve    = 0.08
	MinOSReserve = 1 << 30
)

// Overhead resolves a GPUOverhead setting: 0 is the default, a negative
// value means none.
func Overhead(v int64) int64 {
	switch {
	case v == 0:
		return DefaultGPUOverhead
	case v < 0:
		return 0
	}
	return v
}

// RAMBudget is the RAM a model can use on a machine with ram bytes.
func RAMBudget(ram int64) int64 {
	if ram <= 0 {
		return 0
	}
	return max(ram-max(int64(float64(ram)*OSReserve), MinOSReserve), 0)
}

// RAMFor is the smallest machine RAM whose budget holds used bytes.
func RAMFor(used int64) int64 {
	if used <= 0 {
		return 0
	}
	return max(int64(float64(used)/(1-OSReserve)), used+MinOSReserve)
}

type parts struct {
	embed, lookup, output, tiedOutput, denseNonLayer, expertsNonLayer int64
	layerDense, layerExperts, layerKV                                 []int64
	kvNonLayer                                                        int64
	// extras go with the GPU whenever there is one: a vision tower or MTP
	// head stored in the checkpoint, the projector and the draft model.
	extras int64
}

// inFileExtras is the vision tower and the loaded part of the MTP / draft
// layers stored in the model file itself.
func inFileExtras(w *model.Weights) int64 {
	return w.Groups[model.GroupVision].Bytes + w.Groups[model.GroupDraft].Bytes - w.Unloaded
}

func split(r Request) parts {
	w := r.W
	p := parts{
		embed:  w.Groups[model.GroupEmbed].Bytes,
		lookup: w.Groups[model.GroupLookup].Bytes - w.LazyBytes, // the part held in RAM
		output: w.Groups[model.GroupOutput].Bytes,
		extras: inFileExtras(w) + r.MMProj + r.Draft,
	}
	if p.output == 0 && p.embed > 0 && !r.NoOutputHead && !r.AllOnGPU {
		// tied embeddings: llama.cpp duplicates token_embd as the output
		// matrix on the GPU.
		p.tiedOutput = p.embed
	}
	n := len(w.Layers)
	if n == 0 && len(r.KV.PerLayer) > 0 {
		n = len(r.KV.PerLayer)
	}
	p.layerDense = make([]int64, n)
	p.layerExperts = make([]int64, n)
	p.layerKV = make([]int64, n)
	var sumD, sumE int64
	for i := 0; i < n && i < len(w.Layers); i++ {
		p.layerDense[i] = w.Layers[i].Dense.Bytes
		p.layerExperts[i] = w.Layers[i].Experts.Bytes
		sumD += p.layerDense[i]
		sumE += p.layerExperts[i]
	}
	p.denseNonLayer = w.Groups[model.GroupDense].Bytes - sumD
	p.expertsNonLayer = w.Groups[model.GroupExperts].Bytes - sumE
	if len(w.Layers) == 0 && n > 0 {
		// No per-layer info (e.g. .bin checkpoints): spread evenly.
		for i := range p.layerDense {
			p.layerDense[i] = p.denseNonLayer / int64(n)
			p.layerExperts[i] = p.expertsNonLayer / int64(n)
		}
		p.denseNonLayer -= p.denseNonLayer / int64(n) * int64(n)
		p.expertsNonLayer -= p.expertsNonLayer / int64(n) * int64(n)
	}
	var sumKV int64
	for i := 0; i < n && i < len(r.KV.PerLayer); i++ {
		p.layerKV[i] = r.KV.PerLayer[i]
		sumKV += p.layerKV[i]
	}
	p.kvNonLayer = r.KV.TotalBytes - sumKV
	if r.AllOnGPU {
		p.denseNonLayer += p.embed + p.lookup
		p.embed, p.lookup = 0, 0
	}
	return p
}

func sum(v []int64) int64 {
	var s int64
	for _, x := range v {
		s += x
	}
	return s
}

// resident is every weight byte that is held in memory.
func resident(r Request) int64 { return r.W.Resident() + r.MMProj + r.Draft }

// Place computes the placement.
func Place(r Request) Plan {
	p := split(r)
	h := r.HW
	pl := Plan{VRAMCap: h.VRAM, RAMCap: h.RAM, Unified: h.Unified, Layers: len(p.layerDense)}

	switch {
	case h.Unified:
		placeUnified(&pl, r, p)
	case h.VRAM <= 0:
		placeCPU(&pl, r, "no GPU configured")
	default:
		placeDiscrete(&pl, r, p, Overhead(r.GPUOverhead))
	}
	if onDemand := r.W.LazyCapable - r.W.LazyBytes; pl.Verdict == DoesNotFit && onDemand > 0 && pl.ShortBy <= onDemand {
		pl.Hints = append([]string{fmt.Sprintf(
			"fits with llama.cpp's -lzm on: it then reads the %s of lookup tables from disk on demand (a few rows per token) instead of holding them in RAM",
			hum(onDemand))}, pl.Hints...)
	} else if pl.Verdict == DoesNotFit && p.lookup > 0 && pl.ShortBy <= p.lookup {
		pl.Hints = append([]string{fmt.Sprintf(
			"fits if the %s of lookup tables stay on SSD via mmap: they are read sparsely (a few rows per token), unlike dense weights",
			hum(p.lookup))}, pl.Hints...)
	}
	if r.W.LazyBytes > 0 {
		pl.Hints = append(pl.Hints, fmt.Sprintf(
			"%s of lookup tables are read from disk on demand (llama.cpp's default for tables over 4 GiB) and take no RAM; keep the model on an SSD",
			hum(r.W.LazyBytes)))
	}
	pl.VerdictS = pl.Verdict.String()
	return pl
}

// weightItems breaks all weights into display groups, placed on one side.
func weightItems(r Request, onGPU bool) []Item {
	g := r.W.Groups
	groups := []struct {
		name  string
		bytes int64
	}{
		{"Attention & dense weights", g[model.GroupDense].Bytes + g[model.GroupOutput].Bytes},
		{"Routed experts", g[model.GroupExperts].Bytes},
		{"Token embeddings", g[model.GroupEmbed].Bytes},
		{"Lookup tables (engram/PLE)", g[model.GroupLookup].Bytes - r.W.LazyBytes},
		{"Vision / draft extras", inFileExtras(r.W) + r.MMProj + r.Draft},
	}
	var out []Item
	for _, x := range groups {
		if x.bytes == 0 {
			continue
		}
		if onGPU {
			out = append(out, Item{x.name, x.bytes, 0})
		} else {
			out = append(out, Item{x.name, 0, x.bytes})
		}
	}
	return out
}

// placeCPU puts everything in system RAM; why says what rules the GPU out.
func placeCPU(pl *Plan, r Request, why string) {
	pl.Items = append(weightItems(r, false),
		Item{"KV cache / state", 0, r.KV.TotalBytes},
		Item{"Compute buffer", 0, r.Compute},
	)
	pl.VRAMUsed = 0
	pl.RAMUsed = resident(r) + r.KV.TotalBytes + r.Compute
	pl.NGL, pl.NCPUMoE, pl.OutputOnGPU, pl.tiedGPU = 0, 0, false, 0
	budget := RAMBudget(pl.RAMCap)
	if pl.RAMCap > 0 && pl.RAMUsed > budget {
		pl.Verdict = DoesNotFit
		pl.ShortBy = pl.RAMUsed - budget
		pl.Summary = fmt.Sprintf("Does not fit: needs %s more RAM (%s).", short(pl.ShortBy), why)
		pl.Hints = append(pl.Hints, "llama.cpp can still mmap weights from disk, but expect very slow generation")
		return
	}
	pl.Verdict = FitsCPU
	pl.Summary = fmt.Sprintf("Runs on CPU from system RAM (%s).", why)
}

// placeUnified handles Apple Silicon: one memory pool, with a GPU
// working-set limit (Metal) inside it. Placement inside the pool follows the
// same rules as a discrete GPU (embeddings / lookup tables stay CPU-side,
// then experts or layers are offloaded once the working-set limit is hit);
// every byte, GPU or CPU side, comes out of the same RAM.
func placeUnified(pl *Plan, r Request, p parts) {
	total := resident(r) + r.KV.TotalBytes + r.Compute
	pool := RAMBudget(pl.RAMCap)
	placeDiscrete(pl, r, p, 0)
	gpuAll := total - p.embed - p.lookup + p.tiedOutput // working set if everything else ran on the GPU
	// Metal wraps the mmapped file, so tied embeddings used as the output
	// matrix are the same pages as the CPU-side token embeddings: they count
	// towards the GPU working set but only once towards RAM.
	pl.RAMUsed = pl.VRAMUsed + pl.RAMUsed - pl.tiedGPU
	if pl.tiedGPU > 0 {
		for i := range pl.Items {
			if pl.Items[i].Name == "Token embeddings" {
				pl.Items[i].Name = "Token embeddings (shared with the output head)"
				pl.Items[i].CPU = 0
			}
		}
	}
	pl.Hints = nil
	if pl.RAMUsed > pool {
		pl.Verdict = DoesNotFit
		pl.ShortBy = pl.RAMUsed - pool
		pl.Summary = fmt.Sprintf("Does not fit: needs %s more unified memory.", short(pl.ShortBy))
		pl.Hints = append(pl.Hints, "llama.cpp can mmap weights from SSD beyond RAM, but generation will be extremely slow")
		return
	}
	if pl.Verdict == FitsGPU {
		pl.Summary = "Fits in unified memory, fully GPU-accelerated."
		if p.embed+p.lookup > 0 {
			pl.Summary = "Fits in unified memory, fully GPU-accelerated (embeddings / lookup tables CPU-side)."
		}
		return
	}
	pl.Verdict = FitsOffload
	needMB := (gpuAll + (2 << 30)) >> 20
	pl.Summary = fmt.Sprintf("Fits in RAM, but exceeds the GPU working-set limit (%s); %s",
		hum(pl.VRAMCap), strings.TrimSuffix(strings.ToLower(pl.Summary[:1])+pl.Summary[1:], "."))
	if needMB<<20 <= pool {
		pl.Hints = append(pl.Hints, fmt.Sprintf("raise the limit to run fully on GPU: sudo sysctl iogpu.wired_limit_mb=%d", needMB))
	}
}

// layersFromEnd returns how many trailing layers fit in budget.
func layersFromEnd(dense, experts, kv []int64, budget int64) int {
	n := 0
	used := int64(0)
	for i := len(dense) - 1; i >= 0; i-- {
		c := dense[i] + experts[i] + kv[i]
		if used+c > budget {
			break
		}
		used += c
		n++
	}
	return n
}

func placeDiscrete(pl *Plan, r Request, p parts, overhead int64) {
	gpus := int64(max(r.HW.GPUs, 1))
	budget := pl.VRAMCap - overhead*gpus
	compute := r.Compute // already sized for the number of GPUs (estimate.Compute)
	hasMoE := r.W.HasExperts()
	n := len(p.layerDense)
	if gpus > 1 && n > 0 {
		// A layer cannot straddle cards, so some VRAM at the end of each is
		// lost. llama.cpp's own allowance when it fits a model on nd devices
		// is (nd + 1) x one layer / 2, or / 6 for MoE models, whose expert
		// tensors it can place one by one (common/fit.cpp).
		div := int64(2)
		if hasMoE {
			div = 6
		}
		budget -= (gpus + 1) * ((sum(p.layerDense) + sum(p.layerExperts)) / int64(n)) / div
	}
	ramBudget := RAMBudget(pl.RAMCap)

	// Always CPU: input embeddings and big lookup tables (engram, PLE).
	cpuItems := []Item{}
	if p.embed > 0 {
		cpuItems = append(cpuItems, Item{"Token embeddings", 0, p.embed})
	}
	if p.lookup > 0 {
		cpuItems = append(cpuItems, Item{"Lookup tables (engram/PLE)", 0, p.lookup})
	}
	cpuFixed := p.embed + p.lookup
	inRAM := ""
	if cpuFixed > 0 {
		inRAM = " (embeddings / lookup tables stay in RAM)"
	}

	kvTotal := r.KV.TotalBytes
	layerD := sum(p.layerDense)
	outputGPU := p.output + p.tiedOutput
	mustGPU := compute + outputGPU + p.denseNonLayer + p.extras + kvTotal
	overheadItem := Item{"GPU runtime overhead", overhead * gpus, 0}
	extrasItem := func(items []Item) []Item {
		if p.extras > 0 {
			items = append(items, Item{"Vision / draft extras", p.extras, 0})
		}
		return items
	}

	if hasMoE && mustGPU+layerD <= budget {
		// Experts offload (llama.cpp --n-cpu-moe N: experts of the first N
		// layers stay in RAM).
		free := budget - mustGPU - layerD
		var expGPU int64
		if p.expertsNonLayer > 0 && p.expertsNonLayer <= free {
			free -= p.expertsNonLayer
			expGPU += p.expertsNonLayer
		}
		onGPU := 0
		for i := len(p.layerExperts) - 1; i >= 0; i-- {
			if p.layerExperts[i] > free {
				break
			}
			free -= p.layerExperts[i]
			expGPU += p.layerExperts[i]
			onGPU++
		}
		expTotal := r.W.Groups[model.GroupExperts].Bytes
		expCPU := expTotal - expGPU
		pl.NGL = pl.Layers
		pl.OutputOnGPU = true
		pl.tiedGPU = p.tiedOutput
		pl.NCPUMoE = len(p.layerExperts) - onGPU
		pl.Items = extrasItem([]Item{
			{"Attention & dense weights", layerD + p.denseNonLayer, 0},
			{"Output head", outputGPU, 0},
			{"KV cache / state", kvTotal, 0},
			{"Compute buffer", compute, when(expCPU > 0, r.Compute)}, // the CPU runs the experts left in RAM
		})
		pl.Items = append(pl.Items, Item{"Routed experts", expGPU, expCPU}, overheadItem)
		pl.Items = append(pl.Items, cpuItems...)
		pl.VRAMUsed = mustGPU + layerD + expGPU + overhead*gpus
		pl.RAMUsed = cpuFixed + expCPU + when(expCPU > 0, r.Compute)
		if expCPU == 0 {
			pl.Verdict = FitsGPU
			pl.Summary = "All layers fit on the GPU" + inRAM + "."
		} else {
			pl.Verdict = FitsOffload
			pl.Summary = fmt.Sprintf("Attention + %d/%d expert layers on GPU; experts of %d layers in RAM.", onGPU, len(p.layerExperts), pl.NCPUMoE)
		}
		spillToGPU(pl, p, budget, overhead*gpus, ramBudget)
		finishRAM(pl, ramBudget)
		return
	}

	// Layer offload. llama.cpp's -ngl N puts the output layer and then the
	// last N-1 blocks on the GPU (i_gpu_start = n_layer + 1 - n_gpu_layers).
	// A MoE model lands here when its attention and KV alone exceed VRAM:
	// every expert then stays in RAM (--n-cpu-moe) and whole layers of the
	// rest are offloaded.
	gpuExperts, expertsOther := p.layerExperts, p.expertsNonLayer
	if hasMoE {
		gpuExperts, expertsOther = make([]int64, n), 0
	}
	base := compute + p.extras
	if base > budget {
		placeCPU(pl, r, "the GPU cannot hold even the compute buffer")
		return
	}
	outGPU := outputGPU + p.denseNonLayer + expertsOther + p.kvNonLayer
	outputOnGPU := base+outGPU <= budget
	ngl := 0
	if outputOnGPU {
		ngl = layersFromEnd(p.layerDense, gpuExperts, p.layerKV, budget-base-outGPU)
	}
	gpuLayers := int64(0)
	gpuKV := int64(0)
	for i := n - ngl; i < n; i++ {
		gpuLayers += p.layerDense[i] + gpuExperts[i]
		gpuKV += p.layerKV[i]
	}
	allOnGPU := outputOnGPU && ngl == n && !hasMoE
	gpuUsed := base + gpuLayers + gpuKV + overhead*gpus
	cpuLayers := sum(p.layerDense) + sum(p.layerExperts) - gpuLayers
	cpuKV := kvTotal - gpuKV
	cpuOther := p.denseNonLayer + p.expertsNonLayer
	if outputOnGPU {
		gpuUsed += outGPU
		cpuKV -= p.kvNonLayer
		cpuOther = p.expertsNonLayer - expertsOther
		pl.tiedGPU = p.tiedOutput
	} else {
		cpuOther += p.output // output head stays on CPU (no tied duplicate needed)
	}
	pl.NGL = ngl
	pl.OutputOnGPU = outputOnGPU
	if hasMoE {
		pl.NCPUMoE = n
	}
	pl.VRAMUsed = gpuUsed
	pl.RAMUsed = cpuFixed + cpuLayers + cpuKV + cpuOther
	if !allOnGPU {
		pl.RAMUsed += r.Compute // CPU backend needs its own compute buffer
	}
	pl.Items = extrasItem([]Item{
		{"Layer weights", gpuLayers, cpuLayers},
		{"Output head & other", when(outputOnGPU, outGPU-p.kvNonLayer), cpuOther},
		{"KV cache / state", gpuKV + when(outputOnGPU, p.kvNonLayer), cpuKV},
		{"Compute buffer", compute, when(!allOnGPU, r.Compute)},
	})
	pl.Items = append(pl.Items, overheadItem)
	pl.Items = append(pl.Items, cpuItems...)
	switch {
	case allOnGPU:
		pl.Verdict = FitsGPU
		pl.Summary = "All layers fit on the GPU" + inRAM + "."
	case !outputOnGPU:
		pl.Verdict = FitsOffload
		pl.Summary = "Not even one layer fits in VRAM; the model runs from RAM (GPU only speeds up prompt processing)."
	case hasMoE:
		pl.Verdict = FitsOffload
		pl.Summary = fmt.Sprintf("Attention of %d/%d layers on GPU; all experts and the other layers in RAM.", ngl, n)
	case ngl == 0:
		pl.Verdict = FitsOffload
		pl.Summary = fmt.Sprintf("Only the output head fits in VRAM; all %d layers run from RAM.", n)
	default:
		pl.Verdict = FitsOffload
		pl.Summary = fmt.Sprintf("%d/%d layers on GPU, the rest in RAM.", ngl, n)
	}
	if hasMoE && budget > 0 && pl.Verdict == FitsOffload {
		pl.Hints = append(pl.Hints, "attention/dense weights + KV alone exceed VRAM; reduce context or use a smaller quant")
	}
	spillToGPU(pl, p, budget, overhead*gpus, ramBudget)
	finishRAM(pl, ramBudget)
}

// spillToGPU moves the RAM-side lookup tables, then the token embeddings,
// into free VRAM when system RAM cannot hold them. By default they stay in
// RAM (llama.cpp keeps them on the CPU: they are read a few rows per token,
// and VRAM is better spent on layers and context), but a GPU with room
// beats a model that does not fit.
func spillToGPU(pl *Plan, p parts, budget, overheadAll, ramBudget int64) {
	if pl.Unified || pl.RAMCap <= 0 || pl.RAMUsed <= ramBudget {
		return
	}
	free := budget - (pl.VRAMUsed - overheadAll)
	// cost is the VRAM the move takes, b the RAM it frees.
	move := func(name string, b, cost int64, flag *bool) {
		if b == 0 || pl.RAMUsed <= ramBudget || cost > free {
			return
		}
		for i := range pl.Items {
			if pl.Items[i].Name == name {
				pl.Items[i].GPU, pl.Items[i].CPU = pl.Items[i].GPU+cost, pl.Items[i].CPU-b
			}
		}
		pl.VRAMUsed += cost
		pl.RAMUsed -= b
		free -= cost
		*flag = true
	}
	move("Lookup tables (engram/PLE)", p.lookup, p.lookup, &pl.LookupOnGPU)
	embedCost := p.embed
	if pl.tiedGPU > 0 {
		embedCost = 0 // the output matrix already on the GPU is that tensor
	}
	move("Token embeddings", p.embed, embedCost, &pl.EmbedOnGPU)
	if pl.LookupOnGPU || pl.EmbedOnGPU {
		what := "lookup tables"
		switch {
		case pl.LookupOnGPU && pl.EmbedOnGPU:
			what = "lookup tables and token embeddings"
		case pl.EmbedOnGPU:
			what = "token embeddings"
		}
		pl.Summary = strings.TrimSuffix(pl.Summary, ".") + "; " + what + " moved to VRAM because RAM is too small for them."
		pl.Summary = strings.Replace(pl.Summary, " (embeddings / lookup tables stay in RAM)", "", 1)
	}
}

// when returns v if cond holds, else 0.
func when(cond bool, v int64) int64 {
	if cond {
		return v
	}
	return 0
}

func finishRAM(pl *Plan, ramBudget int64) {
	if pl.RAMCap > 0 && pl.RAMUsed > ramBudget {
		pl.Verdict = DoesNotFit
		pl.ShortBy = pl.RAMUsed - ramBudget
		pl.Summary = fmt.Sprintf("Does not fit: GPU full and RAM short by %s.", short(pl.ShortBy))
		pl.Hints = append(pl.Hints, "llama.cpp can mmap weights from disk beyond RAM, but generation will be extremely slow")
	}
}

func hum(b int64) string {
	return fmt.Sprintf("%.1f GiB", float64(b)/float64(hw.GB))
}

// short formats a shortfall, rounded up so that a small one never reads as
// "0.0 GiB" (or as MiB below 0.1 GiB).
func short(b int64) string {
	if b < hw.GB/10 {
		return fmt.Sprintf("%d MiB", (b+(1<<20)-1)>>20)
	}
	return fmt.Sprintf("%.1f GiB", math.Ceil(float64(b)/float64(hw.GB)*10)/10)
}

// Package planner decides where each part of a model lives (GPU VRAM vs
// system RAM), mirroring how llama.cpp offloads, and produces a verdict.
package planner

import (
	"fmt"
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
	Items    []Item   `json:"items"`
	VRAMUsed int64    `json:"vram_used"`
	VRAMCap  int64    `json:"vram_capacity"`
	RAMUsed  int64    `json:"ram_used"`
	RAMCap   int64    `json:"ram_capacity"`
	Unified  bool     `json:"unified_memory"`
	Verdict  Verdict  `json:"-"`
	VerdictS string   `json:"verdict"`
	Summary  string   `json:"summary"`
	Layers   int      `json:"layers"`
	NGL      int      `json:"n_gpu_layers"` // layers on GPU (== Layers means all, incl. output)
	NCPUMoE  int      `json:"n_cpu_moe"`    // layers whose experts stay in RAM
	ShortBy  int64    `json:"short_by,omitempty"`
	Hints    []string `json:"hints,omitempty"`
	// Moved to VRAM because RAM cannot hold them (llama.cpp -ot ...=CUDA0).
	LookupOnGPU bool `json:"lookup_on_gpu,omitempty"`
	EmbedOnGPU  bool `json:"embeddings_on_gpu,omitempty"`
}

// Request is the input to Place.
type Request struct {
	W           *model.Weights
	KV          estimate.KV
	Compute     int64
	MMProj      int64
	Draft       int64
	HW          hw.Hardware
	GPUOverhead int64 // runtime/context overhead per GPU (CUDA context etc.)
}

// DefaultGPUOverhead is reserved per discrete GPU for the runtime context.
const DefaultGPUOverhead = 512 << 20

// OSReserve is the share of RAM left to the OS and other apps.
const OSReserve = 0.08

type parts struct {
	embed, lookup, output, tiedOutput, denseNonLayer, expertsNonLayer int64
	layerDense, layerExperts, layerKV                                 []int64
	kvNonLayer                                                        int64
}

func split(r Request) parts {
	w := r.W
	p := parts{
		embed:  w.Groups[model.GroupEmbed].Bytes,
		lookup: w.Groups[model.GroupLookup].Bytes,
		output: w.Groups[model.GroupOutput].Bytes,
	}
	if p.output == 0 && p.embed > 0 {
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
	return p
}

func sum(v []int64) int64 {
	var s int64
	for _, x := range v {
		s += x
	}
	return s
}

// Place computes the placement.
func Place(r Request) Plan {
	p := split(r)
	h := r.HW
	pl := Plan{VRAMCap: h.VRAM, RAMCap: h.RAM, Unified: h.Unified, Layers: len(p.layerDense)}
	weights := r.W.Total().Bytes + r.MMProj + r.Draft
	draftVision := r.Draft + r.MMProj

	switch {
	case h.Unified:
		placeUnified(&pl, r, p, weights)
	case h.VRAM <= 0:
		placeCPU(&pl, r, p, weights)
	default:
		overhead := r.GPUOverhead
		if overhead == 0 {
			overhead = DefaultGPUOverhead
		}
		placeDiscrete(&pl, r, p, draftVision, overhead)
	}
	if pl.Verdict == DoesNotFit && p.lookup > 0 && pl.ShortBy <= p.lookup {
		pl.Hints = append([]string{fmt.Sprintf(
			"fits if the %s of lookup tables stay on SSD via mmap: they are read sparsely (a few rows per token), unlike dense weights",
			hum(p.lookup))}, pl.Hints...)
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
		{"Lookup tables (engram/PLE)", g[model.GroupLookup].Bytes},
		{"Vision / draft extras", g[model.GroupVision].Bytes + g[model.GroupDraft].Bytes + r.MMProj + r.Draft},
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

func placeCPU(pl *Plan, r Request, p parts, weights int64) {
	pl.Items = append(weightItems(r, false),
		Item{"KV cache / state", 0, r.KV.TotalBytes},
		Item{"Compute buffer", 0, r.Compute},
	)
	pl.RAMUsed = weights + r.KV.TotalBytes + r.Compute
	pl.NGL = 0
	pl.NCPUMoE = 0
	budget := int64(float64(pl.RAMCap) * (1 - OSReserve))
	if pl.RAMCap > 0 && pl.RAMUsed > budget {
		pl.Verdict = DoesNotFit
		pl.ShortBy = pl.RAMUsed - budget
		pl.Summary = fmt.Sprintf("Does not fit: needs %s more RAM (no GPU configured).", hum(pl.ShortBy))
		pl.Hints = append(pl.Hints, "llama.cpp can still mmap weights from disk, but expect very slow generation")
		return
	}
	pl.Verdict = FitsCPU
	pl.Summary = "Runs on CPU from system RAM (no GPU configured)."
}

// placeUnified handles Apple Silicon: one memory pool, with a GPU
// working-set limit (Metal) inside it. Placement inside the pool follows the
// same rules as a discrete GPU (embeddings / lookup tables stay CPU-side,
// then experts or layers are offloaded once the working-set limit is hit);
// every byte, GPU or CPU side, comes out of the same RAM.
func placeUnified(pl *Plan, r Request, p parts, weights int64) {
	total := weights + r.KV.TotalBytes + r.Compute
	pool := int64(float64(pl.RAMCap) * (1 - OSReserve))
	placeDiscrete(pl, r, p, r.Draft+r.MMProj, 0)
	gpuAll := total - p.embed - p.lookup // working set if everything else ran on the GPU
	pl.RAMUsed = pl.VRAMUsed + pl.RAMUsed
	pl.Hints = nil
	if total > pool {
		pl.Verdict = DoesNotFit
		pl.ShortBy = total - pool
		pl.RAMUsed = total
		pl.Summary = fmt.Sprintf("Does not fit: needs %s more unified memory.", hum(pl.ShortBy))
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

func placeDiscrete(pl *Plan, r Request, p parts, draftVision, overhead int64) {
	gpus := int64(max(r.HW.GPUs, 1))
	budget := pl.VRAMCap - overhead*gpus
	ramBudget := int64(float64(pl.RAMCap) * (1 - OSReserve))

	// Always CPU: input embeddings and big lookup tables (engram, PLE).
	cpuItems := []Item{}
	if p.embed > 0 {
		cpuItems = append(cpuItems, Item{"Token embeddings", 0, p.embed})
	}
	if p.lookup > 0 {
		cpuItems = append(cpuItems, Item{"Lookup tables (engram/PLE)", 0, p.lookup})
	}
	cpuFixed := p.embed + p.lookup

	kvTotal := r.KV.TotalBytes
	layerD := sum(p.layerDense)
	outputGPU := p.output + p.tiedOutput
	mustGPU := r.Compute + outputGPU + p.denseNonLayer + draftVision + kvTotal
	hasMoE := r.W.HasExperts()

	gpuItemsBase := []Item{
		{"Attention & dense weights", layerD + p.denseNonLayer, 0},
		{"Output head", outputGPU, 0},
		{"KV cache / state", kvTotal, 0},
		{"Compute buffer", r.Compute, 0},
	}
	if draftVision > 0 {
		gpuItemsBase = append(gpuItemsBase, Item{"Vision / draft extras", draftVision, 0})
	}
	overheadItem := Item{"GPU runtime overhead", overhead * gpus, 0}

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
		pl.NCPUMoE = len(p.layerExperts) - onGPU
		pl.Items = append(gpuItemsBase, Item{"Routed experts", expGPU, expCPU}, overheadItem)
		pl.Items = append(pl.Items, cpuItems...)
		pl.VRAMUsed = mustGPU + layerD + expGPU + overhead*gpus
		pl.RAMUsed = cpuFixed + expCPU
		if expCPU == 0 {
			pl.Verdict = FitsGPU
			pl.Summary = "All layers fit on the GPU."
			if cpuFixed > 0 {
				pl.Summary = "All layers fit on the GPU (embeddings / lookup tables stay in RAM)."
			}
		} else {
			pl.Verdict = FitsOffload
			pl.Summary = fmt.Sprintf("Attention + %d/%d expert layers on GPU; experts of %d layers in RAM.", onGPU, len(p.layerExperts), pl.NCPUMoE)
		}
		spillToGPU(pl, p, budget, overhead*gpus, ramBudget)
		finishRAM(pl, ramBudget)
		return
	}

	// Layer offload (llama.cpp -ngl N: the last N layers go to the GPU).
	base := r.Compute + draftVision
	ngl := layersFromEnd(p.layerDense, p.layerExperts, p.layerKV, budget-base)
	n := len(p.layerDense)
	gpuLayers := int64(0)
	gpuKV := int64(0)
	for i := n - ngl; i < n; i++ {
		gpuLayers += p.layerDense[i] + p.layerExperts[i]
		gpuKV += p.layerKV[i]
	}
	allLayers := ngl == n
	outputOnGPU := allLayers && base+gpuLayers+gpuKV+outputGPU+p.denseNonLayer+p.expertsNonLayer+p.kvNonLayer <= budget
	gpuUsed := base + gpuLayers + gpuKV + overhead*gpus
	cpuLayers := sum(p.layerDense) + sum(p.layerExperts) - gpuLayers
	cpuKV := kvTotal - gpuKV
	cpuOther := p.denseNonLayer + p.expertsNonLayer
	if outputOnGPU {
		gpuUsed += outputGPU + p.denseNonLayer + p.expertsNonLayer + p.kvNonLayer
		cpuKV -= p.kvNonLayer
		cpuOther = 0
	} else {
		cpuOther += p.output // output head stays on CPU (no tied duplicate needed)
	}
	pl.NGL = ngl
	pl.VRAMUsed = gpuUsed
	pl.RAMUsed = cpuFixed + cpuLayers + cpuKV + cpuOther
	if !outputOnGPU {
		pl.RAMUsed += r.Compute // CPU backend needs its own compute buffer
	}
	pl.Items = []Item{
		{"Layer weights", gpuLayers, cpuLayers},
		{"Output head & other", when(outputOnGPU, outputGPU+p.denseNonLayer+p.expertsNonLayer), cpuOther},
		{"KV cache / state", gpuKV + when(outputOnGPU, p.kvNonLayer), cpuKV},
		{"Compute buffer", r.Compute, when(!outputOnGPU, r.Compute)},
	}
	if draftVision > 0 {
		pl.Items = append(pl.Items, Item{"Vision / draft extras", draftVision, 0})
	}
	pl.Items = append(pl.Items, overheadItem)
	pl.Items = append(pl.Items, cpuItems...)
	switch {
	case outputOnGPU:
		pl.Verdict = FitsGPU
		pl.NGL = n
		pl.Summary = "All layers fit on the GPU."
	case ngl == 0:
		pl.Verdict = FitsOffload
		pl.Summary = "Not even one layer fits in VRAM; the model runs from RAM (GPU only speeds up prompt processing)."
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
	move := func(name string, b int64, flag *bool) {
		if b == 0 || pl.RAMUsed <= ramBudget || b > free {
			return
		}
		for i := range pl.Items {
			if pl.Items[i].Name == name {
				pl.Items[i].GPU, pl.Items[i].CPU = pl.Items[i].GPU+b, pl.Items[i].CPU-b
			}
		}
		pl.VRAMUsed += b
		pl.RAMUsed -= b
		free -= b
		*flag = true
	}
	move("Lookup tables (engram/PLE)", p.lookup, &pl.LookupOnGPU)
	move("Token embeddings", p.embed, &pl.EmbedOnGPU)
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
		pl.Summary = fmt.Sprintf("Does not fit: GPU full and RAM short by %s.", hum(pl.ShortBy))
		pl.Hints = append(pl.Hints, "llama.cpp can mmap weights from disk beyond RAM, but generation will be extremely slow")
	}
}

func hum(b int64) string {
	return fmt.Sprintf("%.1f GiB", float64(b)/float64(hw.GB))
}

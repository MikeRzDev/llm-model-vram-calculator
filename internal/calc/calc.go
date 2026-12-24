// Package calc combines a loaded model variant, runtime settings and
// hardware into a full memory estimate and placement plan.
package calc

import (
	"fmt"
	"math"
	"path"
	"regexp"
	"strconv"
	"strings"

	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
	"vramcalc/internal/source"
)

// Settings are the user-tunable knobs.
type Settings struct {
	Context     int
	Parallel    int
	KVType      estimate.KVType
	UBatch      int
	KVOverride  float64               // bytes/token, 0 = computed
	Quant       *estimate.QuantPreset // what-if requantization (safetensors only); nil = as stored
	MMProj      *source.Extra         // include this vision projector
	Draft       *source.Extra         // include this draft model
	LookupAlt   *source.Extra         // replace the variant's lookup tables with this file
	HW          hw.Hardware
	GPUOverhead int64
	GPUBW       float64 // GB/s override for the speed estimate (0 = look up)
	RAMBW       float64 // GB/s override for the speed estimate (0 = look up)
}

// Input is a loaded model variant.
type Input struct {
	Repo    *source.Repo
	Variant *source.Variant
	Arch    *model.Arch
	// Sizes of optional extras, keyed by path (filled by the caller after
	// reading their headers; file size is used otherwise).
	ExtraBytes map[string]int64
}

// Result is the full estimate.
type Result struct {
	Repo        string                `json:"repo"`
	Variant     string                `json:"variant"`
	Format      string                `json:"format"`
	Quant       string                `json:"requantized_to,omitempty"`
	Arch        *model.Arch           `json:"arch"`
	Weights     *model.Weights        `json:"-"`
	Groups      map[string]model.Stat `json:"weights_by_group"`
	WeightBytes int64                 `json:"weights_bytes"`
	// LazyBytes is the part of WeightBytes (lookup tables) that llama.cpp
	// reads from disk on demand and that is therefore not in Total.
	LazyBytes int64 `json:"lazy_lookup_bytes,omitempty"`
	// UnloadedBytes is the part of WeightBytes (MTP layers stored in a GGUF)
	// that llama.cpp does not load by default; not in Total either.
	UnloadedBytes int64 `json:"unloaded_bytes,omitempty"`
	Params        int64 `json:"params"`
	MMProjBytes   int64 `json:"mmproj_bytes,omitempty"`
	DraftBytes    int64 `json:"draft_bytes,omitempty"`
	// DraftContext is the draft model's own KV cache and compute buffer: it
	// keeps as many tokens per sequence as the main model.
	DraftContext int64        `json:"draft_context_bytes,omitempty"`
	KV           estimate.KV  `json:"kv"`
	Compute      int64        `json:"compute_bytes"`
	Total        int64        `json:"total_bytes"`
	Settings     SettingsOut  `json:"settings"`
	Plan         planner.Plan `json:"plan"`
	MaxCtxGPU    int          `json:"max_context_on_gpu"`
	MaxCtxAny    int          `json:"max_context_that_fits"`
	// MaxParGPU and MaxParAny are the most parallel sequences (users), each
	// with the configured context, that fit fully on the GPU / at all.
	MaxParGPU int `json:"max_parallel_on_gpu"`
	MaxParAny int `json:"max_parallel_that_fits"`
	// MaxParGPUTPS and MaxParAnyTPS are the generation tokens/s each of
	// those users gets on this machine when all are active on full contexts.
	MaxParGPUTPS float64    `json:"max_parallel_on_gpu_tps,omitempty"`
	MaxParAnyTPS float64    `json:"max_parallel_that_fits_tps,omitempty"`
	Command      string     `json:"suggested_command"`
	MinSpec      MinSpec    `json:"min_specs"`
	Speed        []SpeedRow `json:"speed_estimate"`
	Notes        []string   `json:"notes,omitempty"`
}

// SettingsOut is the JSON form of Settings.
type SettingsOut struct {
	Context  int         `json:"context"`
	Parallel int         `json:"parallel"`
	KVType   string      `json:"kv_type"`
	UBatch   int         `json:"ubatch"`
	Hardware hw.Hardware `json:"hardware"`
}

func (s Settings) opts() estimate.Options {
	o := estimate.Options{Context: s.Context, Parallel: s.Parallel, KVType: s.KVType, UBatch: s.UBatch, KVBytesPerTokenOverride: s.KVOverride}
	if !s.HW.Unified && s.HW.VRAM > 0 {
		o.GPUs = s.HW.GPUs // layers split over several cards need a compute buffer on each
	}
	return o
}

// oneDeviceCompute is the compute buffer on a single device, whatever
// hardware is configured: what place expects for a machine of one GPU.
func oneDeviceCompute(a *model.Arch, s Settings) int64 {
	s.HW = hw.Hardware{}
	return estimate.Compute(a, s.opts())
}

func (in Input) extraBytes(e *source.Extra) int64 {
	if e == nil {
		return 0
	}
	if b, ok := in.ExtraBytes[e.Path]; ok {
		return b
	}
	return e.Bytes
}

// draftContext sizes the selected draft model's KV cache and compute buffer
// when its header has been read (source.Repo.LoadExtraArch); 0 otherwise.
func (in Input) draftContext(s Settings) int64 {
	if s.Draft == nil {
		return 0
	}
	a := in.Repo.ExtraArch(s.Draft.Path)
	if a == nil || a.Layers == 0 {
		return 0
	}
	return estimate.EstimateKV(a, s.opts()).TotalBytes + estimate.Compute(a, s.opts())
}

// draftBytes is everything a selected draft model adds: file and context.
func (in Input) draftBytes(s Settings) int64 {
	return in.extraBytes(s.Draft) + in.draftContext(s)
}

// Weights returns the effective weights after requantization and lookup
// table replacement.
func (in Input) Weights(s Settings) *model.Weights {
	w := in.Variant.Weights
	if w == nil {
		w = &model.Weights{}
	}
	if s.Quant != nil && in.Variant.Format != source.FormatGGUF {
		w = w.Requantize(s.Quant.BPW, s.Quant.OutputBPW, s.Quant.EmbedBPW)
	}
	if s.LookupAlt != nil && w.Groups[model.GroupLookup].Bytes > 0 {
		w = w.Clone()
		alt := in.extraBytes(s.LookupAlt)
		w.Groups[model.GroupLookup].Bytes = alt
		if w.LazyCapable > 0 { // the replacement table is read the same way
			w.LazyCapable, w.LazyBytes = alt, 0
			if alt > model.LazyThreshold {
				w.LazyBytes = alt
			}
		}
	}
	return w
}

// Run computes the full estimate.
func Run(in Input, s Settings) Result {
	if s.Parallel < 1 {
		s.Parallel = 1
	}
	if s.KVType.Bytes == 0 {
		s.KVType = estimate.KVTypes[0]
	}
	if s.UBatch <= 0 {
		s.UBatch = 512 // llama.cpp's default -ub
	}
	a := in.Arch
	if a == nil {
		a = &model.Arch{}
	}
	w := in.Weights(s)
	res := Result{
		Repo:     in.Repo.Ref.Repo,
		Variant:  in.Variant.Name,
		Format:   string(in.Variant.Format),
		Arch:     a,
		Weights:  w,
		Groups:   map[string]model.Stat{},
		Settings: SettingsOut{Context: s.Context, Parallel: s.Parallel, KVType: s.KVType.Name, UBatch: s.UBatch, Hardware: s.HW},
	}
	if s.Quant != nil && in.Variant.Format != source.FormatGGUF {
		res.Quant = s.Quant.Name
	}
	for g := model.Group(0); g < model.NumGroups; g++ {
		if st := w.Groups[g]; st.Bytes > 0 {
			res.Groups[g.Key()] = st
		}
	}
	tot := w.Total()
	res.WeightBytes, res.Params = tot.Bytes, tot.Params
	res.MMProjBytes = in.extraBytes(s.MMProj)
	res.DraftBytes = in.extraBytes(s.Draft)
	res.DraftContext = in.draftContext(s)
	res.KV = estimate.EstimateKV(a, s.opts())
	res.Compute = estimate.Compute(a, s.opts())
	res.LazyBytes, res.UnloadedBytes = w.LazyBytes, w.Unloaded
	res.Total = w.Resident() + res.MMProjBytes + res.DraftBytes + res.DraftContext + res.KV.TotalBytes + res.Compute
	res.Plan = place(in, s, w, res.KV, res.Compute)
	res.MaxCtxGPU, res.MaxCtxAny = maxContexts(in, s, w)
	res.MaxParGPU, res.MaxParAny = maxParallel(in, s, w)
	res.MaxParGPUTPS, res.MaxParAnyTPS = speedWith(in, s, w, res.MaxParGPU), speedWith(in, s, w, res.MaxParAny)
	res.Command = command(in, s, res)
	one := oneDeviceCompute(a, s)
	res.MinSpec = minSpecs(in, s, w, res.KV, one)
	res.Speed = speedLadder(newSpeedInputs(in, s, w, res.KV, one), res.Plan, s.HW)
	if !w.Exact {
		res.Notes = append(res.Notes, "weights split by group is unknown for this format; all counted as dense")
	}
	if a.Layers == 0 {
		res.Notes = append(res.Notes, "architecture unknown (no config.json / GGUF metadata); KV cache not estimated")
	}
	if s.HW.RAM <= 0 {
		res.Notes = append(res.Notes, "system RAM is unknown and treated as unlimited; set it with --ram (or the RAM row in the TUI)")
	}
	if a.MaxContext > 0 && s.Context > a.MaxContext {
		if y := yarnFor(a, s.Context); y != nil {
			res.Notes = append(res.Notes, fmt.Sprintf("context %d is beyond the %d tokens the model was trained for: it runs with YaRN, RoPE scaled %g× over the native %d, as the model card documents (static YaRN can cost some quality on short texts)",
				s.Context, a.MaxContext, y.Factor, y.OrigContext))
		} else {
			res.Notes = append(res.Notes, fmt.Sprintf("context %d is beyond the %d tokens the model was trained for", s.Context, a.MaxContext))
		}
	}
	if s.Draft != nil && res.DraftContext == 0 {
		res.Notes = append(res.Notes, "the draft model's own KV cache is not included (its header was not read)")
	}
	if s.KVType.Name == "fp8" && in.Variant.Format == source.FormatGGUF && noFP8Cache(a) {
		res.Notes = append(res.Notes, "llama.cpp refuses an FP8 KV cache for this architecture; use q8_0 or f16")
	}
	return res
}

// noFP8Cache reports the architectures whose attention reads the cache
// directly, for which llama.cpp rejects -ctk f8_e4m3 (llama-context.cpp).
func noFP8Cache(a *model.Arch) bool {
	if a.KOnly || len(a.CompressRatios) > 0 || a.IndexHeadDim > 0 {
		return true
	}
	switch a.ModelType {
	case "deepseek32", "deepseek4", "deepseek41", "glm-dsa", "glm5-next", "dots3note", "mistral-large4", "hy_v4", "minimax-m3", "qwen4exp", "dflash":
		return true
	}
	return false
}

// llamaKVType is llama.cpp's name for a cache type (-ctk / -ctv).
func llamaKVType(name string) string {
	if name == "fp8" {
		return "f8_e4m3"
	}
	return name
}

// onVLLM reports whether the estimate is for the checkpoint as stored, run
// by an engine that keeps everything on the GPU (the suggested vllm serve),
// not for a GGUF run by llama.cpp.
func onVLLM(in Input, s Settings) bool {
	return in.Variant.Format != source.FormatGGUF && s.Quant == nil && !s.HW.Unified && s.HW.VRAM > 0
}

func place(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64) planner.Plan {
	if s.HW.GPUs > 1 && in.Arch != nil {
		// compute was sized for one device; callers try other GPU counts
		compute = estimate.Compute(in.Arch, s.opts())
	}
	return planner.Place(planner.Request{
		W: w, KV: kv, Compute: compute,
		MMProj: in.extraBytes(s.MMProj), Draft: in.draftBytes(s),
		HW: s.HW, GPUOverhead: s.GPUOverhead,
		AllOnGPU:     onVLLM(in, s),
		NoOutputHead: in.Arch != nil && in.Arch.NoCache,
	})
}

// MaxContextLimit returns the context ceiling to search/offer.
func MaxContextLimit(a *model.Arch) int {
	if a != nil && a.MaxContext > 0 {
		return a.MaxContext
	}
	return 131072
}

// YaRNContext is the longest context the model card's YaRN recipe
// reaches, when that is beyond the trained length; 0 otherwise.
func YaRNContext(a *model.Arch) int {
	if a == nil || a.YaRN == nil || a.MaxContext <= 0 {
		return 0
	}
	if c := a.YaRN.Context(); c > a.MaxContext {
		return c
	}
	return 0
}

// ContextCeiling is the longest context to offer: the trained length, or
// further when the model card documents a YaRN extension.
func ContextCeiling(a *model.Arch) int {
	if c := YaRNContext(a); c > 0 {
		return c
	}
	return MaxContextLimit(a)
}

// yarnFor is the YaRN setting a context of ctx tokens per sequence runs
// with: nil within the trained length or past what the card documents,
// else the card's recipe with the factor cut to what ctx needs (a smaller
// factor costs less quality on short texts).
func yarnFor(a *model.Arch, ctx int) *model.YaRN {
	if ctx <= a.MaxContext || ctx > YaRNContext(a) {
		return nil
	}
	y := *a.YaRN
	if f := math.Ceil(float64(ctx)/float64(y.OrigContext)*100) / 100; f < y.Factor {
		y.Factor = f
	}
	return &y
}

func maxContexts(in Input, s Settings, w *model.Weights) (gpu, any int) {
	limit := MaxContextLimit(in.Arch)
	verdictAt := func(ctx int) planner.Verdict {
		s2 := s
		s2.Context = ctx
		kv := estimate.EstimateKV(in.Arch, s2.opts())
		return place(in, s2, w, kv, estimate.Compute(in.Arch, s2.opts())).Verdict
	}
	search := func(ok func(planner.Verdict) bool) int {
		lo, hi := 0, limit/256 // in units of 256 tokens
		if !ok(verdictAt(256)) {
			return 0
		}
		for lo < hi {
			mid := (lo + hi + 1) / 2
			if ok(verdictAt(mid * 256)) {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		if lo == limit/256 && ok(verdictAt(limit)) {
			return limit // a limit that is not a multiple of 256
		}
		return lo * 256
	}
	if s.HW.VRAM > 0 {
		gpu = search(func(v planner.Verdict) bool { return v == planner.FitsGPU })
	}
	any = search(func(v planner.Verdict) bool { return v != planner.DoesNotFit })
	return
}

// speedWith is the generation speed each of n parallel users gets on the
// configured machine with every context full (0 for n = 0).
func speedWith(in Input, s Settings, w *model.Weights, n int) float64 {
	if n <= 0 {
		return 0
	}
	s.Parallel = n
	kv := estimate.EstimateKV(in.Arch, s.opts())
	compute := estimate.Compute(in.Arch, s.opts())
	return newSpeedInputs(in, s, w, kv, compute).onYours(place(in, s, w, kv, compute), s.HW).GenFull
}

// MaxParallel is where the search for parallel sequences stops.
const MaxParallel = 4096

// maxParallel finds the most parallel sequences of s.Context tokens each
// that fit fully on the GPU, and that fit at all. Each one adds its own KV
// cache (and logits row); 0 means not known (no architecture).
func maxParallel(in Input, s Settings, w *model.Weights) (gpu, any int) {
	if in.Arch == nil || in.Arch.Layers == 0 {
		return 0, 0
	}
	verdictAt := func(n int) planner.Verdict {
		s2 := s
		s2.Parallel = n
		kv := estimate.EstimateKV(in.Arch, s2.opts())
		return place(in, s2, w, kv, estimate.Compute(in.Arch, s2.opts())).Verdict
	}
	search := func(ok func(planner.Verdict) bool) int {
		lo, hi := 0, MaxParallel
		for lo < hi {
			mid := (lo + hi + 1) / 2
			if ok(verdictAt(mid)) {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		return lo
	}
	if s.HW.VRAM > 0 {
		gpu = search(func(v planner.Verdict) bool { return v == planner.FitsGPU })
	}
	any = search(func(v planner.Verdict) bool { return v != planner.DoesNotFit })
	return
}

var plainArgRe = regexp.MustCompile(`^[\w@%+=:,./-]+$`)

// shellArg quotes s for a POSIX shell when it needs it: file names come from
// the repo, and the command is meant to be pasted.
func shellArg(s string) string {
	if plainArgRe.MatchString(s) {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func command(in Input, s Settings, r Result) string {
	p := r.Plan
	repo := in.Repo.Ref.Repo
	switch in.Variant.Format {
	case source.FormatGGUF:
		var b strings.Builder
		// llama-server's -c is the total context, split evenly over the -np
		// slots. -np is always given: without it the server opens four slots
		// on one shared cache, which enlarges the sliding-window cache and
		// the compute buffer beyond this estimate.
		fmt.Fprintf(&b, "llama-server -hf %s -c %d -np %d", shellArg(repo+":"+in.Variant.Name), s.Context*s.Parallel, s.Parallel)
		if y := yarnFor(in.Arch, s.Context); y != nil {
			fmt.Fprintf(&b, " --rope-scaling yarn --rope-scale %g --yarn-orig-ctx %d", y.Factor, y.OrigContext)
		}
		// -ngl counts the output layer and any NextN / MTP blocks stored
		// after the backbone, so a partial offload has to add them.
		nglFlag := p.NGLFlag()
		if nglFlag > 0 && in.Arch != nil {
			nglFlag += in.Arch.DraftLayers
		}
		switch {
		case p.Verdict == planner.FitsCPU || (s.HW.VRAM == 0 && !s.HW.Unified):
			b.WriteString(" -ngl 0")
		case p.Verdict == planner.DoesNotFit:
			b.WriteString(" -ngl 999") // weights beyond RAM get mmap-streamed from disk
		case p.NGL < p.Layers || !p.OutputOnGPU:
			fmt.Fprintf(&b, " -ngl %d", nglFlag)
		case p.Verdict == planner.FitsGPU && s.HW.GPUs > 1 && !s.HW.Unified && r.Weights.HasExperts():
			// No -ngl for a MoE model on several cards: -ngl 999 splits by
			// layer count alone, which can overfill one card when layers
			// differ in size. Without it llama.cpp's --fit (on by default)
			// gives each card what its free memory holds.
		default:
			b.WriteString(" -ngl 999")
		}
		if p.NCPUMoE > 0 && p.Verdict == planner.FitsOffload {
			fmt.Fprintf(&b, " --n-cpu-moe %d", p.NCPUMoE)
		}
		if s.KVType.Name != "f16" {
			t := llamaKVType(s.KVType.Name)
			fmt.Fprintf(&b, " -fa on -ctk %s -ctv %s", t, t)
		}
		// Tables that llama.cpp keeps on the CPU by default, moved to the GPU.
		var ot []string
		if p.LookupOnGPU {
			ot = append(ot, "engram", "per_layer_token_embd", "ngram_embed", "hash_embed") // same names as model.lookupRe
		}
		if p.EmbedOnGPU {
			ot = append(ot, "token_embd")
		}
		if len(ot) > 0 {
			fmt.Fprintf(&b, ` -ot "%s=CUDA0"`, strings.Join(ot, "|"))
		}
		if s.MMProj == nil && len(in.Repo.ExtrasOf(source.ExtraMMProj)) > 0 {
			b.WriteString(" --no-mmproj")
		}
		if s.LookupAlt != nil {
			fmt.Fprintf(&b, " --ple %s", shellArg(s.LookupAlt.Path))
		}
		if s.Draft != nil {
			fmt.Fprintf(&b, " -md %s", shellArg(path.Base(s.Draft.Path)))
		}
		return b.String()
	default:
		if s.Quant != nil {
			return fmt.Sprintf("# what-if %s: find a GGUF quant of %s on huggingface.co, then: llama-server -hf <gguf-repo>:%s -c %d -np %d",
				s.Quant.Name, repo, strings.Fields(s.Quant.Name)[0], s.Context*s.Parallel, s.Parallel)
		}
		if s.HW.Unified || s.HW.VRAM == 0 {
			return fmt.Sprintf("# no vLLM/CUDA path here: use a GGUF quant of %s with llama.cpp, e.g. llama-server -hf <gguf-repo>:Q4_K_M -c %d -np %d (try --what-if Q4_K_M)",
				repo, s.Context*s.Parallel, s.Parallel)
		}
		var b strings.Builder
		fmt.Fprintf(&b, "vllm serve %s --max-model-len %d", repo, s.Context)
		if y := yarnFor(in.Arch, s.Context); y != nil {
			// vLLM dropped --rope-scaling: the settings go into the config's
			// rope_parameters, which they replace as a whole.
			theta := ""
			if t := in.Arch.RopeTheta; t > 0 {
				theta = `,"rope_theta":` + strconv.FormatFloat(t, 'f', -1, 64)
			}
			fmt.Fprintf(&b, ` --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":%g,"original_max_position_embeddings":%d%s}}'`, y.Factor, y.OrigContext, theta)
		}
		if s.HW.GPUs > 1 {
			fmt.Fprintf(&b, " --tensor-parallel-size %d", s.HW.GPUs)
		}
		if s.Parallel > 1 {
			fmt.Fprintf(&b, " --max-num-seqs %d", s.Parallel)
		}
		if s.KVType.Name == "fp8" || s.KVType.Name == "q8_0" {
			b.WriteString(" --kv-cache-dtype fp8")
		}
		if p.Verdict == planner.FitsOffload && p.VRAMCap > 0 {
			gpus := int64(max(s.HW.GPUs, 1))
			// what is missing, in whole GiB; the flag is per GPU
			if off := (r.Total - p.VRAMCap + gpus<<30 - 1) / (gpus << 30); r.Total > p.VRAMCap {
				fmt.Fprintf(&b, " --cpu-offload-gb %d", off)
			}
		}
		return b.String()
	}
}

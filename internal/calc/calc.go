// Package calc combines a loaded model variant, runtime settings and
// hardware into a full memory estimate and placement plan.
package calc

import (
	"fmt"
	"path"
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
	Params      int64                 `json:"params"`
	MMProjBytes int64                 `json:"mmproj_bytes,omitempty"`
	DraftBytes  int64                 `json:"draft_bytes,omitempty"`
	KV          estimate.KV           `json:"kv"`
	Compute     int64                 `json:"compute_bytes"`
	Total       int64                 `json:"total_bytes"`
	Settings    SettingsOut           `json:"settings"`
	Plan        planner.Plan          `json:"plan"`
	MaxCtxGPU   int                   `json:"max_context_on_gpu"`
	MaxCtxAny   int                   `json:"max_context_that_fits"`
	Command     string                `json:"suggested_command"`
	MinSpec     MinSpec               `json:"min_specs"`
	Speed       []SpeedRow            `json:"speed_estimate"`
	Notes       []string              `json:"notes,omitempty"`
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
	return estimate.Options{Context: s.Context, Parallel: s.Parallel, KVType: s.KVType, UBatch: s.UBatch, KVBytesPerTokenOverride: s.KVOverride}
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

// Weights returns the effective weights after requantization and lookup
// table replacement.
func (in Input) Weights(s Settings) *model.Weights {
	w := in.Variant.Weights
	if w == nil {
		w = &model.Weights{}
	}
	if s.Quant != nil && in.Variant.Format != source.FormatGGUF {
		w = w.Requantize(s.Quant.BPW)
	}
	if s.LookupAlt != nil && w.Groups[model.GroupLookup].Bytes > 0 {
		w = w.Clone()
		w.Groups[model.GroupLookup].Bytes = in.extraBytes(s.LookupAlt)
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
		Settings: SettingsOut{Context: s.Context, Parallel: s.Parallel, KVType: s.KVType.Name, UBatch: s.opts().UBatch, Hardware: s.HW},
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
	res.KV = estimate.EstimateKV(a, s.opts())
	res.Compute = estimate.Compute(a, s.opts())
	res.Total = res.WeightBytes + res.MMProjBytes + res.DraftBytes + res.KV.TotalBytes + res.Compute
	res.Plan = place(in, s, w, res.KV, res.Compute)
	res.MaxCtxGPU, res.MaxCtxAny = maxContexts(in, s, w)
	res.Command = command(in, s, res)
	res.MinSpec = minSpecs(in, s, w, res.KV, res.Compute)
	res.Speed = speedLadder(newSpeedInputs(in, s, w, res.KV, res.Compute), res.Plan, s.HW)
	if !w.Exact {
		res.Notes = append(res.Notes, "weights split by group is unknown for this format; all counted as dense")
	}
	if a.Layers == 0 {
		res.Notes = append(res.Notes, "architecture unknown (no config.json / GGUF metadata); KV cache not estimated")
	}
	return res
}

func place(in Input, s Settings, w *model.Weights, kv estimate.KV, compute int64) planner.Plan {
	return planner.Place(planner.Request{
		W: w, KV: kv, Compute: compute,
		MMProj: in.extraBytes(s.MMProj), Draft: in.extraBytes(s.Draft),
		HW: s.HW, GPUOverhead: s.GPUOverhead,
	})
}

// MaxContextLimit returns the context ceiling to search/offer.
func MaxContextLimit(a *model.Arch) int {
	if a != nil && a.MaxContext > 0 {
		return a.MaxContext
	}
	return 131072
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
		if lo == limit/256 {
			return limit
		}
		return lo * 256
	}
	if s.HW.VRAM > 0 {
		gpu = search(func(v planner.Verdict) bool { return v == planner.FitsGPU })
	}
	any = search(func(v planner.Verdict) bool { return v != planner.DoesNotFit })
	return
}

func command(in Input, s Settings, r Result) string {
	p := r.Plan
	repo := in.Repo.Ref.Repo
	switch in.Variant.Format {
	case source.FormatGGUF:
		var b strings.Builder
		// llama-server's -c is the total context shared by all -np slots.
		fmt.Fprintf(&b, "llama-server -hf %s:%s -c %d", repo, in.Variant.Name, s.Context*s.Parallel)
		if s.Parallel > 1 {
			fmt.Fprintf(&b, " -np %d", s.Parallel)
		}
		switch {
		case p.Verdict == planner.FitsCPU || (s.HW.VRAM == 0 && !s.HW.Unified):
			b.WriteString(" -ngl 0")
		case p.Verdict == planner.DoesNotFit:
			b.WriteString(" -ngl 999") // weights beyond RAM get mmap-streamed from disk
		case p.NCPUMoE > 0:
			fmt.Fprintf(&b, " -ngl 999 --n-cpu-moe %d", p.NCPUMoE)
		case p.NGL < p.Layers:
			fmt.Fprintf(&b, " -ngl %d", p.NGL)
		default:
			b.WriteString(" -ngl 999")
		}
		if s.KVType.Name != "f16" {
			fmt.Fprintf(&b, " -fa on -ctk %s -ctv %s", s.KVType.Name, s.KVType.Name)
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
			fmt.Fprintf(&b, " --ple %s", s.LookupAlt.Path)
		}
		if s.Draft != nil {
			fmt.Fprintf(&b, " -md %s", path.Base(s.Draft.Path))
		}
		return b.String()
	default:
		if s.Quant != nil {
			return fmt.Sprintf("# what-if %s: find a GGUF quant of %s on huggingface.co, then: llama-server -hf <gguf-repo>:%s -c %d",
				s.Quant.Name, repo, strings.Fields(s.Quant.Name)[0], s.Context)
		}
		if s.HW.Unified || s.HW.VRAM == 0 {
			return fmt.Sprintf("# no vLLM/CUDA path here: use a GGUF quant of %s with llama.cpp, e.g. llama-server -hf <gguf-repo>:Q4_K_M -c %d (try --what-if Q4_K_M)",
				repo, s.Context*s.Parallel)
		}
		var b strings.Builder
		fmt.Fprintf(&b, "vllm serve %s --max-model-len %d", repo, s.Context)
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
			off := (r.Total - p.VRAMCap + (1 << 30) - 1) >> 30
			if off > 0 {
				fmt.Fprintf(&b, " --cpu-offload-gb %d", off)
			}
		}
		return b.String()
	}
}

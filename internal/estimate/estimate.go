// Package estimate computes KV cache, recurrent state and compute buffer
// sizes from an architecture description.
package estimate

import (
	"fmt"
	"strings"

	"vramcalc/internal/model"
)

// KVType is a KV cache element type.
type KVType struct {
	Name  string
	Bytes float64 // bytes per element
}

// KVTypes are the llama.cpp cache types (-ctk/-ctv), plus fp8 for vLLM.
var KVTypes = []KVType{
	{"f16", 2},
	{"bf16", 2},
	{"f32", 4},
	{"q8_0", 34.0 / 32},
	{"fp8", 1},
	{"q5_1", 24.0 / 32},
	{"q5_0", 22.0 / 32},
	{"q4_1", 20.0 / 32},
	{"q4_0", 18.0 / 32},
}

// CycleKVTypes are the ones offered by the TUI selector.
var CycleKVTypes = []string{"f16", "q8_0", "q4_0", "fp8"}

// LookupKVType finds a KV type by name.
func LookupKVType(name string) (KVType, error) {
	n := strings.ToLower(strings.TrimSpace(name))
	if n == "fp16" {
		n = "f16"
	}
	for _, t := range KVTypes {
		if t.Name == n {
			return t, nil
		}
	}
	names := make([]string, len(KVTypes))
	for i, t := range KVTypes {
		names[i] = t.Name
	}
	return KVType{}, fmt.Errorf("unknown KV cache type %q (want one of %s)", name, strings.Join(names, ", "))
}

// Options are the runtime settings that drive context-dependent memory.
type Options struct {
	Context                 int     // tokens per sequence
	Parallel                int     // concurrent sequences (llama.cpp --parallel / batch size)
	KVType                  KVType  // cache element type
	UBatch                  int     // physical batch size (llama.cpp -ub), default 512
	KVBytesPerTokenOverride float64 // manual override (per token, all layers), 0 = off
}

func (o Options) norm() Options {
	if o.Parallel < 1 {
		o.Parallel = 1
	}
	if o.UBatch <= 0 {
		o.UBatch = 512
	}
	if o.KVType.Bytes == 0 {
		o.KVType = KVTypes[0]
	}
	return o
}

// KV is the KV cache / state estimate.
type KV struct {
	Method        string   `json:"method"`
	BytesPerToken float64  `json:"bytes_per_token"` // context-proportional part, per sequence
	FixedBytes    int64    `json:"fixed_bytes"`     // context-independent part (windows, recurrent state), all sequences
	TotalBytes    int64    `json:"total_bytes"`
	PerLayer      []int64  `json:"-"` // bytes attributed to each backbone layer (sums to TotalBytes)
	Approx        bool     `json:"approximate"`
	Notes         []string `json:"notes,omitempty"`
}

// EstimateKV computes the KV cache for arch a under options o.
func EstimateKV(a *model.Arch, o Options) KV {
	o = o.norm()
	if o.KVBytesPerTokenOverride > 0 {
		tot := int64(o.KVBytesPerTokenOverride * float64(o.Context) * float64(o.Parallel))
		kv := KV{Method: "manual override", BytesPerToken: o.KVBytesPerTokenOverride, TotalBytes: tot, Approx: true}
		kv.PerLayer = spread(tot, a.Layers)
		return kv
	}
	if len(a.CompressRatios) > 0 && len(a.KVSourceLayers) > 0 {
		return deepseekV4KV(a, o)
	}
	return genericKV(a, o)
}

func spread(total int64, n int) []int64 {
	if n <= 0 {
		return nil
	}
	out := make([]int64, n)
	for i := range out {
		out[i] = total / int64(n)
	}
	out[n-1] += total - total/int64(n)*int64(n)
	return out
}

func genericKV(a *model.Arch, o Options) KV {
	kv := KV{}
	ctxTok := int64(o.Context) * int64(o.Parallel)
	n := a.Layers
	if n <= 0 {
		kv.Method = "unknown (no layer count)"
		kv.Approx = true
		return kv
	}
	mla := a.KVLoraRank > 0
	switch {
	case mla:
		kv.Method = "MLA (compressed latent KV)"
	case a.KVHeads == 1 && a.Heads > 1:
		kv.Method = "MQA"
	case a.KVHeads > 0 && a.KVHeads < a.Heads:
		kv.Method = fmt.Sprintf("GQA (%d KV heads)", a.KVHeads)
	default:
		kv.Method = "MHA"
	}
	kv.PerLayer = make([]int64, n)
	var swaLayers, recLayers, noneLayers int
	for i := 0; i < n; i++ {
		kind := model.LayerFull
		if a.LayerKinds != nil && i < len(a.LayerKinds) {
			kind = a.LayerKinds[i]
		}
		if a.SharedKVLayers > 0 && i >= n-a.SharedKVLayers {
			kind = model.LayerNone
		}
		var elems int64 // elements per token for this layer
		if mla {
			elems = int64(a.KVLoraRank + a.QKRopeDim)
		} else {
			kvh := a.KVHeads
			if a.KVHeadsPer != nil && i < len(a.KVHeadsPer) {
				kvh = a.KVHeadsPer[i]
			}
			elems = int64(kvh) * int64(a.HeadDimK+a.HeadDimV)
		}
		var b float64
		switch kind {
		case model.LayerFull:
			b = float64(elems) * o.KVType.Bytes * float64(ctxTok)
			kv.BytesPerToken += float64(elems) * o.KVType.Bytes
		case model.LayerSliding:
			swaLayers++
			// llama.cpp sizes SWA caches as n_swa*n_seq + n_ubatch
			tok := int64(a.Window)*int64(o.Parallel) + int64(o.UBatch)
			if tok > ctxTok {
				tok = ctxTok
			}
			b = float64(elems) * o.KVType.Bytes * float64(tok)
			kv.FixedBytes += int64(b)
		case model.LayerRecurrent:
			recLayers++
			b = float64(a.RecurrentStateBytes) * float64(o.Parallel)
			kv.FixedBytes += int64(b)
		case model.LayerNone:
			noneLayers++
		}
		kv.PerLayer[i] = int64(b)
		kv.TotalBytes += int64(b)
	}
	if swaLayers > 0 {
		kv.Method += fmt.Sprintf(", %d/%d sliding-window layers (window %d)", swaLayers, n, a.Window)
	}
	if recLayers > 0 {
		kv.Method += fmt.Sprintf(", %d/%d recurrent layers", recLayers, n)
		if a.RecurrentStateBytes == 0 {
			kv.Approx = true
			kv.Notes = append(kv.Notes, "recurrent state size unknown; counted as 0")
		}
	}
	if a.SharedKVLayers > 0 {
		kv.Notes = append(kv.Notes, fmt.Sprintf("last %d layers reuse earlier KV", a.SharedKVLayers))
	}
	if a.KVHeads == 0 && !mla {
		kv.Approx = true
		kv.Notes = append(kv.Notes, "KV head count missing")
	}
	return kv
}

// deepseekV4KV models DeepSeek-V4/V4.1 compressed sparse attention, following
// the reference inference code (inference/model.py):
//   - every layer (backbone + MTP) keeps a ring buffer of window_size raw KV
//     rows of head_dim elements;
//   - only kv_source layers store compressed KV: max_seq_len/ratio rows of
//     head_dim, shared by every layer with the same ratio;
//   - index-source layers that are also KV sources own an indexer key cache of
//     max_seq_len/ratio rows of index_head_dim.
func deepseekV4KV(a *model.Arch, o Options) KV {
	kv := KV{Method: "DeepSeek-V4 compressed sparse attention (sliding window + shared compressed KV)", Approx: true}
	kv.Notes = append(kv.Notes, "layout from the DeepSeek reference implementation; engines may differ")
	head := a.HeadDimK
	if head == 0 {
		head = 512
	}
	win := a.Window
	if win == 0 {
		win = 128
	}
	nAll := len(a.CompressRatios)
	if nAll < a.Layers {
		nAll = a.Layers
	}
	ctx := int64(o.Context)
	par := float64(o.Parallel)
	kv.PerLayer = make([]int64, max(a.Layers, 1))
	attr := func(layer int, b int64) {
		if layer < 0 || layer >= len(kv.PerLayer) {
			layer = len(kv.PerLayer) - 1
		}
		kv.PerLayer[layer] += b
	}
	// Sliding-window ring buffers (context independent beyond the window).
	w := int64(win)
	if ctx < w {
		w = ctx
	}
	perLayerWin := int64(float64(w*int64(head)) * o.KVType.Bytes * par)
	for l := 0; l < nAll; l++ {
		attr(l, perLayerWin)
		kv.FixedBytes += perLayerWin
	}
	isIndex := map[int]bool{}
	for _, l := range a.IndexSourceLayers {
		isIndex[l] = true
	}
	for _, l := range a.KVSourceLayers {
		if l < 0 || l >= len(a.CompressRatios) {
			continue
		}
		r := a.CompressRatios[l]
		if r <= 0 {
			continue
		}
		perTok := float64(head) / float64(r) * o.KVType.Bytes
		if isIndex[l] && a.IndexHeadDim > 0 {
			perTok += float64(a.IndexHeadDim) / float64(r) * o.KVType.Bytes
		}
		kv.BytesPerToken += perTok
		attr(l, int64(perTok*float64(ctx)*par))
	}
	for _, b := range kv.PerLayer {
		kv.TotalBytes += b
	}
	return kv
}

// Compute estimates the activation / compute buffer an engine like llama.cpp
// allocates on the device that runs the graph (heuristic, assumes flash
// attention). It scales with the physical batch, hidden size and vocab.
func Compute(a *model.Arch, o Options) int64 {
	o = o.norm()
	ub := int64(o.UBatch)
	hidden := int64(a.Hidden)
	if hidden == 0 {
		hidden = 4096
	}
	vocab := int64(a.Vocab)
	if vocab == 0 {
		vocab = 32000
	}
	act := ub * hidden * 4 * 12 // residual stream, norms, attention/FFN intermediates (f32)
	logits := ub * vocab * 4    // output logits for a full ubatch
	moe := int64(0)
	if a.ExpertsUsed > 0 {
		moe = ub * int64(a.ExpertsUsed) * hidden * 4 * 2
	}
	b := act + logits + moe
	if min := int64(256 << 20); b < min {
		b = min
	}
	return b
}

// QuantPreset is a hypothetical target precision for re-quantizing a
// safetensors checkpoint.
type QuantPreset struct {
	Name string
	BPW  float64
}

// QuantPresets are typical effective bits-per-weight of GGUF/other formats.
var QuantPresets = []QuantPreset{
	{"BF16", 16},
	{"Q8_0 / FP8", 8.5},
	{"Q6_K", 6.56},
	{"Q5_K_M", 5.69},
	{"Q4_K_M", 4.85},
	{"IQ4_XS", 4.25},
	{"Q3_K_M", 3.91},
	{"Q2_K", 3.35},
	{"IQ2_XXS", 2.06},
	{"IQ1_S", 1.56},
}

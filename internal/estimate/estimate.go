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

// KVTypes are the llama.cpp cache types (-ctk/-ctv). fp8 is vLLM's name
// for the one llama.cpp calls f8_e4m3.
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
	{"iq4_nl", 18.0 / 32},
}

// CycleKVTypes are the ones offered by the TUI selector.
var CycleKVTypes = []string{"f16", "q8_0", "q4_0", "fp8"}

// LookupKVType finds a KV type by name.
func LookupKVType(name string) (KVType, error) {
	n := strings.ToLower(strings.TrimSpace(name))
	switch n {
	case "fp16":
		n = "f16"
	case "f8_e4m3", "f8":
		n = "fp8"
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
	GPUs                    int     // GPUs the layers are split over (0 or 1 = one device)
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
	if a.DSV4 && len(a.CompressRatios) > 0 {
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

// cellPad is the multiple llama.cpp rounds the context and the sliding-window
// cache up to (llama-context.cpp, llama-kv-cache-iswa.cpp).
const cellPad = 256

func padCells(n int64) int64 { return (n + cellPad - 1) / cellPad * cellPad }

// swaCells is the size, per sequence, of the cache of a sliding-window
// layer: n_swa + n_ubatch cells, never more than the context. This is the
// layout with one KV stream per sequence, which is what an explicit
// llama-server -np gives (calc.command always passes it).
func swaCells(a *model.Arch, o Options) int64 {
	return padCells(min(padCells(int64(o.Context)), int64(a.Window)+int64(o.UBatch)))
}

func genericKV(a *model.Arch, o Options) KV {
	kv := KV{}
	ctxSeq := padCells(int64(o.Context))
	par := int64(o.Parallel)
	ctxTok := ctxSeq * par
	n := a.Layers
	if n <= 0 {
		kv.Method = "unknown (no layer count)"
		kv.Approx = true
		return kv
	}
	if a.NoCache {
		kv.Method = "none (encoder model: nothing is cached between calls)"
		kv.PerLayer = make([]int64, n)
		return kv
	}
	mla := a.KOnly || a.KVLoraRank > 0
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
	var swaLayers, recLayers, noneLayers, indexLayers int
	for i := 0; i < n; i++ {
		kind := model.LayerFull
		if a.LayerKinds != nil && i < len(a.LayerKinds) {
			kind = a.LayerKinds[i]
		}
		if a.SharedKVLayers > 0 && i >= n-a.SharedKVLayers {
			kind = model.LayerNone
		}
		var elems int64 // elements per token for this layer
		if mla && !a.KOnly {
			elems = int64(a.KVLoraRank + a.QKRopeDim)
		} else {
			kvh := a.KVHeads
			if a.KVHeadsPer != nil && i < len(a.KVHeadsPer) {
				kvh = a.KVHeadsPer[i]
			}
			dk, dv := a.HeadDimK, a.HeadDimV
			if a.KOnly {
				dv = 0 // llama.cpp's MLA cache keeps the keys only
			}
			if kind == model.LayerSliding {
				// Gemma 4 uses narrower heads in its sliding-window layers.
				if a.HeadDimKSWA > 0 {
					dk = a.HeadDimKSWA
				}
				if a.HeadDimVSWA > 0 && !a.KOnly {
					dv = a.HeadDimVSWA
				}
			}
			elems = int64(kvh) * int64(dk+dv)
		}
		var b float64
		switch kind {
		case model.LayerFull:
			b = float64(elems) * o.KVType.Bytes * float64(ctxTok)
			kv.BytesPerToken += float64(elems) * o.KVType.Bytes
		case model.LayerSliding:
			swaLayers++
			b = float64(elems) * o.KVType.Bytes * float64(swaCells(a, o)*par)
			kv.FixedBytes += int64(b)
		case model.LayerRecurrent:
			recLayers++
			b = float64(a.RecurrentStateBytes) * float64(o.Parallel)
			kv.FixedBytes += int64(b)
		case model.LayerNone:
			noneLayers++
		}
		if a.StateEveryLayer && kind != model.LayerRecurrent {
			st := float64(a.RecurrentStateBytes) * float64(par)
			b += st
			kv.FixedBytes += int64(st)
		}
		if a.IndexerElems > 0 && i < len(a.IndexerLayers) && a.IndexerLayers[i] {
			// the indexer keys of a sparse-attention layer, cached for the whole context
			idx := float64(a.IndexerElems) * o.KVType.Bytes
			b += idx * float64(ctxTok)
			kv.BytesPerToken += idx
			indexLayers++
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
	if indexLayers > 0 {
		kv.Method += fmt.Sprintf(", %d indexer key caches", indexLayers)
	}
	if a.KVHeads == 0 && !mla {
		kv.Approx = true
		kv.Notes = append(kv.Notes, "KV head count missing")
	}
	return kv
}

// deepseekV4KV sizes DeepSeek V4 / V4.1 compressed sparse attention the way
// llama.cpp lays it out (llama-kv-cache-dsv4.cpp). Every cache is per
// sequence and holds keys only:
//   - a raw window in every backbone layer: window + ubatch cells;
//   - V4 (ratios 4 and 128): each compressed layer keeps ctx/ratio rows; the
//     ratio-4 layers also keep lightning-indexer keys for those rows;
//   - V4.1 (KV source layers): only the sources store rows, ctx/ratio of
//     key + indexer width, read by every layer that shares them;
//   - small f32 compressor states.
//
// With layers split over several GPUs, each extra GPU that reads a V4.1
// source keeps a mirror of it; that is not counted here.
func deepseekV4KV(a *model.Arch, o Options) KV {
	kv := KV{Method: "DeepSeek-V4 compressed sparse attention (window + compressed KV)"}
	key := int64(a.HeadDimK) * int64(max(a.KVHeads, 1))
	if key == 0 {
		key = 512
	}
	idx := int64(a.IndexHeadDim)
	win := int64(a.Window)
	if win == 0 {
		win = 128
	}
	ctxSeq := padCells(int64(o.Context))
	par := float64(o.Parallel)
	bpe := o.KVType.Bytes
	n := max(a.Layers, 1)
	kv.PerLayer = make([]int64, n)
	attr := func(layer int, b float64, fixed bool) {
		if layer < 0 || layer >= n {
			layer = n - 1
		}
		kv.PerLayer[layer] += int64(b)
		if fixed {
			kv.FixedBytes += int64(b)
		}
	}
	// compressed rows of ratio r, and the f32 compressor state behind them
	rows := func(r int64) int64 { return padCells(max(1, (ctxSeq+r-1)/r)) }
	compressed := func(layer int, r, elems, state int64) {
		attr(layer, float64(rows(r)*elems)*bpe*par, false)
		kv.BytesPerToken += float64(elems) / float64(r) * bpe
		attr(layer, float64(state)*par, true)
	}

	rawCells := padCells(min(ctxSeq, win+int64(o.UBatch)))
	for l := 0; l < a.Layers; l++ {
		attr(l, float64(rawCells*key)*bpe*par, true)
	}
	ratio := func(l int) int64 {
		if l < 0 || l >= len(a.CompressRatios) || l >= n {
			return 0
		}
		return int64(a.CompressRatios[l])
	}
	if len(a.KVSourceLayers) > 0 { // V4.1
		for _, l := range a.KVSourceLayers {
			if r := ratio(l); r > 0 {
				compressed(l, r, key+idx, 8*r*key)
			}
		}
		kv.Notes = append(kv.Notes, "layers split over several GPUs add a mirror of the shared compressed KV per extra GPU")
	} else { // V4
		const csa = 4 // the ratio whose layers carry the lightning indexer
		for l := 0; l < n; l++ {
			switch r := ratio(l); {
			case r == csa:
				compressed(l, r, key+idx, 32*r*key+128*idx)
			case r > 0:
				compressed(l, r, key, 8*r*key)
			}
		}
	}
	for _, b := range kv.PerLayer {
		kv.TotalBytes += b
	}
	return kv
}

// Compute estimates the compute buffers llama.cpp reserves next to the
// weights and the KV cache: the graph buffer on each device that runs
// layers, plus the smaller host-side input buffer. It is a heuristic,
// calibrated on llama-server b12803 (flash attention on, -np given) with
// Metal and CUDA over five architectures of 2B to 27B, contexts of 2K to
// 262K, -ub 128 to 2048 and 1 to 4 sequences. On one device it stays within
// about 50 MiB of the logged sizes, a little on the high side.
//
// Per token of a physical batch the graph keeps three feed-forward-wide
// tensors and about five hidden-wide ones alive. On top of that come the
// attention masks (batch x cache cells), one row of logits per sequence
// (llama-server reserves no more; a client that leaves n_outputs_max at its
// default reserves a full batch of them), per-layer input embeddings, and,
// with several sequences, a gathered copy of one layer's keys and values.
// Without flash attention the buffer also grows by batch x context x heads.
//
// Layers split over several GPUs cost much more: every GPU reserves a graph
// buffer about 1.5 times the single one, and the masks take 8 bytes per cell
// on each GPU and on the host instead of 2 (measured on two RTX 3090s, where
// a 27B model at 262K reserved 2.9 GiB on the cards and 1.1 GiB on the host).
func Compute(a *model.Arch, o Options) int64 {
	o = o.norm()
	ub := int64(o.UBatch)
	par := int64(o.Parallel)
	hidden := int64(a.Hidden)
	if hidden == 0 {
		hidden = 4096
	}
	vocab := int64(a.Vocab)
	if vocab == 0 {
		vocab = 32000
	}
	ffn := int64(a.FFN)
	if ffn == 0 {
		ffn = 4 * hidden
	}
	wide := 3 * ffn // floats per token in feed-forward-wide tensors
	if a.ExpertsUsed > 0 {
		// The routed experts in use run side by side.
		eff := int64(a.ExpertFFN)
		if eff == 0 {
			eff = ffn
		}
		wide = max(wide, int64(a.ExpertsUsed)*(3*eff+hidden))
	}
	act := ub * 4 * (wide + 5*hidden)

	cells := padCells(int64(o.Context)) // cache cells one sequence can attend to
	for _, k := range a.LayerKinds {
		if k == model.LayerSliding {
			cells += swaCells(a, o)
			break
		}
	}
	maskBytes := int64(5)      // per cell: about 3 on the device and 2 on the host
	inputs := ub * hidden * 16 // host-side batch inputs
	if g := int64(o.GPUs); g > 1 {
		act = g * act * 3 / 2
		maskBytes = 8*g + 8
		inputs = inputs * 5 / 2
	}
	masks := ub * cells * maskBytes
	logits := par * vocab * 4
	perLayer := 2 * ub * int64(a.Layers) * int64(a.PerLayerEmbd) * 4

	var gather int64
	if par > 1 {
		for _, b := range EstimateKV(a, o).PerLayer {
			gather = max(gather, b)
		}
	}
	const fixed = 16 << 20
	return act + masks + logits + inputs + perLayer + gather + fixed
}

// QuantPreset is a hypothetical target precision for re-quantizing a
// safetensors checkpoint.
type QuantPreset struct {
	Name string
	BPW  float64 // bits per weight of the blocks
	// llama.cpp's quantizer keeps the output head at Q6_K (Q5_K for the
	// 1- and 2-bit types) and gives untied token embeddings their own type,
	// which is why small models come out above the nominal figure.
	OutputBPW, EmbedBPW float64
}

// QuantPresets are the bits per weight of GGUF quant mixes, fitted to real
// files of 8B to 70B models (within about 2% of their size).
var QuantPresets = []QuantPreset{
	{"BF16", 16, 16, 16},
	{"Q8_0 / FP8", 8.5, 8.5, 8.5},
	{"Q6_K", 6.5625, 6.5625, 6.5625},
	{"Q5_K_M", 5.65, 6.5625, 5.5},
	{"Q4_K_M", 4.79, 6.5625, 4.5},
	{"IQ4_XS", 4.30, 6.5625, 4.25},
	{"Q3_K_M", 3.85, 6.5625, 3.4375},
	{"Q2_K", 2.94, 6.5625, 2.625},
	{"IQ2_XXS", 2.12, 5.5, 2.625},
	{"IQ1_S", 1.70, 5.5, 2.625},
}

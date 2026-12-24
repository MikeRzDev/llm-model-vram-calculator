// Package model holds the normalized description of a model: its
// architecture (from config.json or GGUF metadata) and its weights broken
// down into placement-relevant groups.
package model

import (
	"regexp"
	"strconv"
	"strings"
)

// Group is a placement-relevant category of weights.
type Group int

const (
	GroupDense   Group = iota // attention, shared experts, dense FFN, norms, router
	GroupExperts              // routed MoE experts
	GroupEmbed                // input token embeddings (looked up, not multiplied)
	GroupLookup               // large lookup tables: engram / per-layer embeddings
	GroupOutput               // LM head
	GroupVision               // vision / audio encoder and projector
	GroupDraft                // MTP / draft / speculative heads
	NumGroups
)

var groupNames = [NumGroups]string{
	"Attention & dense", "Routed experts", "Token embeddings", "Lookup tables (engram/PLE)",
	"Output head", "Vision/audio encoder", "MTP / draft heads",
}

func (g Group) String() string { return groupNames[g] }

// Key is a stable machine-friendly name.
func (g Group) Key() string {
	return [...]string{"dense", "experts", "embed", "lookup", "output", "vision", "draft"}[g]
}

// Stat is a params/bytes pair.
type Stat struct {
	Params int64 `json:"params"`
	Bytes  int64 `json:"bytes"`
}

func (s *Stat) add(p, b int64) { s.Params += p; s.Bytes += b }

// LayerStat is the per-transformer-block breakdown used for offload planning.
type LayerStat struct {
	Dense   Stat `json:"dense"`
	Experts Stat `json:"experts"`
}

// Weights is the grouped weight breakdown of one model variant.
type Weights struct {
	Groups [NumGroups]Stat
	Layers []LayerStat // indexed by block number (backbone only)
	// DTypes counts bytes per stored dtype, for display.
	DTypes map[string]int64
	// Exact is false when sizes were only estimated (e.g. no headers).
	Exact bool
	// LazyBytes is the part of the lookup tables llama.cpp does not keep in
	// memory: per-layer embedding tables over 4 GiB are read from disk row
	// by row (its default lazy mode). LazyCapable is what it would read that
	// way with -lzm on. Both are part of Groups[GroupLookup].
	LazyBytes   int64
	LazyCapable int64
	// Unloaded is the part of Groups[GroupDraft] the engine leaves on disk:
	// llama.cpp skips MTP / NextN layers stored in a GGUF unless asked for
	// them (load_mtp).
	Unloaded int64
}

// LazyThreshold is the tensor size above which llama.cpp's default lazy
// mode reads a marked lookup table on demand (llama-model-loader.cpp).
const LazyThreshold = 4 << 30

// LazyLookupArch reports the GGUF architectures whose per-layer embedding
// table llama.cpp marks for on-demand reading.
func LazyLookupArch(arch string) bool {
	switch arch {
	case "gemma4", "deepseek41", "qwen4exp", "hy_v4_flash":
		return true
	}
	return false
}

// Resident is the weight bytes that have to be held in memory.
func (w *Weights) Resident() int64 { return w.Total().Bytes - w.LazyBytes - w.Unloaded }

// Total returns the total of all groups.
func (w *Weights) Total() Stat {
	var t Stat
	for _, g := range w.Groups {
		t.add(g.Params, g.Bytes)
	}
	return t
}

// HasExperts reports whether there are routed experts.
func (w *Weights) HasExperts() bool { return w.Groups[GroupExperts].Bytes > 0 }

// Clone returns a deep copy.
func (w *Weights) Clone() *Weights {
	c := *w
	c.Layers = append([]LayerStat(nil), w.Layers...)
	c.DTypes = map[string]int64{}
	for k, v := range w.DTypes {
		c.DTypes[k] = v
	}
	return &c
}

// Requantize returns a copy re-sized the way llama.cpp's quantizer lays a
// file out: body bits per weight for the blocks, output for the output head
// (it is kept at a higher precision), embed for the token embeddings. Tied
// embeddings serve as the output head and take its precision. A vision
// tower ships as a separate 16-bit projector file, so it keeps its size
// (halved if stored as 32-bit).
func (w *Weights) Requantize(body, output, embed float64) *Weights {
	c := w.Clone()
	sz := func(s *Stat, bpw float64) {
		if s.Params > 0 {
			s.Bytes = int64(float64(s.Params) * bpw / 8)
		}
	}
	tied := c.Groups[GroupOutput].Bytes == 0
	for i := range c.Groups {
		switch Group(i) {
		case GroupOutput:
			sz(&c.Groups[i], output)
		case GroupEmbed:
			if tied {
				sz(&c.Groups[i], output)
			} else {
				sz(&c.Groups[i], embed)
			}
		case GroupVision:
			if v := &c.Groups[i]; v.Params > 0 {
				v.Bytes = min(v.Bytes, v.Params*2)
			}
		default:
			sz(&c.Groups[i], body)
		}
	}
	for i := range c.Layers {
		sz(&c.Layers[i].Dense, body)
		sz(&c.Layers[i].Experts, body)
	}
	c.DTypes = nil
	c.LazyBytes, c.LazyCapable = 0, 0
	c.Unloaded = c.Groups[GroupDraft].Bytes // the result is a GGUF: see Unloaded
	return c
}

// Builder accumulates tensors into Weights.
type Builder struct {
	W             *Weights
	BackboneLayer int // number of backbone layers; blocks >= this are draft/MTP
	PackedFP4     bool
	PackedBits    int // bits for GPTQ/AWQ-style int32 packed qweight
	// LazyLookup: the engine can read this model's per-layer embedding
	// table from disk on demand (see LazyLookupArch).
	LazyLookup bool
}

// NewBuilder creates a builder for a model with the given backbone layer count.
func NewBuilder(layers int) *Builder {
	return &Builder{W: &Weights{DTypes: map[string]int64{}, Exact: true}, BackboneLayer: layers}
}

var (
	layerRe  = regexp.MustCompile(`(?:^|\.)(?:layers|blk|h|block|blocks|decoder\.layers)\.(\d+)\.`)
	visionRe = regexp.MustCompile(`(?i)(^|\.)(vision|visual|vit|vision_tower|vision_model|image_encoder|audio|audio_tower|audio_model|mm_projector|multi_modal_projector|aligner|siglip|connector|resampler|embed_vision|embed_audio|image_newline|image_start|image_end|patch_embed)(\.|_|$)|^(v|a|mm)\.`)
	draftRe  = regexp.MustCompile(`(?i)(^|\.)(mtp|nextn|dspark|eagle|medusa|draft)(\.|_|$)|\.(eh_proj|enorm|hnorm|shared_head)\.`)
	// GGUF: exactly the tensors llama.cpp's --n-cpu-moe keeps in RAM
	// (ffn_{up,down,gate,gate_up}_{ch,}exps); other "_exps" tensors such as
	// attn_v_exps stay with the layer.
	expertRe = regexp.MustCompile(`(^|\.)experts\.|\.ffn_(up|down|gate|gate_up)_(ch)?exps(\.|$)|\.experts_|block_sparse_moe\.experts|mlp\.experts$|\.mlp\.mlp[12]_(weight|bias)`)
	lookupRe = regexp.MustCompile(`(?i)engram\.embed|per_layer_token_embd|embed_tokens_per_layer|(^|\.)ple\.|ngram_embed|hash_embed`)
	embedRe  = regexp.MustCompile(`(?i)(^|\.)(embed_tokens|token_embd|tok_embeddings|wte|word_embeddings|embed|embeddings|embedding)\.(weight|scale|qweight|scales)$|(^|\.)token_embd$`)
	outputRe = regexp.MustCompile(`(?i)(^|\.)(lm_head|output|head|embed_out|output_layer)\.(weight|scale|qweight|scales|bias)$`)
	// quantization side-tensors: count bytes, not parameters
	auxRe = regexp.MustCompile(`(?i)(\.|_)(scale|scales|scale_inv|weight_scale|weight_scale_inv|input_scale|zeros|qzeros|g_idx|amax|absmax|quant_map|nested_absmax|nested_quant_map|quant_state.*)$`)
)

// LayerOf returns the block index in a tensor name, or -1.
func LayerOf(name string) int {
	m := layerRe.FindStringSubmatch(name)
	if m == nil {
		return -1
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// Classify returns the group of a tensor. backbone is the number of backbone
// layers (block indices >= backbone are treated as MTP/draft); 0 disables that.
func Classify(name string, backbone int) Group {
	n := strings.TrimPrefix(name, "model.")
	n = strings.TrimPrefix(n, "language_model.")
	n = strings.TrimPrefix(n, "model.")
	switch {
	case visionRe.MatchString(n) && !strings.Contains(n, "language_model"):
		return GroupVision
	case draftRe.MatchString(n):
		return GroupDraft
	}
	if l := LayerOf(n); l >= 0 && backbone > 0 && l >= backbone {
		return GroupDraft
	}
	switch {
	case lookupRe.MatchString(n):
		return GroupLookup
	case expertRe.MatchString(n) && !strings.Contains(n, "shared_expert") && !strings.Contains(n, "_shexp"):
		return GroupExperts
	case LayerOf(n) < 0 && embedRe.MatchString(n):
		return GroupEmbed
	case LayerOf(n) < 0 && outputRe.MatchString(n):
		return GroupOutput
	}
	return GroupDense
}

// Add records one tensor. elems is the element count from the shape, dtype
// the stored dtype.
func (b *Builder) Add(name, dtype string, elems, bytes int64) {
	params := elems
	up := strings.ToUpper(dtype)
	switch {
	case auxRe.MatchString(name):
		params = 0
	case strings.HasSuffix(name, "_blocks") && (up == "U8" || up == "I8"):
		params = elems * 2 // MXFP4 blocks (gpt-oss)
	case b.PackedFP4 && (up == "U8" || up == "I8"):
		params = elems * 2
	case strings.HasSuffix(name, "qweight") && (up == "I32" || up == "U32") && b.PackedBits > 0:
		params = elems * int64(32/b.PackedBits)
	}
	g := Classify(name, b.BackboneLayer)
	b.W.Groups[g].add(params, bytes)
	b.W.DTypes[up] += bytes
	if g == GroupLookup && b.LazyLookup && strings.Contains(name, "per_layer_token_embd") {
		b.W.LazyCapable += bytes
		if bytes > LazyThreshold {
			b.W.LazyBytes += bytes
		}
	}
	if g == GroupDense || g == GroupExperts {
		n := strings.TrimPrefix(strings.TrimPrefix(name, "model."), "language_model.")
		if l := LayerOf(n); l >= 0 && l < maxLayers {
			for len(b.W.Layers) <= l {
				b.W.Layers = append(b.W.Layers, LayerStat{})
			}
			if g == GroupExperts {
				b.W.Layers[l].Experts.add(params, bytes)
			} else {
				b.W.Layers[l].Dense.add(params, bytes)
			}
		}
	}
}

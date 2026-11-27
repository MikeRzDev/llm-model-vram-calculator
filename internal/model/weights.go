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
}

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

// Requantize returns a copy where every group is re-sized to bpw bits per
// parameter. Small tensors (norms, biases) are kept as they are in practice
// at higher precision, which we approximate by applying bpw uniformly.
func (w *Weights) Requantize(bpw float64) *Weights {
	c := w.Clone()
	sz := func(s *Stat) {
		if s.Params > 0 {
			s.Bytes = int64(float64(s.Params) * bpw / 8)
		}
	}
	for i := range c.Groups {
		sz(&c.Groups[i])
	}
	for i := range c.Layers {
		sz(&c.Layers[i].Dense)
		sz(&c.Layers[i].Experts)
	}
	c.DTypes = nil
	return c
}

// Builder accumulates tensors into Weights.
type Builder struct {
	W             *Weights
	BackboneLayer int // number of backbone layers; blocks >= this are draft/MTP
	PackedFP4     bool
	PackedBits    int // bits for GPTQ/AWQ-style int32 packed qweight
}

// NewBuilder creates a builder for a model with the given backbone layer count.
func NewBuilder(layers int) *Builder {
	return &Builder{W: &Weights{DTypes: map[string]int64{}, Exact: true}, BackboneLayer: layers}
}

var (
	layerRe  = regexp.MustCompile(`(?:^|\.)(?:layers|blk|h|block|blocks|decoder\.layers)\.(\d+)\.`)
	visionRe = regexp.MustCompile(`(?i)(^|\.)(vision|visual|vit|vision_tower|vision_model|image_encoder|audio|audio_tower|audio_model|mm_projector|multi_modal_projector|aligner|siglip|connector|resampler|embed_vision|embed_audio|image_newline|image_start|image_end|patch_embed)(\.|_|$)|^(v|a|mm)\.`)
	draftRe  = regexp.MustCompile(`(?i)(^|\.)(mtp|nextn|dspark|eagle|medusa|draft)(\.|_|$)|\.(eh_proj|enorm|hnorm|shared_head)\.`)
	expertRe = regexp.MustCompile(`(^|\.)experts\.|_exps(\.|$)|\.experts_|block_sparse_moe\.experts|mlp\.experts$|\.mlp\.mlp[12]_(weight|bias)`)
	lookupRe = regexp.MustCompile(`(?i)engram\.embed|per_layer_token_embd|embed_tokens_per_layer|ple\.|ngram_embed|hash_embed`)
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
	if g == GroupDense || g == GroupExperts {
		n := strings.TrimPrefix(strings.TrimPrefix(name, "model."), "language_model.")
		if l := LayerOf(n); l >= 0 && l < 4096 {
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

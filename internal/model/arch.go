package model

import (
	"encoding/json"
	"strings"

	"vramcalc/internal/gguf"
)

// LayerKind is the kind of sequence mixer of a block.
type LayerKind int

const (
	LayerFull      LayerKind = iota // full (global) attention
	LayerSliding                    // sliding-window / chunked attention
	LayerRecurrent                  // Mamba / linear attention / RWKV: fixed-size state
	LayerNone                       // no KV at all (e.g. MLP-only block, KV-shared layer)
)

// Arch is the architecture information needed for memory estimation.
type Arch struct {
	ModelType      string      `json:"model_type"`
	Layers         int         `json:"layers"`       // backbone blocks
	DraftLayers    int         `json:"draft_layers"` // MTP / nextn blocks
	Hidden         int         `json:"hidden"`
	Heads          int         `json:"heads"`
	KVHeads        int         `json:"kv_heads"`
	KVHeadsPer     []int       `json:"kv_heads_per_layer,omitempty"` // per-layer KV heads when they vary
	HeadDimK       int         `json:"head_dim_k"`
	HeadDimV       int         `json:"head_dim_v"`
	KVLoraRank     int         `json:"kv_lora_rank,omitempty"` // MLA latent rank
	QKRopeDim      int         `json:"qk_rope_dim,omitempty"`
	Window         int         `json:"sliding_window,omitempty"`
	LayerKinds     []LayerKind `json:"layer_kinds,omitempty"` // nil = all full attention
	MaxContext     int         `json:"max_context"`
	Vocab          int         `json:"vocab"`
	Experts        int         `json:"experts,omitempty"`
	ExpertsUsed    int         `json:"experts_used,omitempty"`
	SharedKVLayers int         `json:"shared_kv_layers,omitempty"` // trailing layers reusing earlier KV (Gemma 3n)

	// Recurrent-state sizing (bytes per sequence per recurrent layer, f32).
	RecurrentStateBytes int64 `json:"recurrent_state_bytes,omitempty"`

	// DeepSeek-V4-style compressed sparse attention.
	CompressRatios    []int `json:"compress_ratios,omitempty"`
	KVSourceLayers    []int `json:"kv_source_layers,omitempty"`
	IndexSourceLayers []int `json:"index_source_layers,omitempty"`
	IndexHeadDim      int   `json:"index_head_dim,omitempty"`

	// Quantization hints from config.json.
	PackedFP4  bool     `json:"-"`
	PackedBits int      `json:"-"`
	Notes      []string `json:"notes,omitempty"`
}

// cfg is a loosely typed JSON object with lookup helpers.
type cfg map[string]any

func (c cfg) num(keys ...string) (float64, bool) {
	for _, k := range keys {
		switch v := c[k].(type) {
		case float64:
			return v, true
		case bool:
			if v {
				return 1, true
			}
			return 0, true
		}
	}
	return 0, false
}

func (c cfg) int(keys ...string) int {
	v, _ := c.num(keys...)
	return int(v)
}

func (c cfg) str(keys ...string) string {
	for _, k := range keys {
		if s, ok := c[k].(string); ok {
			return s
		}
	}
	return ""
}

func (c cfg) obj(key string) cfg {
	if m, ok := c[key].(map[string]any); ok {
		return cfg(m)
	}
	return nil
}

func (c cfg) ints(key string) []int {
	a, ok := c[key].([]any)
	if !ok {
		return nil
	}
	out := make([]int, 0, len(a))
	for _, e := range a {
		if f, ok := e.(float64); ok {
			out = append(out, int(f))
		}
	}
	return out
}

func (c cfg) strs(key string) []string {
	a, ok := c[key].([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(a))
	for _, e := range a {
		if s, ok := e.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

// ArchFromConfig builds Arch from a transformers config.json. Nested
// text_config / llm_config / language_config objects take precedence.
func ArchFromConfig(raw []byte) (*Arch, error) {
	var top map[string]any
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, err
	}
	c := cfg(top)
	for _, k := range []string{"text_config", "llm_config", "language_config", "thinker_config"} {
		if sub := c.obj(k); sub != nil {
			if k == "thinker_config" {
				if tc := sub.obj("text_config"); tc != nil {
					sub = tc
				}
			}
			merged := cfg{}
			for kk, v := range c {
				merged[kk] = v
			}
			for kk, v := range sub {
				merged[kk] = v
			}
			c = merged
			break
		}
	}
	a := &Arch{ModelType: c.str("model_type")}
	a.Layers = c.int("num_hidden_layers", "n_layer", "num_layers", "n_layers")
	a.Hidden = c.int("hidden_size", "n_embd", "d_model", "dim", "model_dim")
	a.Heads = c.int("num_attention_heads", "n_head", "n_heads", "num_heads")
	a.KVHeads = c.int("num_key_value_heads", "num_kv_heads", "n_kv_heads", "multi_query_group_num", "n_head_kv")
	if a.KVHeads == 0 {
		if mq, _ := c.num("multi_query"); mq == 1 {
			a.KVHeads = 1
		} else {
			a.KVHeads = a.Heads
		}
	}
	a.HeadDimK = c.int("head_dim", "attention_head_dim", "kv_channels")
	if a.HeadDimK == 0 && a.Heads > 0 {
		a.HeadDimK = a.Hidden / a.Heads
	}
	a.HeadDimV = a.HeadDimK
	if v := c.int("v_head_dim"); v > 0 {
		a.HeadDimV = v
	}
	a.KVLoraRank = c.int("kv_lora_rank")
	a.QKRopeDim = c.int("qk_rope_head_dim")
	a.MaxContext = c.int("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "max_sequence_length", "n_ctx")
	if a.MaxContext == 0 {
		if rs := c.obj("rope_scaling"); rs != nil {
			a.MaxContext = rs.int("original_max_position_embeddings")
		}
	}
	a.Vocab = c.int("vocab_size", "padded_vocab_size")
	a.Experts = c.int("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts", "n_experts")
	a.ExpertsUsed = c.int("num_experts_per_tok", "moe_top_k", "num_experts_per_token", "top_k", "n_activated_experts", "moe_k")
	a.DraftLayers = c.int("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", "n_mtp_layers")
	a.SharedKVLayers = c.int("num_kv_shared_layers")

	// Sliding window / layer kinds.
	useSWA := true
	if v, ok := c.num("use_sliding_window"); ok && v == 0 {
		useSWA = false
	}
	a.Window = c.int("sliding_window", "attention_window_size", "window_size", "attention_chunk_size")
	if !useSWA {
		a.Window = 0
	}
	a.LayerKinds = layerKindsFromConfig(c, a)

	// DeepSeek-V4-style compressed attention.
	a.CompressRatios = c.ints("compress_ratios")
	a.KVSourceLayers = c.ints("kv_source_layer_ids")
	if a.KVSourceLayers == nil {
		a.KVSourceLayers = c.ints("kv_source_layers")
	}
	a.IndexSourceLayers = c.ints("index_source_layer_ids")
	if a.IndexSourceLayers == nil {
		a.IndexSourceLayers = c.ints("index_source_layers")
	}
	a.IndexHeadDim = c.int("index_head_dim")

	// Recurrent state.
	a.RecurrentStateBytes = recurrentStateFromConfig(c, a)

	// Quantization hints for parameter counting.
	if q := cfg(top).obj("quantization_config"); q != nil {
		method := strings.ToLower(q.str("quant_method"))
		ed := strings.ToLower(q.str("expert_dtype", "weight_dtype"))
		if ed == "fp4" || method == "mxfp4" || method == "nvfp4" || method == "fp4" {
			a.PackedFP4 = true
		}
		if b := q.int("bits", "w_bit"); b > 0 && b < 32 {
			a.PackedBits = b
		}
	}
	return a, nil
}

func layerKindsFromConfig(c cfg, a *Arch) []LayerKind {
	n := a.Layers
	if n <= 0 {
		return nil
	}
	kinds := make([]LayerKind, n)
	fill := func(k LayerKind) {
		for i := range kinds {
			kinds[i] = k
		}
	}
	set := false
	if lt := c.strs("layer_types"); len(lt) > 0 {
		set = true
		for i := 0; i < n && i < len(lt); i++ {
			kinds[i] = kindFromString(lt[i])
		}
	} else if lt := c.strs("layers_block_type"); len(lt) > 0 {
		set = true
		for i := 0; i < n && i < len(lt); i++ {
			kinds[i] = kindFromString(lt[i])
		}
	} else if p := c.str("hybrid_override_pattern"); p != "" {
		set = true // Nemotron-H: M = mamba, * = attention, - = MLP
		for i := 0; i < n && i < len(p); i++ {
			switch p[i] {
			case '*':
				kinds[i] = LayerFull
			case 'M':
				kinds[i] = LayerRecurrent
			default:
				kinds[i] = LayerNone
			}
		}
	} else if fi := c.int("full_attention_interval"); fi > 0 {
		set = true // Qwen3-Next: every fi-th layer is full attention, the rest linear
		for i := range kinds {
			if (i+1)%fi == 0 {
				kinds[i] = LayerFull
			} else {
				kinds[i] = LayerRecurrent
			}
		}
	} else if period := c.int("attn_layer_period"); period > 0 {
		set = true // Jamba
		off := c.int("attn_layer_offset")
		for i := range kinds {
			if i%period == off {
				kinds[i] = LayerFull
			} else {
				kinds[i] = LayerRecurrent
			}
		}
	} else if a.Window > 0 {
		pattern := c.int("sliding_window_pattern")
		mt := a.ModelType
		switch {
		case pattern > 0:
		case strings.HasPrefix(mt, "gemma2"):
			pattern = 2
		case strings.HasPrefix(mt, "gemma3"):
			pattern = 6
		case strings.HasPrefix(mt, "cohere2"):
			pattern = 4
		case strings.HasPrefix(mt, "llama4"):
			pattern = 4
		}
		if pattern > 0 {
			set = true
			for i := range kinds {
				if (i+1)%pattern == 0 {
					kinds[i] = LayerFull
				} else {
					kinds[i] = LayerSliding
				}
			}
		}
	}
	if strings.HasPrefix(a.ModelType, "mamba") || strings.HasPrefix(a.ModelType, "rwkv") {
		fill(LayerRecurrent)
		set = true
	}
	if !set {
		return nil
	}
	return kinds
}

func kindFromString(s string) LayerKind {
	s = strings.ToLower(s)
	switch {
	case strings.Contains(s, "sliding"), strings.Contains(s, "chunk"), strings.Contains(s, "local"):
		return LayerSliding
	case strings.Contains(s, "linear"), strings.Contains(s, "mamba"), strings.Contains(s, "ssm"),
		strings.Contains(s, "recurrent"), strings.Contains(s, "rwkv"), strings.Contains(s, "delta"), strings.Contains(s, "conv"):
		return LayerRecurrent
	case strings.Contains(s, "attention"), strings.Contains(s, "attn"), strings.Contains(s, "full"), strings.Contains(s, "global"):
		return LayerFull
	}
	return LayerNone
}

func recurrentStateFromConfig(c cfg, a *Arch) int64 {
	// Gated DeltaNet / linear attention (Qwen3-Next, Kimi Linear...).
	if vh := c.int("linear_num_value_heads"); vh > 0 {
		kd := c.int("linear_key_head_dim")
		vd := c.int("linear_value_head_dim")
		kh := c.int("linear_num_key_heads")
		conv := c.int("linear_conv_kernel_dim")
		state := int64(vh) * int64(kd) * int64(vd) * 4
		convState := int64(max(conv-1, 0)) * int64(2*kh*kd+vh*vd) * 4
		return state + convState
	}
	// Mamba / Mamba2.
	dState := c.int("mamba_d_state", "ssm_state_size", "state_size", "d_state")
	if dState > 0 {
		expand := c.int("mamba_expand", "expand")
		if expand == 0 {
			expand = 2
		}
		dInner := c.int("mamba_d_inner", "intermediate_size_mamba", "d_inner")
		if dInner == 0 {
			if nh, hd := c.int("mamba_num_heads", "mamba_n_heads"), c.int("mamba_head_dim", "mamba_d_head"); nh > 0 && hd > 0 {
				dInner = nh * hd
			} else {
				dInner = expand * a.Hidden
			}
		}
		dConv := c.int("mamba_d_conv", "conv_kernel", "d_conv")
		if dConv == 0 {
			dConv = 4
		}
		groups := c.int("mamba_n_groups", "n_groups")
		if groups == 0 {
			groups = 1
		}
		return int64(dInner)*int64(dState)*4 + int64(dConv-1)*int64(dInner+2*groups*dState)*4
	}
	return 0
}

// ArchFromGGUF builds Arch from GGUF metadata.
func ArchFromGGUF(f *gguf.File) *Arch {
	arch := f.String("general.architecture")
	k := func(s string) string { return arch + "." + s }
	geti := func(s string) int { v, _ := f.Int(k(s)); return int(v) }
	a := &Arch{ModelType: arch}
	a.Layers = geti("block_count")
	a.Hidden = geti("embedding_length")
	a.Heads = geti("attention.head_count")
	if hs := f.Ints(k("attention.head_count")); len(hs) > 1 {
		a.Heads = int(maxInt64(hs))
	}
	kv := f.Ints(k("attention.head_count_kv"))
	switch {
	case len(kv) == 1:
		a.KVHeads = int(kv[0])
	case len(kv) > 1:
		a.KVHeadsPer = make([]int, len(kv))
		for i, v := range kv {
			a.KVHeadsPer[i] = int(v)
		}
		a.KVHeads = int(maxInt64(kv))
	default:
		a.KVHeads = a.Heads
	}
	a.HeadDimK = geti("attention.key_length")
	a.HeadDimV = geti("attention.value_length")
	if a.HeadDimK == 0 && a.Heads > 0 {
		a.HeadDimK = a.Hidden / a.Heads
	}
	if a.HeadDimV == 0 {
		a.HeadDimV = a.HeadDimK
	}
	a.KVLoraRank = geti("attention.kv_lora_rank")
	a.QKRopeDim = geti("rope.dimension_count")
	a.MaxContext = geti("context_length")
	a.Vocab = geti("vocab_size")
	if a.Vocab == 0 {
		if ai, ok := f.Metadata["tokenizer.ggml.tokens"].(gguf.ArrayInfo); ok {
			a.Vocab = int(ai.Len)
		} else if arr, ok := f.Metadata["tokenizer.ggml.tokens"].([]any); ok {
			a.Vocab = len(arr)
		}
	}
	a.Experts = geti("expert_count")
	a.ExpertsUsed = geti("expert_used_count")
	a.DraftLayers = geti("nextn_predict_layers")
	if a.DraftLayers > 0 && a.DraftLayers < a.Layers {
		// llama.cpp counts nextn layers in block_count
		a.Layers -= a.DraftLayers
	}
	a.SharedKVLayers = geti("attention.shared_kv_layers")
	a.Window = geti("attention.sliding_window")
	if a.Window == 0 {
		a.Window = geti("attention.chunk_size") // llama4 chunked attention
	}

	n := a.Layers
	kinds := make([]LayerKind, n)
	set := false
	if pat := f.Ints(k("attention.sliding_window_pattern")); len(pat) > 1 && a.Window > 0 {
		set = true // per-layer bool array: true = SWA
		for i := 0; i < n && i < len(pat); i++ {
			if pat[i] != 0 {
				kinds[i] = LayerSliding
			}
		}
	} else if a.Window > 0 {
		p := 0
		if len(pat) == 1 {
			p = int(pat[0])
		}
		switch {
		case p > 0:
		case strings.HasPrefix(arch, "gemma2"), arch == "gpt-oss", arch == "gptoss":
			p = 2
		case strings.HasPrefix(arch, "gemma3"):
			p = 6
		case strings.HasPrefix(arch, "cohere2"), strings.HasPrefix(arch, "llama4"):
			p = 4
		}
		if p > 0 {
			set = true
			for i := range kinds {
				if (i+1)%p != 0 {
					kinds[i] = LayerSliding
				}
			}
		}
	}
	if fi := geti("full_attention_interval"); fi > 0 {
		set = true
		for i := range kinds {
			if (i+1)%fi == 0 {
				kinds[i] = LayerFull
			} else {
				kinds[i] = LayerRecurrent
			}
		}
	}
	if a.KVHeadsPer != nil {
		for i := 0; i < n && i < len(a.KVHeadsPer); i++ {
			if a.KVHeadsPer[i] == 0 {
				set = true
				kinds[i] = LayerRecurrent
			}
		}
	}
	if strings.HasPrefix(arch, "mamba") || strings.HasPrefix(arch, "rwkv") {
		set = true
		for i := range kinds {
			kinds[i] = LayerRecurrent
		}
	}
	if set {
		a.LayerKinds = kinds
	}

	// Recurrent state.
	if ds := geti("ssm.state_size"); ds > 0 {
		inner := geti("ssm.inner_size")
		conv := geti("ssm.conv_kernel")
		groups := geti("ssm.group_count")
		if groups == 0 {
			groups = 1
		}
		if geti("ssm.time_step_rank") > 0 && strings.Contains(arch, "qwen3next") {
			// Qwen3-Next stores linear attention dims under ssm.*
			vh := geti("ssm.time_step_rank")
			hd := ds
			a.RecurrentStateBytes = int64(vh)*int64(hd)*int64(hd)*4 + int64(max(conv-1, 0))*int64(inner+2*groups*ds)*4
		} else {
			a.RecurrentStateBytes = int64(inner)*int64(ds)*4 + int64(max(conv-1, 0))*int64(inner+2*groups*ds)*4
		}
	}

	// DeepSeek-V4-style compressed attention.
	for _, v := range f.Ints(k("attention.compress_ratios")) {
		a.CompressRatios = append(a.CompressRatios, int(v))
	}
	for _, v := range f.Ints(k("attention.kv_source_layers")) {
		a.KVSourceLayers = append(a.KVSourceLayers, int(v))
	}
	for _, v := range f.Ints(k("attention.indexer.source_layers")) {
		a.IndexSourceLayers = append(a.IndexSourceLayers, int(v))
	}
	a.IndexHeadDim = geti("attention.indexer.key_length")
	return a
}

func maxInt64(v []int64) int64 {
	var m int64
	for _, x := range v {
		if x > m {
			m = x
		}
	}
	return m
}

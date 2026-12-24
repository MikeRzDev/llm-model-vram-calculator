package model

import (
	"encoding/json"
	"math"
	"strings"
	"unicode"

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
	ModelType   string `json:"model_type"`
	Layers      int    `json:"layers"`       // backbone blocks
	DraftLayers int    `json:"draft_layers"` // MTP / nextn blocks
	Hidden      int    `json:"hidden"`
	Heads       int    `json:"heads"`
	KVHeads     int    `json:"kv_heads"`
	KVHeadsPer  []int  `json:"kv_heads_per_layer,omitempty"` // per-layer KV heads when they vary
	HeadDimK    int    `json:"head_dim_k"`
	HeadDimV    int    `json:"head_dim_v"`
	HeadDimKSWA int    `json:"head_dim_k_swa,omitempty"` // sliding-window layers, when they differ (Gemma 4)
	HeadDimVSWA int    `json:"head_dim_v_swa,omitempty"`
	KVLoraRank  int    `json:"kv_lora_rank,omitempty"` // MLA latent rank
	QKRopeDim   int    `json:"qk_rope_dim,omitempty"`
	// KOnly: the engine caches keys only (llama.cpp's MLA layout: one head
	// of rank + rope elements per token, values rebuilt from it).
	KOnly      bool        `json:"k_only,omitempty"`
	Window     int         `json:"sliding_window,omitempty"`
	LayerKinds []LayerKind `json:"layer_kinds,omitempty"` // nil = all full attention
	MaxContext int         `json:"max_context"`
	// YaRN is the context extension the model card documents beyond
	// MaxContext (nil when it documents none).
	YaRN *YaRN `json:"yarn,omitempty"`
	// RopeTheta is the RoPE base frequency of a config.json, which the YaRN
	// settings for vLLM have to repeat.
	RopeTheta      float64 `json:"rope_theta,omitempty"`
	Vocab          int     `json:"vocab"`
	Experts        int     `json:"experts,omitempty"`
	ExpertsUsed    int     `json:"experts_used,omitempty"`
	SharedKVLayers int     `json:"shared_kv_layers,omitempty"` // trailing layers reusing earlier KV (Gemma 3n)

	// Sizes that drive the compute buffer.
	FFN          int `json:"ffn,omitempty"`            // feed-forward width (the largest layer's)
	ExpertFFN    int `json:"expert_ffn,omitempty"`     // feed-forward width of one routed expert
	PerLayerEmbd int `json:"per_layer_embd,omitempty"` // per-layer input embedding width (Gemma 3n / 4)

	// Recurrent-state sizing (bytes per sequence per recurrent layer, f32).
	RecurrentStateBytes int64 `json:"recurrent_state_bytes,omitempty"`
	// StateEveryLayer: every layer keeps recurrent state next to its
	// attention cache (Falcon-H1).
	StateEveryLayer bool `json:"state_every_layer,omitempty"`
	// NoCache: encoder / diffusion architectures keep no cache between calls.
	NoCache bool `json:"no_cache,omitempty"`

	// DeepSeek-V4-style compressed sparse attention.
	CompressRatios    []int `json:"compress_ratios,omitempty"`
	KVSourceLayers    []int `json:"kv_source_layers,omitempty"`
	IndexSourceLayers []int `json:"index_source_layers,omitempty"`
	IndexHeadDim      int   `json:"index_head_dim,omitempty"`
	// DSV4: sized by the DeepSeek V4 / V4.1 cache, not the generic one.
	DSV4 bool `json:"dsv4,omitempty"`

	// Sparse-attention indexer caches (GLM 5, DeepSeek V3.2, Mistral Large 4,
	// MiniMax M3, Kimi K3.1...): the layers in IndexerLayers keep
	// IndexerElems extra elements per token next to their KV.
	IndexerElems  int    `json:"indexer_elems,omitempty"`
	IndexerLayers []bool `json:"indexer_layers,omitempty"`

	// Quantization hints from config.json.
	PackedFP4  bool     `json:"-"`
	PackedBits int      `json:"-"`
	Notes      []string `json:"notes,omitempty"`
}

// maxLayers is the most blocks a file is believed to have (llama.cpp stops
// at 512). Per-layer tables are sized from this number.
const maxLayers = 4096

// layerCount is n, or 0 (unknown) when no model has that many layers.
func layerCount(n int) int {
	if n < 0 || n > maxLayers {
		return 0
	}
	return n
}

// printable drops control characters from a name that is shown.
func printable(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, s)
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
	if math.Abs(v) > 1<<53 {
		return 0 // not a count; converting it would give a different number per platform
	}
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
	a := &Arch{ModelType: printable(c.str("model_type"))}
	a.Layers = layerCount(c.int("num_hidden_layers", "n_layer", "num_layers", "n_layers"))
	a.Hidden = c.int("hidden_size", "n_embd", "d_model", "dim", "model_dim")
	a.Heads = c.int("num_attention_heads", "n_head", "n_heads", "num_heads")
	a.KVHeads = c.int("num_key_value_heads", "num_kv_heads", "n_kv_heads", "multi_query_group_num", "n_head_kv")
	a.HeadDimK = c.int("head_dim", "attention_head_dim", "kv_channels")
	a.MaxContext = c.int("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "max_sequence_length", "n_ctx", "model_max_length")
	if strings.HasPrefix(a.ModelType, "gemma3") && !strings.HasPrefix(a.ModelType, "gemma3n") {
		// Gemma 3 configs leave out what equals the library defaults.
		if a.Heads == 0 {
			a.Heads = 8
		}
		if a.KVHeads == 0 {
			a.KVHeads = 4
		}
		if a.HeadDimK == 0 {
			a.HeadDimK = 256
		}
		if a.MaxContext == 0 {
			a.MaxContext = 131072
		}
		if c.int("vocab_size") == 0 {
			a.Vocab = 262208
		}
	}
	if a.KVHeads == 0 {
		if mq, _ := c.num("multi_query"); mq == 1 {
			a.KVHeads = 1
		} else {
			a.KVHeads = a.Heads
		}
	}
	if a.HeadDimK == 0 && a.Heads > 0 {
		a.HeadDimK = a.Hidden / a.Heads
	}
	a.HeadDimV = a.HeadDimK
	if v := c.int("v_head_dim"); v > 0 {
		a.HeadDimV = v
	}
	a.KVLoraRank = c.int("kv_lora_rank")
	a.QKRopeDim = c.int("qk_rope_head_dim")
	if a.KVLoraRank > 0 && (a.ModelType == "minicpm3" || a.ModelType == "plm") {
		// These use the MLA projections but engines cache plain per-head
		// keys (nope + rope wide) and values.
		a.KVLoraRank = 0
		a.HeadDimK = c.int("qk_nope_head_dim") + a.QKRopeDim
		if a.ModelType == "minicpm3" && a.Heads > 0 {
			a.HeadDimV = a.Hidden / a.Heads // llama.cpp's conversion writes no value length
		}
	}
	if a.MaxContext == 0 {
		if rs := c.obj("rope_scaling"); rs != nil {
			a.MaxContext = rs.int("original_max_position_embeddings")
		}
	}
	for _, o := range []cfg{c, c.obj("rope_parameters"), c.obj("rope_scaling")} {
		if v, ok := o.num("rope_theta"); ok && a.RopeTheta == 0 {
			a.RopeTheta = v
		}
	}
	if v := c.int("vocab_size", "padded_vocab_size"); v > 0 {
		a.Vocab = v
	}
	a.Experts = c.int("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts", "n_experts")
	a.ExpertsUsed = c.int("num_experts_per_tok", "moe_top_k", "num_experts_per_token", "n_activated_experts", "moe_k")
	a.DraftLayers = c.int("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", "n_mtp_layers")
	a.SharedKVLayers = c.int("num_kv_shared_layers")
	a.FFN = c.int("intermediate_size", "ffn_dim", "n_inner", "d_ff", "ffn_hidden_size", "inner_dim")
	a.ExpertFFN = c.int("moe_intermediate_size", "expert_intermediate_size")
	a.PerLayerEmbd = c.int("hidden_size_per_layer_input")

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

	// Gemma 4: head_dim and num_key_value_heads describe the sliding-window
	// layers; the full-attention layers have their own.
	if g := c.int("global_head_dim"); g > 0 {
		a.HeadDimKSWA, a.HeadDimVSWA = a.HeadDimK, a.HeadDimV
		a.HeadDimK, a.HeadDimV = g, g
	}
	if gk := c.int("num_global_key_value_heads"); gk > 0 && gk != a.KVHeads && a.LayerKinds != nil {
		a.KVHeadsPer = make([]int, a.Layers)
		for i, kind := range a.LayerKinds {
			a.KVHeadsPer[i] = gk
			if kind == LayerSliding {
				a.KVHeadsPer[i] = a.KVHeads
			}
		}
		a.KVHeads = max(a.KVHeads, gk)
	}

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
	a.DSV4 = len(a.CompressRatios) > 0 && strings.Contains(strings.ToLower(a.ModelType), "deepseek")

	// Recurrent state.
	a.RecurrentStateBytes = recurrentStateFromConfig(c, a)

	// Quantization hints for parameter counting.
	if q := cfg(top).obj("quantization_config"); q != nil {
		method := strings.ToLower(q.str("quant_method"))
		ed := strings.ToLower(q.str("expert_dtype", "weight_dtype"))
		if ed == "fp4" || method == "mxfp4" || method == "nvfp4" || method == "fp4" {
			a.PackedFP4 = true
		}
		if v, _ := q.num("load_in_4bit"); v == 1 {
			a.PackedFP4 = true // bitsandbytes 4-bit: two weights per stored byte as well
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
	} else if idx := c.ints("full_attn_idxs"); len(idx) > 0 {
		set = true // LFM2: listed layers attend, the rest are short convolutions
		fill(LayerRecurrent)
		for _, i := range idx {
			if i >= 0 && i < n {
				kinds[i] = LayerFull
			}
		}
	} else if la := c.obj("linear_attn_config"); la != nil && len(la.ints("full_attn_layers")) > 0 {
		set = true // Kimi-Linear: 1-based list of full-attention layers, the rest are KDA
		fill(LayerRecurrent)
		for _, i := range la.ints("full_attn_layers") {
			if i >= 1 && i <= n {
				kinds[i-1] = LayerFull
			}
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
	// LFM2 short convolutions: hidden x (cache length - 1).
	if l := c.int("conv_L_cache"); l > 1 {
		return int64(a.Hidden) * int64(l-1) * 4
	}
	// Kimi delta attention: head_dim^2 per head, plus three conv histories.
	if la := c.obj("linear_attn_config"); la != nil && la.int("head_dim") > 0 {
		hd, heads := int64(la.int("head_dim")), int64(a.Heads)
		if h := la.int("num_heads"); h > 0 {
			heads = int64(h)
		}
		taps := int64(3)
		if k := la.int("short_conv_kernel_size"); k > 0 {
			taps = int64(k - 1)
		}
		return (hd*hd*heads + 3*taps*heads*hd) * 4
	}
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

// swaDefault is what llama.cpp assumes about sliding-window layers for an
// architecture whose file has no per-layer sliding_window_pattern array
// (load_swa_pattern in src/models/*.cpp).
type swaDefault struct {
	pattern    int  // period: one full layer per period
	fullFirst  bool // the full layer leads the period (il % p == 0), not ends it
	window     int  // window when the file has none, or always with force
	force      bool // window is fixed whatever the file says
	needKey    bool // sliding only when the file has sliding_window > 0
	onlyLayers int  // applies only to the model size with this many layers
}

var swaDefaults = map[string]swaDefault{
	"gemma2":       {pattern: 2, window: 4096},
	"gemma3":       {pattern: 6, needKey: true},
	"gemma3n":      {pattern: 5},
	"gpt-oss":      {pattern: 2},
	"cohere2":      {pattern: 4},
	"cohere2moe":   {pattern: 4, fullFirst: true},
	"afmoe":        {pattern: 4, needKey: true},
	"laguna":       {pattern: 4, fullFirst: true, needKey: true},
	"limite":       {pattern: 4},
	"mellum":       {pattern: 4, needKey: true},
	"muse-glimmer": {pattern: 4},
	"exaone4":      {pattern: 4, window: 4096, onlyLayers: 64},
	"exaone-moe":   {pattern: 4, window: 128},
	"olmo2":        {pattern: 4, needKey: true},
	"plamo3":       {pattern: 8, needKey: true},
	"ricursive":    {pattern: 5},
	"smallthinker": {pattern: 4, fullFirst: true, window: 4096, force: true, needKey: true},
	"llama4":       {pattern: 4, window: 8192, force: true}, // chunked attention
}

// ArchFromGGUF builds Arch from GGUF metadata.
func ArchFromGGUF(f *gguf.File) *Arch {
	arch := f.String("general.architecture")
	k := func(s string) string { return arch + "." + s }
	geti := func(s string) int { v, _ := f.Int(k(s)); return int(v) }
	a := &Arch{ModelType: printable(arch)}
	a.Layers = layerCount(geti("block_count"))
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
	if a.Heads > 0 { // llama.cpp defaults both to n_embd / n_head
		if a.HeadDimK == 0 {
			a.HeadDimK = a.Hidden / a.Heads
		}
		if a.HeadDimV == 0 {
			a.HeadDimV = a.Hidden / a.Heads
		}
	}
	a.HeadDimKSWA = geti("attention.key_length_swa")
	a.HeadDimVSWA = geti("attention.value_length_swa")
	a.FFN = int(maxInt64(f.Ints(k("feed_forward_length")))) // per-layer array in Gemma 3n / 4
	a.ExpertFFN = geti("expert_feed_forward_length")
	a.PerLayerEmbd = geti("embedding_length_per_layer_input")
	// llama.cpp uses its MLA cache (keys only) when the file carries both
	// *_mla lengths. Older DeepSeek V2/V3 conversions, MiniCPM3 and PLM have
	// kv_lora_rank without them and get a plain per-head K and V cache.
	if geti("attention.key_length_mla") > 0 && geti("attention.value_length_mla") > 0 {
		a.KOnly = true
		a.KVLoraRank = geti("attention.kv_lora_rank")
	}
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
	n := a.Layers
	kinds := make([]LayerKind, n)
	set := false

	// Recurrent (linear attention / state-space) layers.
	ffn := f.Ints(k("feed_forward_length"))
	nemotron := strings.HasPrefix(arch, "nemotron_h")
	if rl := f.Ints(k("attention.recurrent_layers")); len(rl) > 1 {
		set = true
		for i := 0; i < n && i < len(rl); i++ {
			if rl[i] != 0 {
				kinds[i] = LayerRecurrent
			}
		}
	} else {
		fi := geti("full_attention_interval")
		if fi == 0 && (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe") {
			fi = 4 // llama.cpp's default for files without the key
		}
		if fi > 0 {
			set = true
			for i := range kinds {
				if (i+1)%fi != 0 {
					kinds[i] = LayerRecurrent
				}
			}
		}
	}
	if a.KVHeadsPer != nil {
		for i := 0; i < n && i < len(a.KVHeadsPer); i++ {
			if a.KVHeadsPer[i] != 0 {
				continue
			}
			set = true
			kinds[i] = LayerRecurrent
			// Nemotron-H: a block with a feed-forward width is an MLP, not a
			// state-space layer.
			if nemotron && len(ffn) > i && ffn[i] != 0 {
				kinds[i] = LayerNone
			}
		}
	}
	if nemotron && len(ffn) > 1 {
		for i := 0; i < n && i < len(ffn); i++ {
			if ffn[i] != 0 && kinds[i] == LayerFull {
				set = true
				kinds[i] = LayerNone // attention blocks have no feed-forward width either
			}
		}
	}
	if strings.HasPrefix(arch, "mamba") || strings.HasPrefix(arch, "rwkv") || arch == "arwkv7" {
		set = true
		for i := range kinds {
			kinds[i] = LayerRecurrent
		}
	}

	// Sliding-window layers.
	win, hasWin := f.Int(k("attention.sliding_window"))
	a.Window = int(win)
	if arch == "phi3" {
		a.Window = 0 // llama.cpp disables the window for Phi even when the key is there
	}
	def, known := swaDefaults[arch]
	switch {
	case !known:
	case def.onlyLayers > 0 && n != def.onlyLayers:
		known, a.Window = false, 0
	case def.needKey && a.Window <= 0:
		known = false
	case arch == "llama4" && hasWin && win == 0:
		known = false // chunked attention switched off
	case def.window > 0 && (def.force || a.Window == 0):
		a.Window = def.window
	}
	pat := f.Ints(k("attention.sliding_window_pattern"))
	switch {
	case a.Window <= 0:
	case len(pat) > 1: // per-layer bool array: true = sliding
		set = true
		for i := 0; i < n && i < len(pat); i++ {
			if pat[i] != 0 && kinds[i] == LayerFull {
				kinds[i] = LayerSliding
			}
		}
	case arch == "lfm2": // every attention layer slides
		set = true
		for i := range kinds {
			if kinds[i] == LayerFull {
				kinds[i] = LayerSliding
			}
		}
	case len(pat) == 1 || known:
		period := def.pattern
		if len(pat) == 1 {
			period = int(pat[0]) // 0 = every layer slides
		}
		set = true
		for i := range kinds {
			sliding := period == 0 || i%period < period-1
			if def.fullFirst {
				sliding = period == 0 || i%period != 0
			}
			if sliding && kinds[i] == LayerFull {
				kinds[i] = LayerSliding
			}
		}
	}
	a.StateEveryLayer = arch == "falcon-h1"
	a.NoCache = noCacheArch[arch] ||
		(arch == "lfm3" || arch == "lfm2" && geti("decision.block_count") > 0) && !ggufBool(f, k("attention.causal"), true)
	a.DSV4 = arch == "deepseek4" || arch == "deepseek41"

	// Indexer caches are decided on the layers that attend, before layers
	// that share another layer's KV lose their own cache.
	a.IndexerElems, a.IndexerLayers = indexerCaches(arch, f, a, kinds)
	if m := f.Ints(k("attention.kv_source_map")); len(m) > 1 {
		for i := 0; i < n && i < len(m); i++ {
			if int(m[i]) != i && kinds[i] != LayerRecurrent {
				set = true
				kinds[i] = LayerNone // reads the cache of layer m[i]
			}
		}
	}
	if set {
		a.LayerKinds = kinds
	}

	a.RecurrentStateBytes = recurrentStateGGUF(geti, a)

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

// noCacheArch are the encoder, diffusion and codec architectures for which
// llama.cpp creates no memory at all (llama-model.cpp, create_memory).
var noCacheArch = map[string]bool{
	"bert": true, "jina-bert-v2": true, "jina-bert-v3": true, "nomic-bert": true, "nomic-bert-moe": true,
	"neo-bert": true, "eurobert": true, "wavtokenizer-dec": true, "modern-bert": true, "gemma-embedding": true,
	"gemma-embedding2": true, "dream": true, "llada": true, "llada-moe": true, "rnd1": true, "clef": true,
	"kokoro": true, "tiny-voca": true,
}

func ggufBool(f *gguf.File, key string, def bool) bool {
	switch v := f.Metadata[key].(type) {
	case bool:
		return v
	case int64:
		return v != 0
	}
	return def
}

// indexerCaches returns, for the architectures with a sparse-attention
// indexer, the elements each indexer layer caches per token and which trunk
// layers own one (llama-kv-cache-dsa.cpp, -msa.cpp, llama-memory-hybrid-idx.cpp
// and the per-architecture defaults in src/models). DeepSeek V4 keeps its
// indexer keys in its own caches and is not handled here.
func indexerCaches(arch string, f *gguf.File, a *Arch, kinds []LayerKind) (int, []bool) {
	k := func(s string) string { return arch + "." + s }
	geti := func(s string) int { v, _ := f.Int(k(s)); return int(v) }
	idx := geti("attention.indexer.key_length")
	n := len(kinds)
	if idx == 0 || n == 0 || arch == "deepseek4" || arch == "deepseek41" {
		return 0, nil
	}
	types := f.Ints(k("attention.indexer.types"))
	hasTypes := len(types) > 1
	typed := func(i int) bool { return hasTypes && i < len(types) && types[i] != 0 }
	attends := func(i int) bool { return kinds[i] == LayerFull || kinds[i] == LayerSliding }
	elems := idx
	var owns func(i int) bool
	switch arch {
	case "glm5-next": // key | gate | pooled key
		if geti("attention.indexer.kpool") > 0 {
			elems = 3 * idx
		}
		owns = func(i int) bool { return attends(i) && (!hasTypes || typed(i)) }
	case "kimi-k31":
		owns = func(i int) bool { return attends(i) && (!hasTypes || typed(i)) }
	case "qwen4exp": // raw key | pooled key when it compresses
		for _, r := range f.Ints(k("attention.compress_ratios")) {
			if r != 0 {
				elems = 2 * idx
				break
			}
		}
		owns = attends
	case "glm-dsa":
		long := geti("context_length") >= 1<<20 // GLM 5.2: layers 0, 1, then every 4th
		owns = func(i int) bool {
			switch {
			case hasTypes:
				return typed(i)
			case long:
				return i < 2 || (i-2)%4 == 0
			}
			return true
		}
	case "deepseek32":
		owns = func(int) bool { return true }
	case "mistral-large4":
		owns = func(i int) bool { return !hasTypes || typed(i) }
	case "hy_v4", "dots3note":
		owns = typed
	case "hy_v4_flash": // value | gate, pooled in the graph; sliding layers have none
		elems = 2 * idx
		owns = func(i int) bool { return typed(i) && kinds[i] != LayerSliding }
	case "minimax-m3": // a K and V cache of one head: index key + value length
		elems = idx + a.HeadDimV
		lead := geti("leading_dense_block_count")
		owns = func(i int) bool {
			if hasTypes {
				return typed(i)
			}
			return i >= lead
		}
	default:
		a.Notes = append(a.Notes, "this architecture has an attention indexer whose key cache is not modelled")
		return 0, nil
	}
	layers := make([]bool, n)
	any := false
	for i := range layers {
		layers[i] = owns(i)
		any = any || layers[i]
	}
	if !any {
		return 0, nil
	}
	return elems, layers
}

// recurrentStateGGUF is the state one recurrent layer keeps per sequence, in
// bytes (f32): llama.cpp's n_embd_r + n_embd_s (llama-hparams.cpp).
func recurrentStateGGUF(geti func(string) int, a *Arch) int64 {
	conv, inner, state := geti("ssm.conv_kernel"), geti("ssm.inner_size"), geti("ssm.state_size")
	var r, s int64
	switch {
	case geti("wkv.head_size") > 0: // RWKV: token-shift rows + wkv state
		shift := geti("token_shift_count")
		if shift == 0 {
			shift = 2
		}
		r = int64(shift) * int64(a.Hidden)
		s = int64(a.Hidden) * int64(geti("wkv.head_size"))
	case geti("shortconv.l_cache") > 0: // LFM2 short convolutions
		r = int64(a.Hidden) * int64(geti("shortconv.l_cache")-1)
		s = int64(state) * int64(inner)
	case geti("kda.head_dim") > 0: // Kimi delta attention
		hd := int64(geti("kda.head_dim"))
		taps := int64(3)
		if conv > 0 {
			taps = int64(conv - 1)
		}
		r = 3 * taps * int64(a.Heads) * hd
		s = hd * hd * int64(a.Heads)
	default: // Mamba, Mamba2, gated delta net (Qwen3-Next)
		r = int64(max(conv-1, 0)) * int64(inner+2*geti("ssm.group_count")*state)
		s = int64(state) * int64(inner)
	}
	return (r + s) * 4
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

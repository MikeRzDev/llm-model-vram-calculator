package model

import (
	"testing"

	"vramcalc/internal/gguf"
)

func TestClassify(t *testing.T) {
	cases := []struct {
		name     string
		backbone int
		want     Group
	}{
		// DeepSeek-V4.1 reference naming
		{"layers.1.engram.embed.weight", 40, GroupLookup},
		{"layers.1.engram.embed.scale", 40, GroupLookup},
		{"layers.1.engram.wkv.weight", 40, GroupDense},
		{"layers.3.ffn.experts.17.w1.weight", 40, GroupExperts},
		{"layers.3.ffn.shared_experts.w1.weight", 40, GroupDense},
		{"layers.3.ffn.gate.weight", 40, GroupDense},
		{"layers.3.attn.wq_a.weight", 40, GroupDense},
		{"embed.weight", 40, GroupEmbed},
		{"head.weight", 40, GroupOutput},
		{"mtp.0.ffn.experts.1.w2.weight", 40, GroupDraft},
		{"vision.blocks.0.attn.wqkv.weight", 40, GroupVision},
		{"aligner.w1.weight", 40, GroupVision},
		// GGUF naming
		{"per_layer_token_embd.weight", 40, GroupLookup},
		{"blk.5.ffn_gate_exps.weight", 40, GroupExperts},
		{"blk.5.ffn_gate_shexp.weight", 40, GroupDense},
		{"blk.5.ffn_gate_inp.weight", 40, GroupDense},
		{"blk.5.attn_v.weight", 40, GroupDense},
		{"token_embd.weight", 40, GroupEmbed},
		{"output.weight", 40, GroupOutput},
		{"output_norm.weight", 40, GroupDense},
		{"blk.61.nextn.eh_proj.weight", 61, GroupDraft},
		{"v.blk.0.attn_q.weight", 0, GroupVision},
		{"mm.0.weight", 0, GroupVision},
		// HF transformers naming
		{"model.embed_tokens.weight", 32, GroupEmbed},
		{"lm_head.weight", 32, GroupOutput},
		{"model.layers.0.self_attn.v_proj.weight", 32, GroupDense},
		{"model.layers.0.block_sparse_moe.experts.3.w1.weight", 32, GroupExperts},
		{"model.layers.0.mlp.experts.gate_up_proj_blocks", 24, GroupExperts},
		{"model.layers.0.mlp.shared_expert.up_proj.weight", 48, GroupDense},
		{"model.layers.61.eh_proj.weight", 61, GroupDraft},
		{"model.layers.61.mlp.experts.3.up_proj.weight", 61, GroupDraft},
		{"model.vision_tower.blocks.0.attn.qkv.weight", 0, GroupVision},
		{"model.language_model.layers.0.self_attn.q_proj.weight", 62, GroupDense},
		{"model.language_model.embed_tokens.weight", 62, GroupEmbed},
		{"model.language_model.embed_tokens_per_layer.weight", 30, GroupLookup},
		{"block.0.mlp.mlp1_weight.blocks", 24, GroupExperts},
	}
	for _, c := range cases {
		if got := Classify(c.name, c.backbone); got != c.want {
			t.Errorf("Classify(%q) = %v, want %v", c.name, got, c.want)
		}
	}
}

func TestBuilderPackedAndAux(t *testing.T) {
	b := NewBuilder(2)
	b.PackedFP4 = true
	b.Add("layers.0.ffn.experts.0.w1.weight", "I8", 1000, 1000) // FP4 packed -> 2000 params
	b.Add("layers.0.ffn.experts.0.w1.scale", "F8_E8M0", 64, 64) // aux: bytes only
	b.Add("layers.1.attn.wq_a.weight", "F8_E4M3", 500, 500)
	w := b.W
	if w.Groups[GroupExperts].Params != 2000 || w.Groups[GroupExperts].Bytes != 1064 {
		t.Errorf("experts = %+v", w.Groups[GroupExperts])
	}
	if len(w.Layers) != 2 || w.Layers[0].Experts.Bytes != 1064 || w.Layers[1].Dense.Bytes != 500 {
		t.Errorf("layers = %+v", w.Layers)
	}
	q := w.Requantize(4, 4, 4)
	if q.Groups[GroupExperts].Bytes != 1000 || q.Layers[1].Dense.Bytes != 250 {
		t.Errorf("requantized = %+v / %+v", q.Groups[GroupExperts], q.Layers[1])
	}
}

func TestArchFromConfigDeepSeekV41(t *testing.T) {
	cfg := []byte(`{"model_type":"deepseek_v41","quantization_config":{"quant_method":"fp8","expert_dtype":"fp4"},
	"text_config":{"model_type":"deepseek_v41_text","vocab_size":129280,"hidden_size":5120,"num_hidden_layers":40,
	"num_attention_heads":64,"num_key_value_heads":1,"head_dim":512,"qk_rope_head_dim":64,"max_position_embeddings":1048576,
	"n_routed_experts":384,"num_experts_per_tok":6,"sliding_window":128,
	"compress_ratios":[0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
	"kv_source_layer_ids":[2,8,14,20],"index_source_layer_ids":[2,8,14,20,24,28,32,36],"index_head_dim":128,
	"num_nextn_predict_layers":3}}`)
	a, err := ArchFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.Layers != 40 || a.KVHeads != 1 || a.HeadDimK != 512 || a.Window != 128 || a.DraftLayers != 3 {
		t.Errorf("arch = %+v", a)
	}
	if len(a.CompressRatios) != 43 || len(a.KVSourceLayers) != 4 || a.IndexHeadDim != 128 || !a.PackedFP4 {
		t.Errorf("v4 fields = %+v", a)
	}
	if a.MaxContext != 1048576 || a.Experts != 384 || a.ExpertsUsed != 6 {
		t.Errorf("ctx/experts = %+v", a)
	}
}

func TestArchLayerKinds(t *testing.T) {
	gemma3, _ := ArchFromConfig([]byte(`{"model_type":"gemma3_text","num_hidden_layers":12,"num_attention_heads":8,
		"num_key_value_heads":4,"head_dim":128,"hidden_size":1024,"sliding_window":1024}`))
	full := 0
	for _, k := range gemma3.LayerKinds {
		if k == LayerFull {
			full++
		}
	}
	if full != 2 {
		t.Errorf("gemma3 12 layers pattern 6: %d full layers, want 2", full)
	}
	qnext, _ := ArchFromConfig([]byte(`{"model_type":"qwen3_next","num_hidden_layers":48,"num_attention_heads":16,
		"num_key_value_heads":2,"head_dim":256,"hidden_size":2048,"full_attention_interval":4,
		"linear_num_value_heads":32,"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4}`))
	rec := 0
	for _, k := range qnext.LayerKinds {
		if k == LayerRecurrent {
			rec++
		}
	}
	if rec != 36 || qnext.RecurrentStateBytes == 0 {
		t.Errorf("qwen3-next: %d recurrent layers, state %d", rec, qnext.RecurrentStateBytes)
	}
	qwen2, _ := ArchFromConfig([]byte(`{"model_type":"qwen2","num_hidden_layers":4,"num_attention_heads":8,
		"num_key_value_heads":8,"hidden_size":512,"sliding_window":4096,"use_sliding_window":false}`))
	if qwen2.Window != 0 || qwen2.LayerKinds != nil {
		t.Errorf("qwen2 with use_sliding_window=false: %+v", qwen2)
	}
}

// ggufFile builds a GGUF header with the given metadata for arch.
func ggufFile(arch string, kv map[string]any) *gguf.File {
	md := map[string]any{"general.architecture": arch}
	for k, v := range kv {
		md[arch+"."+k] = v
	}
	return &gguf.File{Metadata: md}
}

func ints(v ...int64) []any {
	out := make([]any, len(v))
	for i, x := range v {
		out[i] = x
	}
	return out
}

func count(kinds []LayerKind, k LayerKind) int {
	n := 0
	for _, x := range kinds {
		if x == k {
			n++
		}
	}
	return n
}

func TestGGUFMLANeedsTheMLAKeys(t *testing.T) {
	// DeepSeek V3 as converted today: one head, keys only (rank + rope wide).
	mla := ArchFromGGUF(ggufFile("deepseek2", map[string]any{
		"block_count": int64(61), "embedding_length": int64(7168), "attention.head_count": int64(128),
		"attention.head_count_kv": int64(1), "attention.key_length": int64(576), "attention.value_length": int64(512),
		"attention.key_length_mla": int64(192), "attention.value_length_mla": int64(128), "attention.kv_lora_rank": int64(512),
	}))
	if !mla.KOnly || mla.KVHeads != 1 || mla.HeadDimK != 576 {
		t.Errorf("MLA file: %+v", mla)
	}
	// Older conversions (DeepSeek-R1, V3-0324) have the rank but a plain
	// 128-head cache of 192 + 128 elements.
	legacy := ArchFromGGUF(ggufFile("deepseek2", map[string]any{
		"block_count": int64(61), "embedding_length": int64(7168), "attention.head_count": int64(128),
		"attention.head_count_kv": int64(128), "attention.key_length": int64(192), "attention.value_length": int64(128),
		"attention.kv_lora_rank": int64(512), "rope.dimension_count": int64(64),
	}))
	if legacy.KOnly || legacy.KVLoraRank != 0 || legacy.KVHeads != 128 || legacy.HeadDimK != 192 || legacy.HeadDimV != 128 {
		t.Errorf("legacy file: %+v", legacy)
	}
	// MiniCPM3 writes no value length: llama.cpp defaults it to hidden / heads.
	mc := ArchFromGGUF(ggufFile("minicpm3", map[string]any{
		"block_count": int64(62), "embedding_length": int64(2560), "attention.head_count": int64(40),
		"attention.head_count_kv": int64(40), "attention.key_length": int64(96), "attention.kv_lora_rank": int64(256),
	}))
	if mc.KOnly || mc.HeadDimK != 96 || mc.HeadDimV != 64 {
		t.Errorf("minicpm3: %+v", mc)
	}
}

func TestGGUFLayerKindDefaults(t *testing.T) {
	// Llama 4 files carry no window: llama.cpp assumes 8192 chunks, 3 of 4 layers.
	l4 := ArchFromGGUF(ggufFile("llama4", map[string]any{"block_count": int64(48), "attention.head_count": int64(40)}))
	if l4.Window != 8192 || count(l4.LayerKinds, LayerSliding) != 36 || l4.LayerKinds[3] != LayerFull {
		t.Errorf("llama4: window %d, %d sliding", l4.Window, count(l4.LayerKinds, LayerSliding))
	}
	off := ArchFromGGUF(ggufFile("llama4", map[string]any{"block_count": int64(48), "attention.sliding_window": int64(0)}))
	if off.LayerKinds != nil {
		t.Errorf("llama4 with sliding_window 0 should be all full: %v", off.LayerKinds)
	}
	// Qwen3-Next without full_attention_interval: every 4th layer attends.
	qn := ArchFromGGUF(ggufFile("qwen3next", map[string]any{"block_count": int64(48), "attention.head_count": int64(16)}))
	if count(qn.LayerKinds, LayerRecurrent) != 36 || qn.LayerKinds[3] != LayerFull {
		t.Errorf("qwen3next default: %d recurrent", count(qn.LayerKinds, LayerRecurrent))
	}
	// attention.recurrent_layers wins when present.
	rl := ArchFromGGUF(ggufFile("qwen35", map[string]any{"block_count": int64(4), "attention.recurrent_layers": []any{true, false, true, true}}))
	if count(rl.LayerKinds, LayerRecurrent) != 3 || rl.LayerKinds[1] != LayerFull {
		t.Errorf("recurrent_layers: %v", rl.LayerKinds)
	}
	// Laguna: the full layer leads each period of 4.
	lg := ArchFromGGUF(ggufFile("laguna", map[string]any{"block_count": int64(8), "attention.sliding_window": int64(2048)}))
	if lg.LayerKinds[0] != LayerFull || lg.LayerKinds[1] != LayerSliding || lg.LayerKinds[4] != LayerFull || count(lg.LayerKinds, LayerSliding) != 6 {
		t.Errorf("laguna: %v", lg.LayerKinds)
	}
	// Gemma 3n defaults to a period of 5, Gemma 3 to 6.
	g3n := ArchFromGGUF(ggufFile("gemma3n", map[string]any{"block_count": int64(30), "attention.sliding_window": int64(512)}))
	g3 := ArchFromGGUF(ggufFile("gemma3", map[string]any{"block_count": int64(30), "attention.sliding_window": int64(1024)}))
	if count(g3n.LayerKinds, LayerFull) != 6 || count(g3.LayerKinds, LayerFull) != 5 {
		t.Errorf("gemma3n %d full, gemma3 %d full", count(g3n.LayerKinds, LayerFull), count(g3.LayerKinds, LayerFull))
	}
	// Gemma 2 files without the key use a 4096 window.
	if g2 := ArchFromGGUF(ggufFile("gemma2", map[string]any{"block_count": int64(26)})); g2.Window != 4096 || count(g2.LayerKinds, LayerSliding) != 13 {
		t.Errorf("gemma2: window %d, %d sliding", g2.Window, count(g2.LayerKinds, LayerSliding))
	}
	// Nemotron-H: zero KV heads means state-space only where the block has
	// no feed-forward width; blocks with one are MLPs.
	nh := ArchFromGGUF(ggufFile("nemotron_h", map[string]any{"block_count": int64(4),
		"attention.head_count_kv": ints(0, 0, 8, 0), "feed_forward_length": ints(0, 4096, 0, 4096)}))
	want := []LayerKind{LayerRecurrent, LayerNone, LayerFull, LayerNone}
	for i := range want {
		if nh.LayerKinds[i] != want[i] {
			t.Fatalf("nemotron_h kinds = %v, want %v", nh.LayerKinds, want)
		}
	}
	// A plain RWKV-in-attention-clothing arch is recurrent too.
	if aw := ArchFromGGUF(ggufFile("arwkv7", map[string]any{"block_count": int64(3)})); count(aw.LayerKinds, LayerRecurrent) != 3 {
		t.Errorf("arwkv7: %v", aw.LayerKinds)
	}
}

func TestGGUFRecurrentState(t *testing.T) {
	// llama.cpp: (n_embd_r + n_embd_s) f32 values per layer and sequence.
	cases := []struct {
		name string
		f    *gguf.File
		want int64
	}{
		{"mamba", ggufFile("mamba", map[string]any{"block_count": int64(2), "embedding_length": int64(768),
			"ssm.conv_kernel": int64(4), "ssm.inner_size": int64(1536), "ssm.state_size": int64(16)}), (3*1536 + 16*1536) * 4},
		{"mamba2 groups", ggufFile("granitehybrid", map[string]any{"block_count": int64(2), "embedding_length": int64(768),
			"ssm.conv_kernel": int64(4), "ssm.inner_size": int64(1536), "ssm.state_size": int64(128), "ssm.group_count": int64(1)}), (3*(1536+2*128) + 128*1536) * 4},
		{"rwkv7", ggufFile("rwkv7", map[string]any{"block_count": int64(2), "embedding_length": int64(2048), "wkv.head_size": int64(64)}), (2*2048 + 2048*64) * 4},
		{"lfm2", ggufFile("lfm2", map[string]any{"block_count": int64(2), "embedding_length": int64(1024), "shortconv.l_cache": int64(3)}), (1024 * 2) * 4},
		{"kimi kda", ggufFile("kimi-linear", map[string]any{"block_count": int64(2), "embedding_length": int64(2304), "attention.head_count": int64(32),
			"kda.head_dim": int64(128), "ssm.conv_kernel": int64(4)}), (3*3*32*128 + 128*128*32) * 4},
	}
	for _, c := range cases {
		if got := ArchFromGGUF(c.f).RecurrentStateBytes; got != c.want {
			t.Errorf("%s: %d bytes, want %d", c.name, got, c.want)
		}
	}
}

func TestConfigGemmaAndMLAVariants(t *testing.T) {
	// A Gemma 3 config that leaves the defaults out.
	g3, _ := ArchFromConfig([]byte(`{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","hidden_size":2560,
		"num_hidden_layers":34,"intermediate_size":10240,"sliding_window":1024}}`))
	if g3.Heads != 8 || g3.KVHeads != 4 || g3.HeadDimK != 256 || g3.MaxContext != 131072 {
		t.Errorf("gemma3 defaults: %+v", g3)
	}
	// Gemma 4: head_dim / num_key_value_heads are the sliding-layer values.
	g4, _ := ArchFromConfig([]byte(`{"model_type":"gemma4_text","hidden_size":1536,"num_hidden_layers":5,"num_attention_heads":8,
		"num_key_value_heads":2,"num_global_key_value_heads":1,"head_dim":256,"global_head_dim":512,"sliding_window":512,
		"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"]}`))
	if g4.HeadDimK != 512 || g4.HeadDimKSWA != 256 || len(g4.KVHeadsPer) != 5 || g4.KVHeadsPer[0] != 2 || g4.KVHeadsPer[4] != 1 {
		t.Errorf("gemma4 config: %+v", g4)
	}
	// MiniCPM3 has kv_lora_rank but a plain per-head cache.
	mc, _ := ArchFromConfig([]byte(`{"model_type":"minicpm3","hidden_size":2560,"num_hidden_layers":62,"num_attention_heads":40,
		"num_key_value_heads":40,"kv_lora_rank":256,"qk_nope_head_dim":64,"qk_rope_head_dim":32,"v_head_dim":64}`))
	if mc.KVLoraRank != 0 || mc.HeadDimK != 96 || mc.HeadDimV != 64 || mc.KVHeads != 40 {
		t.Errorf("minicpm3 config: %+v", mc)
	}
	// top_k is a sampling setting, not the number of experts in use.
	tk, _ := ArchFromConfig([]byte(`{"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"top_k":50}`))
	if tk.ExpertsUsed != 0 {
		t.Errorf("top_k read as experts in use: %d", tk.ExpertsUsed)
	}
	// LFM2 with a list of attention layers.
	lf, _ := ArchFromConfig([]byte(`{"model_type":"lfm2","hidden_size":2048,"num_hidden_layers":16,"num_attention_heads":32,
		"num_key_value_heads":8,"conv_L_cache":3,"full_attn_idxs":[2,5,8,10,12,14]}`))
	if count(lf.LayerKinds, LayerFull) != 6 || count(lf.LayerKinds, LayerRecurrent) != 10 || lf.RecurrentStateBytes != 2048*2*4 {
		t.Errorf("lfm2 config: %d full, state %d", count(lf.LayerKinds, LayerFull), lf.RecurrentStateBytes)
	}
}

func TestRequantizeFollowsTheQuantizer(t *testing.T) {
	// Llama-3.1-8B: 6.98B block parameters, 0.525B each of token embeddings
	// and output head. Real files: Q4_K_M 4.89 bits per weight overall,
	// IQ1_S 2.00, Q2_K 3.16.
	w := &Weights{}
	w.Groups[GroupDense] = Stat{Params: 6_980_000_000, Bytes: 13_960_000_000}
	w.Groups[GroupEmbed] = Stat{Params: 525_000_000, Bytes: 1_050_000_000}
	w.Groups[GroupOutput] = Stat{Params: 525_000_000, Bytes: 1_050_000_000}
	bpw := func(body, out, emb float64) float64 {
		q := w.Requantize(body, out, emb)
		return float64(q.Total().Bytes) * 8 / float64(q.Total().Params)
	}
	for _, c := range []struct {
		name           string
		body, out, emb float64
		want           float64
	}{{"Q4_K_M", 4.79, 6.5625, 4.5, 4.89}, {"IQ1_S", 1.70, 5.5, 2.625, 2.00}, {"Q2_K", 2.94, 6.5625, 2.625, 3.16}} {
		if got := bpw(c.body, c.out, c.emb); got < c.want-0.03 || got > c.want+0.03 {
			t.Errorf("%s: %.3f bits per weight overall, real files have %.2f", c.name, got, c.want)
		}
	}
	// Tied embeddings take the output head's precision; a vision tower keeps its size.
	tied := &Weights{}
	tied.Groups[GroupDense] = Stat{Params: 1000, Bytes: 2000}
	tied.Groups[GroupEmbed] = Stat{Params: 800, Bytes: 1600}
	tied.Groups[GroupVision] = Stat{Params: 400, Bytes: 1600} // stored as f32
	q := tied.Requantize(4, 8, 2)
	if q.Groups[GroupEmbed].Bytes != 800 || q.Groups[GroupVision].Bytes != 800 || q.Groups[GroupDense].Bytes != 500 {
		t.Errorf("tied / vision: %+v", q.Groups)
	}
}

func TestExpertAndLookupNames(t *testing.T) {
	for name, want := range map[string]Group{
		"blk.3.ffn_gate_exps.weight":    GroupExperts,
		"blk.3.ffn_gate_up_exps.weight": GroupExperts,
		"blk.3.ffn_up_chexps.weight":    GroupExperts, // kept in RAM by --n-cpu-moe too
		"blk.3.attn_v_exps.weight":      GroupDense,   // stays with the layer
		"blk.3.ffn_norm_exps.weight":    GroupDense,
		"blk.3.downsample.weight":       GroupDense, // not a "ple." table
		"ple.0.weight":                  GroupLookup,
	} {
		if got := Classify(name, 40); got != want {
			t.Errorf("Classify(%q) = %v, want %v", name, got, want)
		}
	}
}

// A what-if quant is a GGUF run by llama.cpp, which does not load the MTP
// layers stored in one (load_mtp is false in llama_model_default_params, and
// llama_model_base::nextn_flags then marks them TENSOR_SKIP).
func TestRequantizeLeavesMTPUnloaded(t *testing.T) {
	b := NewBuilder(1)
	b.Add("model.layers.0.self_attn.q_proj.weight", "BF16", 1000, 2000)
	b.Add("model.layers.1.self_attn.q_proj.weight", "BF16", 1000, 2000) // the MTP block
	if b.W.Unloaded != 0 || b.W.Resident() != 4000 {
		t.Fatalf("as stored: %d unloaded, %d resident", b.W.Unloaded, b.W.Resident())
	}
	q := b.W.Requantize(8, 8, 8)
	if q.Unloaded != 1000 || q.Resident() != 1000 {
		t.Errorf("requantized: %d unloaded, %d resident, want 1000 and 1000", q.Unloaded, q.Resident())
	}
}

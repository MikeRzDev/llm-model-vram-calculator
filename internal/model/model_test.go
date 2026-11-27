package model

import (
	"testing"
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
	q := w.Requantize(4)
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

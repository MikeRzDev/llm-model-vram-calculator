package model

import "testing"

// Excerpts of real model cards (Hugging Face, 2026-11-27).
func TestYaRNFromCard(t *testing.T) {
	for name, tc := range map[string]struct {
		card string
		want *YaRN
	}{
		"llama.cpp flags (Qwen/Qwen3-8B-GGUF)": {"We have validated the model's performance on context lengths of up to 131,072 tokens using the [YaRN](https://arxiv.org/abs/2309.00071) method.\n\nTo enable YARN in ``llama.cpp``:\n\n```shell\n./llama-cli ... -c 131072 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768\n```",
			&YaRN{Factor: 4, OrigContext: 32768}},
		"config.json block (unsloth/Qwen3-30B-A3B-GGUF)": {"YaRN is currently supported by several inference frameworks.\n```json\n{\n    ...,\n    \"rope_scaling\": {\n        \"rope_type\": \"yarn\",\n        \"factor\": 4.0,\n        \"original_max_position_embeddings\": 32768\n    }\n}\n```",
			&YaRN{Factor: 4, OrigContext: 32768}},
		"type key, factor first (Qwen/QwQ-32B)": {"enable YaRN:\n    ```json\n    {\n      ...,\n      \"rope_scaling\": {\n        \"factor\": 4.0,\n        \"original_max_position_embeddings\": 32768,\n        \"type\": \"yarn\"\n      }\n    }\n    ```",
			&YaRN{Factor: 4, OrigContext: 32768}},
		"vLLM one-liner": {"vllm serve ... --rope-scaling '{\"rope_type\":\"yarn\",\"factor\":2.0,\"original_max_position_embeddings\":65536}' --max-model-len 131072",
			&YaRN{Factor: 2, OrigContext: 65536}},
		"mention without a recipe (Qwen/Qwen2.5-7B-Instruct-GGUF)": {"- Note: Currently, only vLLM supports YARN for length extrapolating. If you want to process sequences up to 131,072 tokens, please refer to non-GGUF models.", nil},
		"another rope type": {"\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0, \"original_max_position_embeddings\": 8192} and nothing about yarn here", nil},
		"no YaRN at all":    {"Llama 3.1 supports a context length of 128K.", nil},
	} {
		got := YaRNFromCard([]byte(tc.card))
		if (got == nil) != (tc.want == nil) || got != nil && *got != *tc.want {
			t.Errorf("%s: got %+v, want %+v", name, got, tc.want)
		}
	}
	if c := (&YaRN{Factor: 4, OrigContext: 32768}).Context(); c != 131072 {
		t.Errorf("Context() = %d, want 131072", c)
	}
}

# vramcalc

A terminal UI and CLI that estimates how much **VRAM and system RAM** a Hugging Face LLM needs. It then checks the estimate against your hardware.

Paste a model URL. It can be a safetensors checkpoint such as
`https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash`, or a GGUF repo such as
`https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF`. vramcalc reads
only the file **headers**, using HTTP range requests, so it downloads no weights. It then shows:

- **Weights by group:** attention/dense, routed MoE experts, token embeddings, engram/PLE
  lookup tables, output head, vision encoder, MTP/draft heads. Sizes come from the real tensor sizes.
- **KV cache** at your context length, number of parallel sequences and cache type. It handles:
  - GQA/MQA
  - MLA (DeepSeek V2/V3)
  - sliding-window layers (Gemma, gpt-oss)
  - hybrid recurrent layers (Qwen3-Next, Mamba)
  - KV-shared layers
  - DeepSeek-V4 compressed sparse attention
- **Compute buffer**, a heuristic, plus GPU runtime overhead.
- **Fit on your hardware.** It auto-detects NVIDIA GPUs, Apple Silicon unified memory and RAM, and you can edit the values. The tool places each part the way llama.cpp does:
  1. embeddings and lookup tables stay in RAM;
  2. KV cache and attention go to the GPU;
  3. then experts (`--n-cpu-moe`) or whole layers (`-ngl`) are offloaded.

  It reports the largest context that fits, and suggests a `llama-server` (or `vllm`) command.

## Build

```bash
go build -o vramcalc ./cmd/vramcalc
```

Requires Go 1.23+.

## Usage

```bash
# interactive TUI
./vramcalc
./vramcalc https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF

# compare all quants of a GGUF repo (plain text)
./vramcalc unsloth/DeepSeek-V4.1-Flash-1017-GGUF --plain --ctx 128k --vram 48 --gpus 2 --ram 512

# full breakdown of one quant, as JSON
./vramcalc unsloth/DeepSeek-V4.1-Flash-1017-GGUF --quant UD-Q4_K_XL --ctx 1m --json

# a safetensors checkpoint, hypothetically re-quantized to Q4_K_M
./vramcalc Qwen/Qwen3-8B --what-if Q4_K_M --ctx 32k --kv-type q8_0 --plain
```

| Flag | Meaning |
|---|---|
| `--quant` | GGUF variant (e.g. `Q4_K_M`, `UD-Q4_K_XL`). Without it, plain/JSON output lists every variant. |
| `--ctx` | context per sequence: `8192`, `32k`, `1m` |
| `--kv-type` | KV cache type: `f16`, `bf16`, `f32`, `q8_0`, `fp8`, `q5_1`, `q5_0`, `q4_1`, `q4_0` |
| `--parallel` | concurrent sequences (llama.cpp `-np`) |
| `--vram`, `--ram`, `--gpus` | override detected hardware (GiB). `--vram 0` means CPU only. |
| `--unified` / `--discrete` | force the Apple-Silicon unified-memory model on or off |
| `--mmproj`, `--draft`, `--lookup Q6_K` | include a vision projector or draft model, or swap in an alternate engram table |
| `--what-if` | re-quantize a safetensors checkpoint hypothetically (BF16 … IQ1_S) |
| `--kv-bytes-per-token` | override the KV formula for architectures it can't model |
| `--json`, `--plain` | non-interactive output |
| `HF_TOKEN` | needed for gated or private repos |

### TUI keys

| Key | Action |
|---|---|
| `↑/↓` | select a setting |
| `←/→` | change it |
| `e` | type a value |
| `b` | new URL |
| `?` | help |
| `q` | quit |

## Accuracy notes

- **Weights are exact.** They are summed from tensor headers. For checkpoints, parameter counts account for FP4/MXFP4 packing.
- **KV cache is exact** for the standard layouts, and matches llama.cpp's
  `KV self size`: for example, Llama-3.1-8B at 128K and f16 is 16.0 GiB.
- **DeepSeek-V4/V4.1 KV follows the DeepSeek reference implementation.** Every layer keeps a 128-token window, and only the KV-source layers store compressed KV plus indexer keys. Inference engines may lay it out differently, so the result is marked approximate.
- **The compute buffer is a heuristic.** It assumes flash attention and the default `-ub 512`.
- **Engram/PLE lookup tables** are read sparsely, a few rows per token. If the model only fits without them resident, the tool says so: with mmap, llama.cpp can leave them on SSD.

## Tests

```bash
go test ./...                                  # offline unit tests
VRAMCALC_NET=1 go test ./internal/calc/ -v     # also hits huggingface.co
```

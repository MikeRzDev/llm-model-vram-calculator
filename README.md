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
- **Minimum hardware** for a config: the model, quant, context, parallel sequences, KV type and extras. This ignores the local machine. It reports:
  - the smallest GPU that runs everything on the GPU, with example setups (for instance `1× 24 GB` or `2× 16 GB`);
  - for MoE models, the smallest VRAM that keeps attention and KV on the GPU, with the experts in RAM;
  - the smallest Apple Silicon Mac;
  - the RAM needed to run on the CPU alone.
- **Speed in tokens/s** for the config: generation (at an empty and a full context) and prompt processing. It covers five reference machines, from slowest (CPU-only DDR4) to very fast (H100s), plus your own hardware. Each placement is the same one the fit check would choose, offloading included.
- **A priced machine for your country**, from a model you bring (see [Machine quotes](#machine-quotes)). It quotes two complete builds: the cheapest one that runs the config, and the cheapest one that runs it fully on GPU.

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

# minimum hardware for one config (or, without --quant, a table for every quant)
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --ctx 32k --min-specs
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
| `--min-specs` | print the minimum hardware for the config, not a fit check against this machine (JSON always has a `min_specs` field) |
| `--speed` | print the tokens/s estimate (one table, or one row per quant) |
| `--gpu-bw`, `--ram-bw` | your GPU / RAM bandwidth in GB/s for the speed estimate (default: looked up from the GPU or Apple chip name; 2-ch DDR5 for RAM) |
| `--setup` | open the TUI's model setup screen for quotes |
| `--live-prices`, `--retailers`, `--buyer`, `--proxy`, `--browser-setup` | check real prices on retailer sites with Camoufox; see [Live prices](#live-prices) |
| `--quote`, `--quote-currency` | price complete machines in a country with your own model (`--quote -` uses the saved country) |
| `--llm`, `--llm-url`, `--llm-model`, `--llm-key`, `--llm-key-env`, `--llm-timeout`, `--save-llm` | the model used for quotes, see below |
| `--json`, `--plain` | non-interactive output |
| `HF_TOKEN` | needed for gated or private repos |

### TUI keys

| Key | Action |
|---|---|
| `↑/↓` | select a setting |
| `←/→` | change it |
| `e` | type a value |
| `m` | switch the bottom panel between fit on your hardware and minimum hardware |
| `t` | switch the bottom panel to the tokens/s estimate (also shows bandwidth rows you can edit) |
| `s` | model setup for quotes: backend, endpoint, model, key, country, currency, timeout, test connection (`ctrl+s` on the URL screen) |
| `p` | quote a machine in your country (on the quote screen: `r` re-run, `n` other country) |
| `b` | new URL |
| `?` | help |
| `q` | quit |

## Speed estimate

`--speed` (or `t` in the TUI) estimates tokens/s for the current settings:

| Tier | Reference machine |
|---|---|
| slowest | desktop CPU only, 2-channel DDR4-3200 |
| slow | RTX 3060 12 GB + 2-channel DDR5-5600 |
| normal | RTX 4090 24 GB + 2-channel DDR5-5600 |
| fast | RTX PRO 6000 96 GB + 8-channel DDR5-4800 |
| very fast | H100 80 GB SXM, as many as needed to fit (up to 8) |
| yours | the hardware in the settings |

- **Generation** is memory-bandwidth bound. Each token reads the active weights plus the sequence's KV cache: bytes on the GPU ÷ GPU bandwidth, plus bytes in RAM ÷ RAM bandwidth, plus a fixed cost per token for each layer. MoE models count only the active experts. Speed is shown at an empty and at a full context, because the KV read grows with the context.
- **Prompt processing** is compute bound: 2 FLOPs per active parameter per token. Weights left in RAM are copied over PCIe for every `-ub` batch.
- Efficiency factors are calibrated against published llama.cpp numbers. For example, Qwen3-8B Q4 on an RTX 4090 comes out at about 125 tok/s. Expect about ±30%. With `-np N`, total throughput is higher than the single-sequence figure.

## Machine quotes

vramcalc computes the minimum hardware itself, then asks **your own model** to turn it into complete, priced builds for a country. The parts are CPU, motherboard, RAM, GPUs, storage, PSU, case and cooler, or a configured Mac. You get two builds:

1. **cheapest**: the lowest-cost machine that runs the config at usable speed. The model picks the tier: full GPU, MoE expert offload, Apple Silicon or CPU only.
2. **full_gpu**: the lowest-cost machine where the whole model and KV cache sit in GPU memory.

Bring any of these:

| `--llm` | What it is | Live prices |
|---|---|---|
| `openai` | any OpenAI-compatible endpoint (`/v1/chat/completions`): llama-server, Ollama, LM Studio, vLLM, OpenRouter, ... | no, uses the model's knowledge |
| `anthropic` | any Anthropic-compatible endpoint (`/v1/messages`) | no, uses the model's knowledge |
| `claude` | Claude Code headless (`claude -p`), web tools only | yes, web search |
| `codex` | Codex headless (`codex exec --search`), read-only sandbox | yes, web search |
| `grok` | Grok CLI headless (`grok --prompt-file`), tool calls that need approval denied | yes, web search |

```bash
# paste your local endpoint once; the provider is inferred from the URL
./vramcalc --llm-url http://localhost:8080/v1 --quote Mexico --save-llm
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --ctx 32k --quote -

# or a headless agent that searches current prices
./vramcalc Qwen/Qwen3-8B --ctx 32k --quote Germany --llm claude
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quote "United States" --llm codex --json
```

- `--llm-url` accepts a server root (`http://localhost:11434`), a `/v1` base, or the full chat endpoint. If you give no `--llm-model`, the first model from `/v1/models` is used.
- **API keys:** `--llm-key`, the env var named by `--llm-key-env`, or `$VRAMCALC_LLM_KEY`. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `XAI_API_KEY` are only sent to their vendor's own host, never to a pasted endpoint. Keys are never saved.
- **Setup screen:** `vramcalc --setup`, or `s` in the TUI, edits all of this. Every change saves immediately. **Test connection** lists the endpoint's models (or runs the CLI's `--version`), so it spends no tokens, and you can then pick a model with ←/→.
- **Saved defaults:** `--save-llm` writes `config.json` to your user config directory (override the path with `$VRAMCALC_CONFIG`). The TUI's `p` key uses the saved setup.
- **Headless agents** run in an empty temporary directory, so they see none of your files. Claude Code gets only WebSearch/WebFetch and no MCP servers; Codex runs in a read-only sandbox; Grok runs with `--permission-mode dontAsk`, so it cannot run shell commands or write files.
- Replies are parsed leniently: reasoning tags, code fences, and prices like `"1,299.00"` or `"1.299,50 €"` are all handled. A bad reply from an HTTP endpoint gets one repair turn. Totals are recomputed from the parts.
- Prices are model-generated estimates. Check them with the retailers before you buy.

## Live prices

With `--live-prices` (or **Live prices: on** in the setup screen), the quote uses real prices from retailer pages instead of the model's estimates. It works with any backend, including a local endpoint that cannot browse:

1. The model drafts both builds and gives a search query for each part.
2. [Camoufox](https://camoufox.com), a Firefox build made for automation, searches each part on every retailer's own site. It opens the top product pages and reads the price from the page's structured data (schema.org JSON-LD, then meta tags, then the retailer's price element).
3. The model only picks which listing matches each part. **The price, product URL and retailer always come from the page, never from the model**, so text on a web page cannot change a price. Parts without a match keep the model's estimate and are marked `≈`.

vramcalc checks for `uv` and the browser when live prices are on. If one is missing when you quote, the TUI offers **y** to install it (`uv` through Homebrew, then Camoufox), with a live progress line, and the quote starts when the install finishes. **n** quotes with model estimates this time. The CLI asks the same y/N question in a terminal. `--browser-setup` installs ahead of time.

```bash
./vramcalc --browser-setup          # once: installs Camoufox through uv (~2.4 GB)
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --quote "United States" \
    --buyer enterprise --live-prices --llm-url http://localhost:8080/v1
```

| Retailer | Segment | Notes |
|---|---|---|
| Amazon | consumer | US prices forced with Amazon's currency setting |
| Best Buy | consumer | skips the international country picker |
| Walmart | consumer | |
| Newegg | consumer | |
| eBay | marketplace | primary listing price; used items are excluded for enterprise buyers |
| CDW | enterprise | |
| B&H | enterprise | |

- **Presets:** `--retailers consumer` (Amazon, Best Buy, Walmart, Newegg, B&H), `enterprise` (CDW, B&H, Amazon, Newegg) or `all`. You can also give names (`--retailers "CDW, Walmart"`). Without `--retailers`, the preset follows `--buyer`.
- **`--buyer enterprise`:** asks for business-appropriate builds (ECC memory, workstation or server platforms, new parts with warranty, business resellers). Used, refurbished, renewed and open-box listings are dropped before matching.
- **Other shops:** add them under `custom_retailers` in the config file. Give a name, a domain, a search URL with `{q}`, a regex for product URLs, an optional CSS price selector and the store's currency.
- **Region and currency:** many shops show prices for the visitor's location. Set `--proxy http://user:pass@proxy.corp:8080` (for example your company's proxy in the buyer's country) to see local prices. Listings in another currency are left out, with a note.
- **Sites that refuse automated access** are skipped and named in the quote's notes: Insight, Connection, Newegg Business and Micro Center at the time of writing. vramcalc does not try to get around a block. For those, ask for a quote through the reseller's business portal, punchout catalog or account rep, or use a distributor's pricing API.
- **Politeness:** the lookup only reads public product pages. There are no logins, carts or form submissions, it pauses between requests, and a run is a few dozen page loads.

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

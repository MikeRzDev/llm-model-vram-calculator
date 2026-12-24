# vramcalc

A terminal UI and CLI that estimates how much **VRAM and system RAM** a Hugging Face LLM needs. It then checks the estimate against your hardware.

**Contents**

- [What it does](#what-it-does)
- [Build](#build)
- [Usage](#usage)
  - [Sample output](#sample-output)
  - [TUI keys](#tui-keys)
- [Speed estimate](#speed-estimate)
- [Machine quotes](#machine-quotes)
- [Live prices](#live-prices)
- [Accuracy notes](#accuracy-notes)
- [Code layout](#code-layout)
- [Tests](#tests)
- [License](#license)

## What it does

Paste a model URL. It can be a safetensors checkpoint such as
`https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash`, or a GGUF repo such as
`https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF`. vramcalc reads
only the file **headers**, using HTTP range requests, so it downloads no weights. It then shows:

- **Weights by group:** attention/dense, routed MoE experts, token embeddings, engram/PLE
  lookup tables, output head, vision encoder, MTP/draft heads. Sizes come from the real tensor sizes.
- **KV cache** at your context length, number of parallel sequences and cache type, laid out the way llama.cpp allocates it. It handles:
  - GQA/MQA
  - MLA (DeepSeek V2/V3, GLM), including older conversions that cache full keys and values
  - sliding-window layers (Gemma 2/3/4, gpt-oss, Llama 4), with the per-architecture defaults
  - hybrid recurrent layers and their state (Qwen3-Next / 3.5, Mamba, RWKV, LFM2, Kimi, Nemotron-H)
  - KV-shared layers
  - sparse-attention indexer caches (GLM 5, DeepSeek V3.2, Mistral Large 4, MiniMax M3, Kimi K3.1)
  - DeepSeek-V4 / V4.1 compressed sparse attention
- **Compute buffer**, a heuristic fitted to llama-server logs, plus GPU runtime overhead.
- **Fit on your hardware.** It auto-detects NVIDIA GPUs, Apple Silicon unified memory (it asks Metal for the real GPU limit) and RAM, and you can edit the values. The tool places each part the way llama.cpp does:
  1. embeddings and lookup tables stay in RAM; lookup tables over 4 GiB are read from disk on demand and take none;
  2. KV cache and attention go to the GPU;
  3. then experts (`--n-cpu-moe`) or whole layers (`-ngl`, which counts the output head as a layer) are offloaded.

  A safetensors checkpoint run as stored is placed the way vLLM loads it: everything on the GPU.

  It reports the largest context that fits, how many parallel users of that context fit (fully on the GPU, and with offload), the expected tokens/s on your hardware, and suggests a `llama-server` (or `vllm`) command.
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
./vramcalc unsloth/DeepSeek-V4.1-Flash-1017-GGUF --plain --ctx 128k --vram 24 --gpus 2 --ram 512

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
| `--rev` | repo revision or branch (default: `main`, or the one in the URL) |
| `--ctx` | context per sequence: `8192`, `32k`, `1m` |
| `--kv-type` | KV cache type: `f16`, `bf16`, `f32`, `q8_0`, `fp8`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl` |
| `--parallel` | parallel users: concurrent sequences, each with its own `--ctx` (llama.cpp `-np`) |
| `--ubatch` | physical batch size (llama.cpp `-ub`, default 512); the compute buffer and sliding-window caches grow with it |
| `--vram`, `--ram`, `--gpus` | override detected hardware (GiB). `--vram` is the memory of **each** GPU and `--gpus` how many there are: `--vram 24 --gpus 2` is two 24 GiB cards, 48 GiB in total. `--vram` alone means one card, and `--vram 0` CPU only. `--gpus` above 1 means discrete cards. |
| `--gpu-overhead` | runtime overhead per discrete GPU in GiB (default 0.5; a headless RTX 3090 measured 0.31 to 0.34) |
| `--unified` / `--discrete` | force the Apple-Silicon unified-memory model on or off |
| `--mmproj`, `--draft`, `--lookup Q6_K` | include a vision projector or draft model, or swap in an alternate engram table |
| `--what-if` | re-quantize a safetensors checkpoint hypothetically (BF16 … IQ1_S) |
| `--kv-bytes-per-token` | override the KV formula for architectures it can't model |
| `--min-specs` | print the minimum hardware for the config, not a fit check against this machine (JSON always has a `min_specs` field) |
| `--speed` | print the tokens/s estimate (one table, or one row per quant) |
| `--gpu-bw`, `--ram-bw` | your GPU / RAM bandwidth in GB/s for the speed estimate (default: looked up from the GPU or Apple chip name; 2-ch DDR5 for RAM) |
| `--setup` | open the TUI's model setup screen for quotes |
| `--live-prices`, `--retailers`, `--buyer`, `--proxy`, `--browser-setup` | the browser the model drives to read real prices (on by default; `--live-prices=false` turns it off); see [Live prices](#live-prices) |
| `--quote`, `--quote-currency` | price complete machines in a country with your own model (`--quote -` uses the saved country) |
| `--llm`, `--llm-url`, `--llm-model`, `--llm-effort`, `--llm-models`, `--llm-timeout`, `--save-llm` | the model used for quotes, see below |
| `--countries` | list the countries `--quote` takes, with ISO codes and currencies |
| `--json`, `--plain` | non-interactive output |
| `--token`, `HF_TOKEN` | Hugging Face token, needed for gated or private repos. Without the flag it is read from `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`. |

### Sample output

The plain report for one quant on a 24 GiB card with 64 GiB of RAM. `--discrete` is there because this was run on a Mac, where `--vram` otherwise means unified memory.

```bash
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --ctx 32k --vram 24 --ram 64 --discrete --plain
```

```text
Model:    unsloth/Qwen3-30B-A3B-GGUF  [Q4_K_M, gguf]
Arch:     qwen3moe · 48 layers · hidden 2048 · 32 heads / 4 KV × 128 · MoE 128 experts (8 active) · max ctx 40K (128K with YaRN 4×)
Settings: context 32K × 1 seq, KV cache f16
Hardware: 1 GPU with 24.0 GiB VRAM, 64.0 GiB RAM

                Component  Params      Size
        Attention & dense    919M   541 MiB
           Routed experts   29.0B  16.3 GiB
         Token embeddings    311M   167 MiB
              Output head    311M   243 MiB
                = Weights   30.5B  17.3 GiB
  KV cache (96 KiB/token)           3.0 GiB
    Compute buffer (est.)           201 MiB
        = Total in memory          20.5 GiB

KV method: GQA (4 KV heads)

Placement:
                                             GPU                 RAM
  Attention & dense weights              541 MiB                   -
                Output head              243 MiB                   -
           KV cache / state              3.0 GiB                   -
             Compute buffer              201 MiB                   -
             Routed experts             16.3 GiB                   -
       GPU runtime overhead              512 MiB                   -
           Token embeddings                    -             167 MiB
            Used / capacity  20.8 GiB / 24.0 GiB  167 MiB / 64.0 GiB

✅ All layers fit on the GPU (embeddings / lookup tables stay in RAM).
   Max context: 40K fully on GPU, 40K with offload
   Max parallel users: 2 (21 tok/s each) fully on GPU · 20 (0.5 tok/s each) with offload, each with a full 32K context and all generating at once
   Expected speed: 105 → 36 tok/s generating (empty → full context) · 3921 tok/s prompt
                   (estimate, about ±30% · assumes 500 GB/s GPU, 2-ch DDR5 RAM (90 GB/s); --speed compares machines)

Suggested:
  llama-server -hf unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M -c 32768 -np 1 -ngl 999
```

The speed line names what it had to assume. Here the card has no name, so the GPU bandwidth is the default; with detected hardware it comes from the GPU's name.

### TUI keys

| Key | Action |
|---|---|
| `↑/↓` | select a setting |
| `←/→` | change it. Numbers (parallel users, VRAM, RAM, timeout, bandwidth) move to the next multiple of 10, then of 50 and 100 while the key is held; context doubles or halves |
| `enter` / `e` | type a value |
| `m` | switch the bottom panel between fit on your hardware and minimum hardware |
| `t` | switch the bottom panel to the tokens/s estimate for the reference machines and yours |
| `s` | model setup for quotes: backend, endpoint, model, effort, country, currency, timeout, test connection (`ctrl+s` on the URL screen) |
| `p` | quote a machine in your country, picked from a list you filter by typing. On the quote screen: `↑/↓` scroll, `space`/`pgup` a page, `g`/`G` top and end, `r` re-run, `n` other country |
| `b` | another model (the URL page) |
| `esc` | one step back: closes the help, the min-specs or tok/s panel, the quote, the country list or setup. It never jumps out to the URL page |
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

- **Generation** is memory-bandwidth bound. Each token reads the active weights plus the sequence's KV cache: bytes on the GPU ÷ GPU bandwidth, plus bytes in RAM ÷ RAM bandwidth, plus a fixed cost per token for each layer. MoE models count only the active experts. Speed is shown at an empty and at a full context: a byte of KV costs about 2.5 times a byte of weights, so a full context is clearly slower.
- **Prompt processing** is compute bound: 2 FLOPs per active parameter per token, plus a fixed cost per batch. The output head is not counted (it runs for the last token only), and neither are layers that reuse earlier KV (Gemma 3n / 4). Weights left in RAM are copied over PCIe for every `-ub` batch. Several GPUs do not multiply it.
- The constants are fitted to llama-bench runs: the llama.cpp scoreboards for NVIDIA and Apple GPUs, and runs of build b12803 on an RTX 3090, an M3 Max and an i9-13900K (all within 16%). The GPU table holds the rate llama.cpp reaches on each card, not datasheet figures; HBM cards such as the A100 and H100 reach about half their nominal bandwidth. Expect about ±30% elsewhere.
- **Parallel users are sized for all of them at once.** With `--parallel N` (the "Parallel users" row), every user has a full context of its own, and every speed is what **each** user gets while all N are active, with the contexts empty and then full. That is the level the machine can promise to all of them together; the machine's total is N times the figure, and one user alone would be faster. A decoding step produces one token per user: it reads the dense weights once, the experts any of the tokens routes to, and the cache of every user, so at long contexts the per-user speed falls almost in proportion to the number of users. A prompt batch is shared between the users whose prompts are being read. The fit panel also shows the most users that fit, with the speed each would get. These multi-user figures follow from the single-user model; they are not fitted to parallel benchmark runs.
- Chip names are matched exactly: a laptop GPU, or a card that is not in the table, gets a stated default until you set `--gpu-bw`.
- **Memory bandwidth is a setting.** The TUI always shows a GPU bandwidth and a RAM bandwidth row (one memory bandwidth row on Apple Silicon), marked `from chip` when the figure comes from the GPU's name and `assumed` when it is the default; `--gpu-bw` and `--ram-bw` are the same settings on the command line. Generation speed scales almost directly with it, so an assumed value is the first thing to replace.

## Machine quotes

vramcalc computes the minimum hardware itself, then asks **your own model** to turn it into complete, priced builds for a country. Every build lists the same parts in the same order, each by its exact model: GPU, CPU, motherboard, RAM, storage, PSU, case and cooling, then extras such as riser cables and tax. A Mac is one priced line followed by the same parts marked `incl.` (its chip, memory, SSD and so on). If the model leaves a part out, the build says which ones are missing. You get two builds:

1. **cheapest**: the lowest-cost machine that runs the config at usable speed. The model picks the tier: full GPU, MoE expert offload, Apple Silicon or CPU only.
2. **full_gpu**: the lowest-cost machine where the whole model and KV cache sit in GPU memory.

Bring any of these:

| `--llm` | What it is | Where prices come from |
|---|---|---|
| `openai` | any OpenAI-compatible endpoint (`/v1/chat/completions`): llama-server, Ollama, LM Studio, vLLM, OpenRouter, ... | the model drives the Camoufox browser |
| `anthropic` | any Anthropic-compatible endpoint (`/v1/messages`) | the model drives the Camoufox browser |
| `claude` | Claude Code headless (`claude -p`) | the model drives the Camoufox browser |
| `codex` | Codex headless (`codex exec`), read-only sandbox | the model drives the Camoufox browser |
| `grok` | Grok CLI headless (`grok --prompt-file`), limited to the browser's tools | the model drives the Camoufox browser |

With the browser off (`--live-prices=false`), the agents fall back to their own web search and the endpoints to the model's knowledge. See [Live prices](#live-prices).

```bash
# paste your local endpoint once; the provider is inferred from the URL
./vramcalc --llm-url http://localhost:8080/v1 --quote Mexico --save-llm
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --ctx 32k --quote -

# or a headless agent that searches current prices
./vramcalc Qwen/Qwen3-8B --ctx 32k --quote Germany --llm claude
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quote "United States" --llm codex --json

# see which models and reasoning efforts the agent offers, then pick
./vramcalc --llm codex --llm-models
./vramcalc Qwen/Qwen3-8B --quote Germany --llm claude --llm-model sonnet --llm-effort high
```

- `--llm-url` accepts a server root (`http://localhost:11434`), a `/v1` base, or the full chat endpoint. If you give no `--llm-model`, the first model from `/v1/models` is used.
- **No API keys asked:** vramcalc never asks for a key, takes none on the command line and saves none. `claude`, `codex` and `grok` use their own sign-in. There is no flag, prompt or saved setting for a key. An endpoint that needs one finds it in your environment: `$VRAMCALC_LLM_KEY`. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `XAI_API_KEY` are only sent to their vendor's own host, over https, never to a pasted endpoint.
- **Country:** `--quote` takes a country name or its ISO code (`--quote MX`, `--quote Mexico`); `--countries` lists all of them with their currencies. In the TUI, `p` opens a country list you filter by typing, starting on the country your system is set to.
- **Models and effort for `claude` and `codex`:** vramcalc asks the CLI itself which models your account offers and which reasoning efforts each one takes, so there is nothing to guess. `--llm-models` prints the list, and the setup screen fills its **Model** and **Effort** rows with it as soon as you select the backend. It sends no prompt and spends no tokens: Claude Code answers its SDK handshake (in `--safe-mode`, so your hooks and plugins do not run), and Codex prints its catalog with `codex debug models`. Leave either one out to use the CLI's own default. An effort the chosen model does not take is refused before the quote starts. `grok` cannot list its models, so you type the id.
- **Setup screen:** `vramcalc --setup`, or `s` in the TUI, edits all of this. Every change saves immediately. With nothing saved it starts on an agent you already have installed (`claude`, `codex` or `grok`), so there is nothing to paste. **Test connection** lists the endpoint's models (or runs the CLI's `--version`), so it spends no tokens, and you can then pick a model with ←/→.
- **Saved defaults:** `--save-llm` writes `config.json` to your user config directory (override the path with `$VRAMCALC_CONFIG`). The TUI's `p` key uses the saved setup.
- **Progress:** a quote can take minutes, so it reports what it is doing as it goes: the stage, the time elapsed and the timeout, and each step of the agent as it happens: every web search, every page it opens, and the model it runs on. With live prices it also lists each shop search, each product page Camoufox opens and each price it reads. The TUI shows the latest steps with running counts; the CLI prints them to stderr, with a "still working" line when the model is only thinking. An endpoint (`openai`, `anthropic`) and `grok` report no steps, so those show the elapsed time alone.
- **Headless agents** run in an empty temporary directory and are cut down to what a quote needs, so one can never open your own browser, use your other tool servers or read your files:
  - **Claude Code** gets no built-in tools and no tool servers but the browser's.
  - **Codex** runs in a read-only sandbox, with its own browser, computer use and web search off, and the browser's tool server in place of your own list.
  - **Grok** by default reads files in every permission mode and loads the tool servers, skills and hooks of your Claude and Cursor setups. For a quote those imports are switched off, its built-in tools are reduced to the gateway to tool servers, and only the browser's tools are approved.

  With the browser off each one gets its own web search and nothing more, under the same limits.
- Replies are parsed leniently: reasoning tags, code fences, and prices like `"1,299.00"` or `"1.299,50 €"` are all handled. A bad reply from an HTTP endpoint gets one repair turn. Totals are recomputed from the parts.
- Prices are model-generated estimates. Check them with the retailers before you buy.

## Live prices

**The model drives the browser.** By default the model that writes the quote is handed a real browser, [Camoufox](https://camoufox.com) (a Firefox build made for automation), and prices the parts with it: it decides which shop to search and which page to open, and reads what is there. Every backend does, each through the door it has:

| Backend | How its model drives Camoufox |
|---|---|
| `claude`, `codex`, `grok` | vramcalc serves the browser to the agent as an MCP tool server (`vramcalc --browser-mcp`, started for the run). The agent's own web tools are switched off, so Camoufox is the only browser it has. |
| `openai`, `anthropic` endpoints | a tool-call loop in plain chat messages: the model replies with one JSON tool call per turn and gets the result back. No tool-calling API is needed, so any chat model can do it. |

The tools are the same for all of them:

- `shop_search`: search one retailer's own site and get its product pages (title and address);
- `open_page`: open a page and read its title, the product's name, price, currency, stock and condition from the page's data, and the start of its text;
- `web_search`: a general search (DuckDuckGo, which sometimes refuses automated use).

Two things are not left to the model:

- **Prices come from the pages.** Every page the browser opens is recorded. A part is priced from the record of the page the model names for it, never from the number the model writes; a part without such a page keeps the model's estimate and is marked `≈`. Text on a web page therefore cannot talk a price up or down.
- **Only public web pages.** Content read on the web must not be able to send the browser to this machine's or your network's own services, so anything that is not a public address is refused: `localhost`, private and link-local ranges (`10.x`, `192.168.x.x`, the `169.254.169.254` metadata address), `file:` and other schemes. The check is on the address a name resolves to, not on its spelling, so `127.1`, `localhost.` and a public name that points inside are refused too. It is made three times: before the browser is asked, by the browser on the requests a page makes, and on the address the page ends up at. A public page that redirects inside is therefore not read: the model gets an error and nothing of the page. The redirected request itself does go out, because the browser only shows the first address of a redirect to the check. A name that changes what it resolves to between the check and the connection (DNS rebinding) cannot be ruled out either. One quote gets at most 80 browser calls.

`--live-prices=false` (or **Browser: off** in the setup screen) goes back to the model's own means: `claude`, `codex` and `grok` use their own web search, and an endpoint its knowledge.

vramcalc checks for `uv` and the browser before a quote. If one is missing when you quote, the TUI offers **y** to install it (`uv` through Homebrew, then Camoufox), with a live progress line, and the quote starts when the install finishes. **n** quotes with model estimates this time. The CLI asks the same y/N question in a terminal; without a terminal it quotes with the model's estimates and says so. `--browser-setup` installs ahead of time.

```bash
./vramcalc --browser-setup          # once: installs Camoufox through uv (~2.4 GB)
./vramcalc unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --quote "United States" \
    --buyer enterprise --llm-url http://localhost:8080/v1
./vramcalc Qwen/Qwen3-8B --quote Germany --llm claude --live-prices=false   # Claude's own web search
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

Checked against llama.cpp b12803 (November 2026) by loading models and reading its own buffer sizes, `nvidia-smi` and process memory: on an Apple M3 Max (Metal), on one and two RTX 3090s (CUDA) and CPU-only, with models of 2B to 8B at Q8_0, contexts of 2K to 128K, 1 to 4 sequences, three cache types and `-ub` 128 to 2048.

- **Weights are exact.** They are summed from tensor headers. For checkpoints, parameter counts account for FP4/MXFP4 and bitsandbytes 4-bit packing.
- **KV cache is exact**: it equalled llama.cpp's allocation in all 91 measured configurations. The test suite also holds the metadata of 29 real models with the expected cache size for each: 12 are checked against sizes in llama.cpp logs (from its issue tracker, some for a model of the same architecture), and 17 are worked out from the llama.cpp source and have not been observed. Those 17 include the newest architectures (GLM 5.3, MiniMax M3, Mistral Large 4, DeepSeek V3.2 and V4.1, Kimi K3). Llama-3.1-8B at 128K and f16 is 16.0 GiB. This is the layout with one cache per sequence, which the suggested command asks for with `-np`; without `-np`, llama-server opens four slots on a shared cache and sliding-window models use more.
- **The compute buffer is a heuristic**, within about 50 MiB of the logged size on one device and a little high. It assumes flash attention (llama.cpp's default). Layers split over two GPUs need several times more, because each GPU holds its own buffer and attention masks: at 262K on two cards that is close to 4 GiB.
- **Total memory**: on Apple Silicon the predicted total was within 4% of the resident memory. On an RTX 3090 the predicted VRAM was 2 to 11% above `nvidia-smi`, mostly the per-GPU overhead default. CPU-only RAM was within 7%.
- **`-ngl`** counts the output head as a layer and offloads it first; the planner and the suggested command follow that.
- **Engram / per-layer lookup tables** over 4 GiB are read from disk on demand by llama.cpp and are not counted as RAM. Smaller ones are resident by default; `-lzm on` makes llama.cpp read those on demand too, and the tool says so when that is what makes a model fit.
- **MTP layers stored in a GGUF** are not loaded by llama.cpp unless asked, and are not counted; the same goes for a `--what-if` quant, which is sized as a GGUF. A separate draft model is counted with its own KV cache.
- **Not modelled:** a LoRA adapter, the extra compute buffer llama.cpp reserved on the second card when Gemma 4 was split over two GPUs (about 1.8 GiB), llama-server's prompt cache and context checkpoints, and running without flash attention.

## Code layout

| Path | What it holds |
|---|---|
| `cmd/vramcalc` | the command: flags, the plain and JSON output paths, starting the TUI |
| `internal/hf` | Hugging Face Hub client: parses model URLs, lists repo files, reads byte ranges of remote files |
| `internal/gguf`, `internal/safetensors` | header parsers for the two file formats |
| `internal/source` | turns a repo into loadable variants (GGUF quants or a safetensors checkpoint) and reads their headers |
| `internal/model` | the normalized model: its architecture (from GGUF metadata or `config.json`) and its weights split into placement groups |
| `internal/estimate` | KV cache, recurrent state and compute buffer sizes |
| `internal/hw` | detects local GPU memory and system RAM |
| `internal/planner` | decides what goes to VRAM and what stays in RAM, the way llama.cpp offloads, and gives the verdict |
| `internal/calc` | combines all of it into one result: totals, placement, largest context and user count, minimum hardware, speed, suggested command |
| `internal/report` | plain-text rendering |
| `internal/tui` | the Bubble Tea interface |
| `internal/quote` | machine quotes from a bring-your-own model (an endpoint or a headless agent CLI) |
| `internal/browse` | the Camoufox browser for live prices, through an embedded Python helper (`helper.py`) run by `uv` |
| `build.sh` | builds `./vramcalc`; `./build.sh --test` runs vet and the tests first, `./build.sh all` cross-compiles release binaries into `dist/` |

A run goes `hf` → `source` → `model` → `estimate` and `planner` → `calc`, then `report` or `tui`. `quote` and `browse` are used for pricing only.

## Tests

```bash
go test ./...                                  # offline unit tests
VRAMCALC_NET=1 go test ./internal/calc/ -v     # also hits huggingface.co
```

`internal/estimate/testdata/kv_fixtures.json` holds the metadata of real models and the expected cache size for each, marked as read from a llama.cpp log or worked out from its source; `internal/estimate` and `internal/planner` also pin the sizes measured on the machines above.

## License

MIT. See [LICENSE](LICENSE).

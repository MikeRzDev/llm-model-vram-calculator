// Command vramcalc estimates how much VRAM / RAM a Hugging Face LLM needs.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/mattn/go-isatty"

	"vramcalc/internal/browse"
	"vramcalc/internal/calc"
	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/quote"
	"vramcalc/internal/report"
	"vramcalc/internal/source"
	"vramcalc/internal/tui"
)

const usage = `vramcalc — estimate RAM/VRAM needed to run a Hugging Face LLM

Usage:
  vramcalc [flags] [URL]

  URL is a Hugging Face model URL or "org/name", e.g.
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
    https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF

  Without --json/--plain an interactive TUI opens.

Flags:
`

type options struct {
	quant, kvType, whatIf, token, rev, lookup string
	ctx                                       string
	parallel, ubatch, gpus                    int
	vram, ram, overhead, kvPerToken           float64
	mmproj, draft, jsonOut, plain, unified    bool
	noUnified, minSpecs                       bool

	// Machine quote with a bring-your-own model.
	quoteCountry, quoteCurrency string
	llm                         quote.LLM
	llmTimeout                  time.Duration
	saveLLM, llmModels          bool
	countries                   bool
	browserMCP                  string
	setup                       bool
	livePrices, browserSetup    bool
	retailers, buyer, proxy     string
	qs                          quote.Settings
	speed                       bool
	gpuBW, ramBW                float64
	savedTimeout                int  // minutes, from the saved setup
	timeoutSet                  bool // --llm-timeout given
}

func main() {
	var o options
	fs := flag.NewFlagSet("vramcalc", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprint(os.Stderr, usage)
		fs.PrintDefaults()
		fmt.Fprint(os.Stderr, "\nEnvironment:\n  HF_TOKEN   Hugging Face token for gated/private repos\n")
	}
	fs.StringVar(&o.quant, "quant", "", "GGUF variant to use (e.g. Q4_K_M, UD-Q4_K_XL); default: all (plain/json) or picker (TUI)")
	fs.StringVar(&o.ctx, "ctx", "8k", "context length per sequence (e.g. 8192, 32k, 1m)")
	fs.StringVar(&o.kvType, "kv-type", "f16", "KV cache type: f16, bf16, f32, q8_0, fp8, q5_1, q5_0, q4_1, q4_0, iq4_nl")
	fs.IntVar(&o.parallel, "parallel", 1, "concurrent sequences (llama.cpp -np / vLLM max-num-seqs)")
	fs.IntVar(&o.ubatch, "ubatch", 512, "physical batch size (llama.cpp -ub), affects the compute buffer")
	fs.Float64Var(&o.vram, "vram", -1, "memory of each GPU in GiB; with --gpus N the machine has N times this (default: auto-detect; 0 = no GPU)")
	fs.Float64Var(&o.ram, "ram", -1, "system RAM in GiB (default: auto-detect)")
	fs.IntVar(&o.gpus, "gpus", 0, "number of GPUs, each with --vram GiB (default: auto-detect, or 1 when --vram is given; more than 1 means discrete cards)")
	fs.BoolVar(&o.unified, "unified", false, "treat memory as unified (Apple Silicon); --vram is then the GPU working-set limit")
	fs.BoolVar(&o.noUnified, "discrete", false, "treat the GPU as discrete even on Apple Silicon")
	fs.Float64Var(&o.overhead, "gpu-overhead", 0.5, "runtime overhead per discrete GPU in GiB (CUDA context etc.)")
	fs.BoolVar(&o.mmproj, "mmproj", false, "include the vision projector (GGUF repos with mmproj files)")
	fs.BoolVar(&o.draft, "draft", false, "include the draft / MTP model file when the repo has one")
	fs.StringVar(&o.lookup, "lookup", "", "use an alternate engram/PLE table file matching this name (e.g. Q6_K)")
	fs.StringVar(&o.whatIf, "what-if", "", "re-quantize a safetensors checkpoint hypothetically (e.g. Q4_K_M, Q8_0, IQ2_XXS)")
	fs.Float64Var(&o.kvPerToken, "kv-bytes-per-token", 0, "override the computed KV cache bytes per token (all layers)")
	fs.StringVar(&o.token, "token", "", "Hugging Face token (default: $HF_TOKEN)")
	fs.StringVar(&o.rev, "rev", "", "revision / branch (default: main, or the one in the URL)")
	fs.BoolVar(&o.jsonOut, "json", false, "print JSON instead of opening the TUI")
	fs.BoolVar(&o.plain, "plain", false, "print a plain-text report instead of opening the TUI")
	fs.StringVar(&o.quoteCountry, "quote", "", "price a complete machine for this config in a country, by name or ISO code (e.g. Mexico, DE; --countries lists them; - = the saved one) with your own model (--llm)")
	fs.BoolVar(&o.countries, "countries", false, "list the countries --quote takes, with their ISO codes and currencies, then exit")
	fs.StringVar(&o.browserMCP, "browser-mcp", "", "internal: serve the Camoufox browser to a headless agent as an MCP server on stdio (vramcalc starts this itself)")
	fs.StringVar(&o.quoteCurrency, "quote-currency", "", "currency for --quote (default: the country's)")
	fs.StringVar(&o.llm.Provider, "llm", "", "model backend for --quote: openai or anthropic (a compatible endpoint, --llm-url), or claude, codex, grok (headless CLIs)")
	fs.StringVar(&o.llm.URL, "llm-url", "", "OpenAI- or Anthropic-compatible endpoint, e.g. http://localhost:8080/v1 (llama-server), http://localhost:11434/v1 (Ollama)")
	fs.StringVar(&o.llm.Model, "llm-model", "", "model id for --llm (default: the endpoint's first model, or the CLI's default; --llm-models lists them)")
	fs.StringVar(&o.llm.Effort, "llm-effort", "", "reasoning effort for --llm claude or codex, e.g. low, medium, high (default: the CLI's own; --llm-models lists what each model takes)")
	fs.BoolVar(&o.llmModels, "llm-models", false, "list the models the --llm backend offers, with the reasoning efforts claude and codex take, then exit")
	fs.DurationVar(&o.llmTimeout, "llm-timeout", 20*time.Minute, "give up on the quote after this long")
	fs.BoolVar(&o.speed, "speed", false, "print the tokens/s estimate (slowest to very fast reference machines, plus yours)")
	fs.Float64Var(&o.gpuBW, "gpu-bw", 0, "your GPU memory bandwidth in GB/s for the speed estimate (default: looked up from the GPU name)")
	fs.Float64Var(&o.ramBW, "ram-bw", 0, "your RAM bandwidth in GB/s for the speed estimate (default: 2-ch DDR5, 90 GB/s)")
	fs.BoolVar(&o.livePrices, "live-prices", true, "let the model drive the Camoufox browser to read real prices on retailer sites (needs uv; see --browser-setup). --live-prices=false: the model's own web search or knowledge")
	fs.StringVar(&o.retailers, "retailers", "", "retailers for --live-prices: a preset (consumer, enterprise, all) and/or names, comma-separated (default: by --buyer)")
	fs.StringVar(&o.buyer, "buyer", "", "who is buying: consumer (default) or enterprise (business-grade, new parts, business resellers)")
	fs.StringVar(&o.proxy, "proxy", "", "proxy for --live-prices, e.g. http://user:pass@proxy.corp:8080 (to see prices as a buyer in that country)")
	fs.BoolVar(&o.browserSetup, "browser-setup", false, "install the Camoufox browser used by --live-prices (~2.4 GB, once)")
	fs.BoolVar(&o.setup, "setup", false, "open the model setup screen (backend, endpoint, model, country for quotes)")
	fs.BoolVar(&o.saveLLM, "save-llm", false, "save --llm, --llm-url, --llm-model, --llm-effort, --quote and --quote-currency as defaults")
	fs.BoolVar(&o.minSpecs, "min-specs", false, "print the minimum hardware (GPU, Apple Silicon, CPU) for this config instead of checking the local machine")

	// Allow flags before and after the URL.
	var positional []string
	args := os.Args[1:]
	for {
		_ = fs.Parse(args)
		if fs.NArg() == 0 {
			break
		}
		positional = append(positional, fs.Arg(0))
		args = fs.Args()[1:]
	}
	if len(positional) > 1 {
		fail(fmt.Errorf("expected one model URL, got %d", len(positional)))
	}
	url := ""
	if len(positional) == 1 {
		url = positional[0]
	}

	if o.browserMCP != "" {
		// Started by claude / codex / grok while they write a quote: stdout
		// is the protocol, so nothing else may print there.
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		if err := quote.ServeBrowserMCP(ctx, o.browserMCP, os.Stdin, os.Stdout); err != nil {
			fail(err)
		}
		return
	}
	if o.countries {
		listCountries(o.jsonOut)
		return
	}
	settings, err := buildSettings(o)
	if err != nil {
		fail(err)
	}
	client := hf.NewClient(o.token)
	var qs quote.Settings
	if !estimateOnly(o) { // an estimate does not need the quote setup, even a broken one
		if qs, err = quoteSettings(fs, o); err != nil {
			fail(err)
		}
	}
	if o.browserSetup {
		if err := browserSetup(); err != nil {
			fail(err)
		}
		return
	}
	o.qs = qs
	if o.llmModels {
		if err := listModels(qs.LLM, o.jsonOut); err != nil {
			fail(err)
		}
		return
	}
	if o.saveLLM {
		if qs.LLM, err = qs.LLM.Resolve(); err != nil {
			fail(err)
		}
		p, err := qs.Save()
		if err != nil {
			fail(err)
		}
		fmt.Fprintf(os.Stderr, "saved quote defaults to %s\n", p)
		if url == "" {
			return
		}
	}
	o.llm, o.quoteCountry, o.quoteCurrency = qs.LLM, flagOr(fs, "quote", o.quoteCountry, ""), qs.Currency
	if o.quoteCountry != "" && o.quoteCountry != "-" {
		o.quoteCountry = qs.Country // the flag's country, by its name
	}
	o.savedTimeout, o.timeoutSet = qs.TimeoutMin, flagOr(fs, "llm-timeout", "set", "") != ""
	if o.quoteCountry == "-" {
		if o.quoteCountry = qs.Country; o.quoteCountry == "" {
			fail(errors.New("--quote - uses the saved country, but none is saved (--quote <country> --save-llm)"))
		}
	}

	if (o.minSpecs || o.speed || o.quoteCountry != "") && !o.jsonOut {
		o.plain = true
	}
	if !o.jsonOut && !o.plain {
		tcfg := tui.Config{URL: url, Client: client, Settings: settings, Quant: o.quant, Rev: o.rev,
			MMProj: o.mmproj, Draft: o.draft, Lookup: o.lookup, Quote: qs, Setup: o.setup}
		if o.timeoutSet {
			tcfg.QuoteTimeout = o.llmTimeout // else the saved timeout or the default
		}
		if err := tui.Run(tcfg); err != nil {
			fail(err)
		}
		return
	}
	if url == "" {
		fail(errors.New("a model URL is required with --json/--plain"))
	}
	// Every way of being told to stop ends a running agent too.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer stop()
	if err := runBatch(ctx, client, url, o, settings); err != nil {
		fail(err)
	}
}

// estimateOnly reports whether the run prints an estimate and nothing else:
// no TUI, no quote, no model setup.
func estimateOnly(o options) bool {
	return (o.plain || o.jsonOut || o.minSpecs || o.speed) && o.quoteCountry == "" && !o.saveLLM && !o.llmModels && !o.browserSetup
}

// quoteSettings merges the saved quote setup with the flags given.
func quoteSettings(fs *flag.FlagSet, o options) (quote.Settings, error) {
	qs, err := quote.LoadSettings()
	if err != nil {
		p, _ := quote.ConfigPath()
		return qs, fmt.Errorf("reading %s: %w", p, err)
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if set["llm"] || set["llm-url"] {
		// A new backend: don't mix it with the saved one's URL / model / key.
		qs.LLM = quote.LLM{Provider: o.llm.Provider, URL: o.llm.URL}
	}
	if set["llm-model"] {
		qs.LLM.Model = o.llm.Model
	}
	if set["llm-effort"] {
		qs.LLM.Effort = o.llm.Effort
	}
	if set["quote"] && o.quoteCountry != "-" {
		qs.Country = o.quoteCountry
	}
	// A code or another spelling becomes the country's name (MX, méxico -> Mexico).
	if c, ok := quote.FindCountry(qs.Country); ok {
		qs.Country = c.Name
	}
	if set["quote-currency"] {
		qs.Currency = o.quoteCurrency
	}
	if set["live-prices"] {
		qs.LivePrices.Off = !o.livePrices
	}
	if set["retailers"] {
		qs.LivePrices.Retailers = browse.SplitList(o.retailers)
	}
	if set["proxy"] {
		qs.LivePrices.Proxy = o.proxy
	}
	if set["buyer"] {
		switch b := strings.ToLower(strings.TrimSpace(o.buyer)); b {
		case "consumer", "enterprise":
			qs.Buyer = b
		default:
			return qs, fmt.Errorf("--buyer must be consumer or enterprise, not %q", o.buyer)
		}
	}
	return qs, nil
}

// flagOr returns v if the flag was given, else def.
func flagOr(fs *flag.FlagSet, name, v, def string) string {
	given := false
	fs.Visit(func(f *flag.Flag) { given = given || f.Name == name })
	if given {
		return v
	}
	return def
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "vramcalc:", err)
	os.Exit(1)
}

// parseTokens parses "8192", "32k", "1m".
func parseTokens(raw string) (int, error) {
	s := strings.ToLower(strings.TrimSpace(raw))
	mult := 1
	switch {
	case strings.HasSuffix(s, "k"):
		mult, s = 1024, strings.TrimSuffix(s, "k")
	case strings.HasSuffix(s, "m"):
		mult, s = 1024*1024, strings.TrimSuffix(s, "m")
	}
	f, err := strconv.ParseFloat(s, 64)
	n := f * float64(mult)
	if err != nil || math.IsNaN(n) || n < 1 || n > 1<<31 {
		return 0, fmt.Errorf("invalid context length %q (want a number of tokens such as 8192, 32k or 1m)", raw)
	}
	return int(n), nil
}

// maxGiB bounds the sizes and bandwidths taken from flags (1 PiB), so that
// no typo or "inf" overflows a byte count.
const maxGiB = 1 << 20

func buildSettings(o options) (calc.Settings, error) {
	for name, v := range map[string]float64{"vram": o.vram, "ram": o.ram, "gpu-overhead": o.overhead,
		"gpu-bw": o.gpuBW, "ram-bw": o.ramBW, "kv-bytes-per-token": o.kvPerToken} {
		if limit := float64(maxGiB); math.IsNaN(v) || v > limit && name != "kv-bytes-per-token" || math.IsInf(v, 0) {
			return calc.Settings{}, fmt.Errorf("--%s: %v is not a usable number", name, v)
		}
	}
	if o.gpuBW < 0 || o.ramBW < 0 || o.kvPerToken < 0 || o.ubatch < 1 {
		return calc.Settings{}, errors.New("--gpu-bw, --ram-bw and --kv-bytes-per-token cannot be negative, and --ubatch is at least 1")
	}
	ctxLen, err := parseTokens(o.ctx)
	if err != nil {
		return calc.Settings{}, err
	}
	kvt, err := estimate.LookupKVType(o.kvType)
	if err != nil {
		return calc.Settings{}, err
	}
	h := hw.Detect()
	if o.noUnified {
		h.Unified = false
	}
	if o.unified {
		h.Unified = true
		if h.VRAM == 0 && h.RAM > 0 {
			h.VRAM = hw.MetalBudget(h.RAM)
		}
	}
	if o.gpus > 1 && h.Unified {
		if o.unified {
			return calc.Settings{}, errors.New("--gpus > 1 does not go with --unified: unified memory is one pool")
		}
		h = hw.Hardware{RAM: h.RAM, Source: h.Source} // several cards: a discrete-GPU machine, not this Mac
	}
	if o.ram == 0 || o.ram < 0 && o.ram != -1 {
		return calc.Settings{}, errors.New("--ram must be greater than 0 (GiB)")
	}
	if o.vram < 0 && o.vram != -1 || o.overhead < 0 || o.parallel < 1 || o.gpus < 0 {
		return calc.Settings{}, errors.New("--vram, --gpu-overhead and --gpus cannot be negative, and --parallel is at least 1")
	}
	manual := false
	if o.ram >= 0 {
		h.RAM = int64(o.ram * hw.GB)
		manual = true
		if h.Unified && o.vram < 0 {
			h.VRAM = hw.MetalBudget(h.RAM)
		}
	}
	// --vram is the memory of one GPU and --gpus how many there are. Given
	// alone, --vram describes a single card (whatever this machine has) and
	// --gpus more or fewer of the detected card.
	if o.vram >= 0 || o.gpus > 0 {
		manual = true
		per, n := h.PerGPU(), max(h.GPUs, 1)
		if o.vram >= 0 {
			per, n = int64(o.vram*hw.GB), 1
		}
		if o.gpus > 0 {
			n = o.gpus
		}
		switch {
		case h.Unified && per > 0:
			h.VRAM = per // one pool: the GPU's working-set limit
		case per > 0:
			h.SetGPUs(n, per)
		case o.vram == 0:
			h.SetGPUs(0, 0)
			h.Unified = false
		default:
			return calc.Settings{}, errors.New("--gpus needs --vram (the memory of each GPU in GiB): no GPU was detected here")
		}
	}
	if manual {
		h.Source = "manual"
		if o.vram >= 0 {
			h.GPUName = ""
		}
	}
	s := calc.Settings{
		Context: ctxLen, Parallel: o.parallel, KVType: kvt, UBatch: o.ubatch,
		KVOverride: o.kvPerToken, HW: h, GPUOverhead: overheadBytes(o.overhead),
		GPUBW: o.gpuBW, RAMBW: o.ramBW,
	}
	if o.whatIf != "" {
		p, err := findPreset(o.whatIf)
		if err != nil {
			return s, err
		}
		s.Quant = &p
	}
	return s, nil
}

// overheadBytes turns --gpu-overhead (GiB) into the planner's setting, where
// 0 stands for the default: an explicit 0 becomes "none".
func overheadBytes(gib float64) int64 {
	if gib == 0 {
		return -1
	}
	return int64(gib * hw.GB)
}

func findPreset(name string) (estimate.QuantPreset, error) {
	n := strings.ToUpper(strings.TrimSpace(name))
	for _, p := range estimate.QuantPresets {
		if strings.HasPrefix(strings.ToUpper(p.Name), n) || strings.Contains(strings.ToUpper(p.Name), n) {
			return p, nil
		}
	}
	var names []string
	for _, p := range estimate.QuantPresets {
		names = append(names, p.Name)
	}
	return estimate.QuantPreset{}, fmt.Errorf("unknown --what-if preset %q (one of: %s)", name, strings.Join(names, ", "))
}

func runBatch(ctx context.Context, client *hf.Client, url string, o options, s calc.Settings) error {
	ref, err := hf.ParseURL(url)
	if err != nil {
		return err
	}
	if o.rev != "" {
		ref.Revision = o.rev
	}
	tty := isatty.IsTerminal(os.Stderr.Fd())
	progress := func(stage string, done, total int) {
		if tty {
			fmt.Fprintf(os.Stderr, "\r\033[K%s %d/%d", stage, done, total)
		}
	}
	repo, err := source.Open(ctx, client, ref, progress)
	if err != nil {
		if tty {
			fmt.Fprintln(os.Stderr)
		}
		return err
	}
	warn := func(msg string) {
		if tty {
			fmt.Fprint(os.Stderr, "\r\033[K")
		}
		fmt.Fprintln(os.Stderr, "vramcalc:", msg)
	}
	for _, m := range applyExtras(repo, o, &s) {
		warn(m)
	}
	if s.Draft != nil {
		// The draft keeps its own KV cache; its header gives the size.
		if _, err := repo.LoadExtraArch(ctx, *s.Draft); err != nil && tty {
			fmt.Fprintf(os.Stderr, "\r\033[Kdraft header: %v\n", err)
		}
	}

	var variants []*source.Variant
	switch {
	case o.quant != "":
		v, err := repo.FindVariant(o.quant)
		if err != nil {
			if tty {
				fmt.Fprintln(os.Stderr)
			}
			return err
		}
		variants = []*source.Variant{v}
	case repo.PreferredVariant() != nil:
		variants = []*source.Variant{repo.PreferredVariant()}
	case o.quoteCountry != "" && len(repo.Variants) > 1:
		v := repo.DefaultVariant()
		fmt.Fprintf(os.Stderr, "quoting variant %s (pick another with --quant)\n", v.Name)
		variants = []*source.Variant{v}
	default:
		variants = repo.Variants
	}
	if len(variants) == 1 {
		v := variants[0]
		err = repo.Load(ctx, v, func(stage string, done, total int) {
			progress(stage+" ("+v.Name+")", done, total)
		})
	} else {
		err = repo.LoadAll(ctx, variants, progress)
	}
	if err != nil {
		if tty {
			fmt.Fprintln(os.Stderr)
		}
		return err
	}
	if s.Quant != nil && variants[0].Format == source.FormatGGUF {
		warn("--what-if is ignored for GGUF files: it re-quantizes a safetensors checkpoint")
	}
	var results []calc.Result
	for _, v := range variants {
		in := calc.Input{Repo: repo, Variant: v, Arch: repo.ArchFor(v)}
		results = append(results, calc.Run(in, s))
	}
	if tty {
		fmt.Fprint(os.Stderr, "\r\033[K")
	}
	if o.quoteCountry != "" {
		return runQuote(ctx, o, results[0], variants[0].Bytes)
	}

	if o.jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if len(results) == 1 {
			return enc.Encode(results[0])
		}
		return enc.Encode(results)
	}
	if o.speed {
		if len(results) == 1 {
			report.SpeedTable(os.Stdout, results[0])
		} else {
			report.SpeedSummary(os.Stdout, results)
		}
		return nil
	}
	if o.minSpecs {
		if len(results) == 1 {
			report.MinSpecs(os.Stdout, results[0])
		} else {
			report.MinSummary(os.Stdout, results)
		}
		return nil
	}
	if len(results) == 1 {
		report.Detail(os.Stdout, results[0])
	} else {
		report.Summary(os.Stdout, results)
	}
	return nil
}

// applyExtras adds the files --mmproj, --draft and --lookup ask for. It
// returns what could not be added: the estimate goes on without it.
func applyExtras(repo *source.Repo, o options, s *calc.Settings) (missing []string) {
	if o.mmproj {
		if ms := repo.ExtrasOf(source.ExtraMMProj); len(ms) > 0 {
			e := ms[len(ms)-1] // largest (usually F16/BF16)
			s.MMProj = &e
		} else {
			missing = append(missing, "--mmproj: this repo has no separate projector file; none is added")
		}
	}
	if o.draft {
		if ds := repo.ExtrasOf(source.ExtraDraft); len(ds) > 0 {
			e := ds[0] // smallest
			s.Draft = &e
		} else {
			missing = append(missing, "--draft: this repo has no draft model file; none is added")
		}
	}
	if o.lookup != "" {
		var names []string
		for _, e := range repo.ExtrasOf(source.ExtraLookup) {
			names = append(names, e.Name)
			if s.LookupAlt == nil && strings.Contains(strings.ToUpper(e.Name), strings.ToUpper(o.lookup)) {
				s.LookupAlt = &e
			}
		}
		switch {
		case s.LookupAlt != nil:
		case len(names) == 0:
			missing = append(missing, "--lookup: this repo has no alternate lookup tables; the variant's own are counted")
		default:
			missing = append(missing, fmt.Sprintf("--lookup: no lookup table matches %q (there are: %s); the variant's own are counted", o.lookup, strings.Join(names, ", ")))
		}
	}
	return missing
}

func runQuote(ctx context.Context, o options, r calc.Result, disk int64) error {
	llm, err := o.llm.Resolve()
	if err != nil {
		return fmt.Errorf("%w\n  e.g. --llm-url http://localhost:8080/v1, --llm claude, --llm codex (add --save-llm to keep it)", err)
	}
	be, err := quote.New(llm)
	if err != nil {
		return err
	}
	if llm.Effort != "" {
		// A CLI that cannot list its models (an older build) checks the effort itself.
		lctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		ms, lerr := quote.CLIModels(lctx, llm.Provider)
		cancel()
		if lerr == nil {
			if err := quote.CheckEffort(ms, llm); err != nil {
				return err
			}
		}
	}
	if !o.jsonOut {
		report.MinSpecs(os.Stdout, r)
		fmt.Println()
	}
	timeout := o.llmTimeout
	if o.savedTimeout > 0 && !o.timeoutSet {
		timeout = time.Duration(o.savedTimeout) * time.Minute
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	live, err := o.qs.LiveLookup()
	if browse.IsNoUV(err) || err == nil && live != nil {
		if live, err = ensureBrowser(ctx, o.qs); err != nil {
			return err
		}
	}
	if err != nil {
		return err
	}
	// Say what is going on while it runs: each stage, each search and page,
	// and a line now and then when the model is only thinking.
	var mu sync.Mutex
	start, lastLine := time.Now(), time.Now()
	say := func(s string) {
		mu.Lock()
		defer mu.Unlock()
		fmt.Fprintln(os.Stderr, s)
		lastLine = time.Now()
	}
	done := make(chan struct{})
	defer close(done)
	go func() {
		t := time.NewTicker(5 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-done:
				return
			case <-t.C:
				mu.Lock()
				quiet := time.Since(lastLine)
				mu.Unlock()
				if quiet >= 20*time.Second {
					el := int(time.Since(start).Seconds())
					say(fmt.Sprintf("  … still working, %d:%02d elapsed", el/60, el%60))
				}
			}
		}
	}()
	q, err := quote.Run(ctx, be, quote.Request{Result: r, DiskBytes: disk, Country: o.quoteCountry, Currency: o.quoteCurrency,
		Buyer: o.qs.Buyer, Live: live, Progress: say,
		Activity: func(a quote.Activity) {
			if a.Kind != "status" {
				say("  " + a.String())
			}
		}})
	if err != nil {
		return err
	}
	if o.jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{"repo": r.Repo, "variant": r.Variant, "settings": r.Settings, "min_specs": r.MinSpec, "quote": q})
	}
	q.Write(os.Stdout)
	return nil
}

// listCountries prints the countries a machine can be quoted for.
func listCountries(asJSON bool) {
	if asJSON {
		type row struct {
			Code     string `json:"code"`
			Name     string `json:"name"`
			Currency string `json:"currency"`
		}
		var rows []row
		for _, c := range quote.Countries {
			rows = append(rows, row(c))
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		enc.Encode(rows)
		return
	}
	tw := tabwriter.NewWriter(os.Stdout, 2, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "Code\tCountry\tCurrency\t")
	for _, c := range quote.Countries {
		fmt.Fprintf(tw, "%s\t%s\t%s\t\n", c.Code, c.Name, c.Currency)
	}
	tw.Flush()
	fmt.Println("\n--quote takes the code or the name, e.g. --quote MX or --quote Mexico.")
}

// listModels prints what the configured backend offers, so --llm-model and
// --llm-effort need no guessing.
func listModels(llm quote.LLM, asJSON bool) error {
	if llm.Provider == "" && llm.URL == "" {
		return errors.New("--llm-models needs a backend, e.g. --llm claude --llm-models, --llm codex --llm-models, --llm-url http://localhost:8080/v1 --llm-models")
	}
	llm, err := llm.Resolve()
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	ms, err := quote.Models(ctx, llm)
	if err != nil {
		return err
	}
	if asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{"backend": llm.Provider, "models": ms})
	}
	if len(ms) == 0 {
		fmt.Printf("%s lists no models (single-model servers accept any name).\n", llm.Provider)
		return nil
	}
	fmt.Printf("Models offered by %s:\n\n", llm.Provider)
	tw := tabwriter.NewWriter(os.Stdout, 2, 4, 2, ' ', 0)
	efforts := false
	for _, m := range ms {
		efforts = efforts || len(m.Efforts) > 0
	}
	if efforts {
		fmt.Fprintln(tw, "  --llm-model\tName\t--llm-effort\t")
	}
	for _, m := range ms {
		if !efforts {
			fmt.Fprintf(tw, "  %s\t\n", m.ID)
			continue
		}
		name := m.Name
		if m.Resolved != "" {
			name += " (" + m.Resolved + ")"
		}
		eff := strings.Join(m.Efforts, ", ")
		if eff == "" {
			eff = "-"
		}
		fmt.Fprintf(tw, "  %s\t%s\t%s\t\n", m.ID, name, eff)
	}
	tw.Flush()
	if efforts {
		fmt.Println("\nLeave either flag out to use the CLI's own default. --save-llm keeps your choice.")
	}
	return nil
}

// browserSetup installs the Camoufox browser and reports its version.
func browserSetup() error {
	b, err := browse.Find()
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	fmt.Fprintf(os.Stderr, "Installing Camoufox %s and its browser (~2.4 GB, once)…\n", browse.CamoufoxVersion)
	if err := b.Install(ctx, os.Stderr); err != nil {
		return err
	}
	st, err := b.Status(ctx)
	if err != nil {
		return err
	}
	fmt.Fprintln(os.Stderr, "ready:", st)
	return nil
}

// ensureBrowser makes sure live prices can run. In a terminal it offers to
// install what is missing (uv via Homebrew, the Camoufox browser), or to
// quote with model estimates instead; otherwise it explains what to run.
func ensureBrowser(ctx context.Context, qs quote.Settings) (*quote.Live, error) {
	checkCtx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	_, err := browse.Ready(checkCtx)
	cancel()
	if err == nil {
		return qs.LiveLookup()
	}
	interactive := isatty.IsTerminal(os.Stdin.Fd()) && isatty.IsTerminal(os.Stderr.Fd())
	noUV := browse.IsNoUV(err)
	what := "the Camoufox browser (~2.4 GB, once)"
	hint, runnable := "vramcalc --browser-setup", true
	if noUV {
		var cmd string
		if cmd, runnable = browse.UVInstallHint(); !runnable {
			hint = cmd + ", then vramcalc --browser-setup"
		}
		what = "uv (brew install uv) and " + what
	}
	if !interactive || !runnable {
		// Nobody to ask, or nothing this program can install: quote without
		// the browser and say so.
		fmt.Fprintf(os.Stderr, "The browser the model drives is not installed (%v): quoting with the model's own estimates.\nFor prices read from the shops, run once: %s\n", err, hint)
		return nil, nil
	}
	fmt.Fprintf(os.Stderr, "The model drives a real browser to read prices. It needs %s, which is not installed.\nInstall now? [y] install  [n] quote with model estimates  [q] quit: ", what)
	var ans string
	fmt.Fscanln(os.Stdin, &ans)
	switch strings.ToLower(strings.TrimSpace(ans)) {
	case "y", "yes":
	case "n", "no":
		fmt.Fprintln(os.Stderr, "Quoting with model estimates.")
		return nil, nil
	default:
		return nil, errors.New("cancelled")
	}
	if noUV {
		fmt.Fprintln(os.Stderr, "Installing uv with Homebrew…")
		if err := browse.InstallUV(ctx, os.Stderr); err != nil {
			return nil, err
		}
	}
	if err := browserSetup(); err != nil {
		return nil, err
	}
	return qs.LiveLookup()
}

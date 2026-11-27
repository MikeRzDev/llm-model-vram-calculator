// Command vramcalc estimates how much VRAM / RAM a Hugging Face LLM needs.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"

	"github.com/mattn/go-isatty"

	"vramcalc/internal/calc"
	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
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
	noUnified                                 bool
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
	fs.StringVar(&o.kvType, "kv-type", "f16", "KV cache type: f16, bf16, f32, q8_0, fp8, q5_1, q5_0, q4_1, q4_0")
	fs.IntVar(&o.parallel, "parallel", 1, "concurrent sequences (llama.cpp -np / vLLM max-num-seqs)")
	fs.IntVar(&o.ubatch, "ubatch", 512, "physical batch size (llama.cpp -ub), affects the compute buffer")
	fs.Float64Var(&o.vram, "vram", -1, "total GPU memory in GiB (default: auto-detect; 0 = no GPU)")
	fs.Float64Var(&o.ram, "ram", -1, "system RAM in GiB (default: auto-detect)")
	fs.IntVar(&o.gpus, "gpus", 0, "number of GPUs (default: auto-detect)")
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

	settings, err := buildSettings(o)
	if err != nil {
		fail(err)
	}
	client := hf.NewClient(o.token)

	if !o.jsonOut && !o.plain {
		if err := tui.Run(tui.Config{URL: url, Client: client, Settings: settings, Quant: o.quant, Rev: o.rev}); err != nil {
			fail(err)
		}
		return
	}
	if url == "" {
		fail(errors.New("a model URL is required with --json/--plain"))
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := runBatch(ctx, client, url, o, settings); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "vramcalc:", err)
	os.Exit(1)
}

// ParseTokens parses "8192", "32k", "1m".
func parseTokens(s string) (int, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	mult := 1
	switch {
	case strings.HasSuffix(s, "k"):
		mult, s = 1024, strings.TrimSuffix(s, "k")
	case strings.HasSuffix(s, "m"):
		mult, s = 1024*1024, strings.TrimSuffix(s, "m")
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil || f <= 0 {
		return 0, fmt.Errorf("invalid context length %q", s)
	}
	return int(f * float64(mult)), nil
}

func buildSettings(o options) (calc.Settings, error) {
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
	manual := false
	if o.ram >= 0 {
		h.RAM = int64(o.ram * hw.GB)
		manual = true
		if h.Unified && o.vram < 0 {
			h.VRAM = hw.MetalBudget(h.RAM)
		}
	}
	if o.vram >= 0 {
		h.VRAM = int64(o.vram * hw.GB)
		manual = true
		if h.VRAM > 0 && h.GPUs == 0 {
			h.GPUs = 1
		}
		if h.VRAM == 0 {
			h.GPUs = 0
			h.Unified = false
		}
	}
	if o.gpus > 0 {
		h.GPUs = o.gpus
		manual = true
	}
	if manual {
		h.Source = "manual"
		if o.vram >= 0 {
			h.GPUName = ""
		}
	}
	s := calc.Settings{
		Context: ctxLen, Parallel: o.parallel, KVType: kvt, UBatch: o.ubatch,
		KVOverride: o.kvPerToken, HW: h, GPUOverhead: int64(o.overhead * hw.GB),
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
	applyExtras(repo, o, &s)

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
	default:
		variants = repo.Variants
	}
	var results []calc.Result
	for _, v := range variants {
		if err := repo.Load(ctx, v, func(stage string, done, total int) {
			progress(stage+" ("+v.Name+")", done, total)
		}); err != nil {
			if tty {
				fmt.Fprintln(os.Stderr)
			}
			return err
		}
		in := calc.Input{Repo: repo, Variant: v, Arch: repo.ArchFor(v)}
		results = append(results, calc.Run(in, s))
	}
	if tty {
		fmt.Fprint(os.Stderr, "\r\033[K")
	}

	if o.jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if len(results) == 1 {
			return enc.Encode(results[0])
		}
		return enc.Encode(results)
	}
	if len(results) == 1 {
		report.Detail(os.Stdout, results[0])
	} else {
		report.Summary(os.Stdout, results)
	}
	return nil
}

func applyExtras(repo *source.Repo, o options, s *calc.Settings) {
	if o.mmproj {
		if ms := repo.ExtrasOf(source.ExtraMMProj); len(ms) > 0 {
			e := ms[len(ms)-1] // largest (usually F16/BF16)
			s.MMProj = &e
		}
	}
	if o.draft {
		if ds := repo.ExtrasOf(source.ExtraDraft); len(ds) > 0 {
			e := ds[0] // smallest
			s.Draft = &e
		}
	}
	if o.lookup != "" {
		for _, e := range repo.ExtrasOf(source.ExtraLookup) {
			if strings.Contains(strings.ToUpper(e.Name), strings.ToUpper(o.lookup)) {
				e := e
				s.LookupAlt = &e
				break
			}
		}
	}
}

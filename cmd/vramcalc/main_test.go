package main

import (
	"math"
	"strings"
	"testing"

	"vramcalc/internal/calc"
	"vramcalc/internal/hw"
	"vramcalc/internal/source"
)

// flags are the options as they stand when no flag is given.
func flags(set func(*options)) options {
	o := options{ctx: "8k", kvType: "f16", parallel: 1, ubatch: 512, vram: -1, ram: -1, overhead: 0.5}
	set(&o)
	return o
}

func TestParseTokens(t *testing.T) {
	for in, want := range map[string]int{"8192": 8192, "32k": 32768, " 1M ": 1 << 20, "1.5k": 1536} {
		if n, err := parseTokens(in); err != nil || n != want {
			t.Errorf("parseTokens(%q) = %d, %v, want %d", in, n, err, want)
		}
	}
	for _, in := range []string{"", "0", "-1", "k", "nan", "inf", "1e300", "12 bananas"} {
		if n, err := parseTokens(in); err == nil || !strings.Contains(err.Error(), `"`+in+`"`) {
			t.Errorf("parseTokens(%q) = %d, %v, want an error quoting it", in, n, err)
		}
	}
}

// --vram is the memory of one card and --gpus how many there are.
func TestBuildSettingsHardware(t *testing.T) {
	const G = hw.GB
	for name, c := range map[string]struct {
		o    options
		want hw.Hardware
	}{
		"one card": {flags(func(o *options) { o.vram, o.ram, o.noUnified = 24, 64, true }),
			hw.Hardware{VRAM: 24 * G, GPUs: 1, RAM: 64 * G}},
		"two cards": {flags(func(o *options) { o.vram, o.gpus, o.ram = 24, 2, 64 }),
			hw.Hardware{VRAM: 48 * G, GPUs: 2, RAM: 64 * G}},
		"no GPU": {flags(func(o *options) { o.vram, o.ram = 0, 32 }),
			hw.Hardware{RAM: 32 * G}},
		"a Mac": {flags(func(o *options) { o.unified, o.vram, o.ram = true, 48, 64 }),
			hw.Hardware{VRAM: 48 * G, GPUs: 1, RAM: 64 * G, Unified: true}},
	} {
		s, err := buildSettings(c.o)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		got := s.HW
		if got.Unified {
			got.GPUs = max(got.GPUs, 1) // 0 where nothing was detected; one pool either way
		}
		c.want.Source = "manual"
		if got != c.want {
			t.Errorf("%s: %+v, want %+v", name, got, c.want)
		}
	}
}

func TestBuildSettingsRefuses(t *testing.T) {
	for name, set := range map[string]func(*options){
		"--ctx":                    func(o *options) { o.ctx = "lots" },
		"cache type":               func(o *options) { o.kvType = "q9" },
		"--what-if":                func(o *options) { o.whatIf = "Q9" },
		"--unified":                func(o *options) { o.unified, o.gpus = true, 2 },
		"--ram must":               func(o *options) { o.ram = 0 },
		"--vram, --gpu-overhead":   func(o *options) { o.vram = -3 },
		"--parallel is":            func(o *options) { o.parallel = 0 },
		"--ubatch is":              func(o *options) { o.ubatch = 0 },
		"--gpu-bw, --ram-bw":       func(o *options) { o.gpuBW = -1 },
		"--vram: NaN":              func(o *options) { o.vram = math.NaN() },
		"--ram: +Inf":              func(o *options) { o.ram = math.Inf(1) },
		"--vram: 1e+18":            func(o *options) { o.vram = 1e18 },
		"--kv-bytes-per-token: Na": func(o *options) { o.kvPerToken = math.NaN() },
	} {
		want := map[string]string{"--ctx": "context length", "cache type": "KV cache type"}[name]
		if want == "" {
			want = name
		}
		if _, err := buildSettings(flags(set)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

// A file asked for and not there is said, not skipped in silence.
func TestApplyExtras(t *testing.T) {
	o := flags(func(o *options) { o.mmproj, o.draft, o.lookup = true, true, "q6" })
	var s calc.Settings
	if got := applyExtras(&source.Repo{}, o, &s); len(got) != 3 || s.MMProj != nil || s.Draft != nil || s.LookupAlt != nil {
		t.Errorf("empty repo: %q, %+v", got, s)
	}
	repo := &source.Repo{Extras: []source.Extra{ // sorted by size, as source leaves them
		{Kind: source.ExtraDraft, Name: "small"}, {Kind: source.ExtraDraft, Name: "large"},
		{Kind: source.ExtraLookup, Name: "Q4_K"}, {Kind: source.ExtraLookup, Name: "Q6_K"},
		{Kind: source.ExtraMMProj, Name: "BF16"}, {Kind: source.ExtraMMProj, Name: "F32"}}}
	if got := applyExtras(repo, o, &s); len(got) != 0 || s.MMProj.Name != "F32" || s.Draft.Name != "small" || s.LookupAlt.Name != "Q6_K" {
		t.Errorf("%q, %+v", got, s)
	}
	s, o.lookup = calc.Settings{}, "Q8"
	if got := applyExtras(repo, o, &s); len(got) != 1 || !strings.Contains(got[0], "Q4_K, Q6_K") || s.LookupAlt != nil {
		t.Errorf("no such table: %q", got)
	}
}

// Only a run that prints nothing but an estimate may skip the quote setup.
func TestEstimateOnly(t *testing.T) {
	for name, c := range map[string]struct {
		set  func(*options)
		want bool
	}{
		"plain":         {func(o *options) { o.plain = true }, true},
		"speed":         {func(o *options) { o.speed = true }, true},
		"TUI":           {func(*options) {}, false},
		"quote":         {func(o *options) { o.plain, o.quoteCountry = true, "MX" }, false},
		"save":          {func(o *options) { o.jsonOut, o.saveLLM = true, true }, false},
		"list models":   {func(o *options) { o.jsonOut, o.llmModels = true, true }, false},
		"browser setup": {func(o *options) { o.plain, o.browserSetup = true, true }, false},
	} {
		if got := estimateOnly(flags(c.set)); got != c.want {
			t.Errorf("%s: %v, want %v", name, got, c.want)
		}
	}
}

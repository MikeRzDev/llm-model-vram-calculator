package tui

import (
	"fmt"
	"strconv"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"vramcalc/internal/calc"
	"vramcalc/internal/estimate"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/report"
	"vramcalc/internal/source"
)

// control is one adjustable row on the results screen.
type control struct {
	label     string
	value     string
	hint      string
	step      func(dir int) tea.Cmd // nil: not steppable
	set       func(s string) error  // nil: not editable
	editValue string
	action    func() tea.Cmd // runs on enter (buttons)
	secret    bool           // mask the edit box
}

// stepIn moves cur to the next/previous value in steps.
func stepIn(steps []float64, cur float64, dir int) float64 {
	if dir > 0 {
		for _, s := range steps {
			if s > cur+1e-9 {
				return s
			}
		}
		return steps[len(steps)-1]
	}
	for i := len(steps) - 1; i >= 0; i-- {
		if steps[i] < cur-1e-9 {
			return steps[i]
		}
	}
	return steps[0]
}

func cycle(i, n, dir int) int { return ((i+dir)%n + n) % n }

// ctxSteps are the context stops: powers of two up to limit, with the
// trained length as a stop of its own when YaRN reaches past it.
func ctxSteps(limit, trained int) []float64 {
	var out []float64
	for c := 512; c < limit; c *= 2 {
		if trained < limit && c > trained && (len(out) == 0 || out[len(out)-1] < float64(trained)) {
			out = append(out, float64(trained))
		}
		out = append(out, float64(c))
	}
	return append(out, float64(limit))
}

func parseGiB(s string) (float64, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	mult := 1.0
	switch {
	case strings.HasSuffix(s, "tb"), strings.HasSuffix(s, "t"):
		mult, s = 1024, strings.TrimRight(s, "tb")
	case strings.HasSuffix(s, "gib"), strings.HasSuffix(s, "gb"), strings.HasSuffix(s, "g"):
		s = strings.TrimRight(s, "gib")
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if f *= mult; err != nil || !(f >= 0 && f <= 1<<20) { // NaN fails both; 1 PiB is plenty
		return 0, fmt.Errorf("invalid size %q (GiB)", s)
	}
	return f, nil
}

func parseTokens(s string) (int, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	mult := 1
	switch {
	case strings.HasSuffix(s, "k"):
		mult, s = 1024, strings.TrimSuffix(s, "k")
	case strings.HasSuffix(s, "m"):
		mult, s = 1<<20, strings.TrimSuffix(s, "m")
	}
	f, err := strconv.ParseFloat(s, 64)
	if f *= float64(mult); err != nil || !(f >= 1 && f <= 1<<31) { // NaN fails both
		return 0, fmt.Errorf("invalid context %q", s)
	}
	return int(f), nil
}

func gib(b int64) float64 { return float64(b) / hw.GB }

func fmtGiB(b int64) string {
	g := gib(b)
	if g == float64(int64(g)) {
		return fmt.Sprintf("%.0f GiB", g)
	}
	return fmt.Sprintf("%.1f GiB", g)
}

func (m *appModel) controls() []control {
	if m.repo == nil {
		return []control{{label: "—"}}
	}
	v := m.repo.Variants[m.variant]
	arch := m.repo.ArchFor(v)
	s := &m.settings
	var cs []control

	// Variant.
	vs := m.repo.Variants
	vc := control{label: "Variant", value: fmt.Sprintf("%s  (%s)", v.Name, report.Bytes(v.Bytes))}
	if len(vs) > 1 {
		vc.hint = fmt.Sprintf("%d/%d", m.variant+1, len(vs))
		vc.step = func(dir int) tea.Cmd { return m.startLoad(cycle(m.variant, len(vs), dir)) }
		vc.set = func(q string) error {
			nv, err := m.repo.FindVariant(q)
			if err != nil {
				return err
			}
			m.pendingCmd = m.startLoad(indexOf(vs, nv))
			return nil
		}
		vc.editValue = v.Name
	}
	cs = append(cs, vc)

	// What-if quantization (checkpoints only).
	if v.Format != source.FormatGGUF {
		val := "as stored"
		if m.quantIdx > 0 {
			p := estimate.QuantPresets[m.quantIdx-1]
			val = fmt.Sprintf("%s (~%.2g bpw)", p.Name, p.BPW)
		}
		cs = append(cs, control{label: "What-if quant", value: val, hint: "re-quantize",
			step: func(dir int) tea.Cmd {
				m.quantIdx = cycle(m.quantIdx, len(estimate.QuantPresets)+1, dir)
				return nil
			}})
	}

	// Context.
	limit, trained := calc.ContextCeiling(arch), calc.MaxContextLimit(arch)
	hint := "max " + report.Tokens(limit)
	if limit > trained {
		hint = "max " + report.Tokens(trained) + ", " + report.Tokens(limit) + " with YaRN"
	}
	cs = append(cs, control{label: "Context", value: report.Tokens(s.Context) + " tokens", hint: hint,
		step: func(dir int) tea.Cmd {
			s.Context = int(stepIn(ctxSteps(limit, trained), float64(s.Context), dir))
			return nil
		},
		set: func(x string) error {
			n, err := parseTokens(x)
			if err != nil {
				return err
			}
			if n > limit {
				n = limit
			}
			s.Context = n
			return nil
		}, editValue: report.Tokens(s.Context)})

	// KV type.
	kvIdx := 0
	for i, n := range estimate.CycleKVTypes {
		if n == s.KVType.Name {
			kvIdx = i
		}
	}
	cs = append(cs, control{label: "KV cache type", value: s.KVType.Name,
		step: func(dir int) tea.Cmd {
			t, _ := estimate.LookupKVType(estimate.CycleKVTypes[cycle(kvIdx, len(estimate.CycleKVTypes), dir)])
			s.KVType = t
			return nil
		},
		set: func(x string) error {
			t, err := estimate.LookupKVType(x)
			if err == nil {
				s.KVType = t
			}
			return err
		}, editValue: s.KVType.Name})

	// Parallel sequences: users served at once, each with its own context.
	parHint := "at once (-np)"
	if r := m.result; r != nil && r.MaxParAny > 0 {
		parHint = fmt.Sprintf("up to %d fit", r.MaxParAny)
	}
	cs = append(cs, control{label: "Parallel users", value: strconv.Itoa(s.Parallel), hint: parHint,
		step: func(dir int) tea.Cmd {
			s.Parallel = int(m.nudge(float64(s.Parallel), 1, calc.MaxParallel, dir))
			return nil
		},
		set: func(x string) error {
			n, err := strconv.Atoi(strings.TrimSpace(x))
			if err != nil || n < 1 {
				return fmt.Errorf("invalid number of parallel users %q", x)
			}
			s.Parallel = n
			return nil
		}, editValue: strconv.Itoa(s.Parallel)})

	// Memory model.
	memVal := "discrete GPU"
	switch {
	case s.HW.Unified:
		memVal = "unified (Mac)"
	case s.HW.VRAM == 0:
		memVal = "CPU only"
	}
	cs = append(cs, control{label: "Memory", value: memVal,
		step: func(dir int) tea.Cmd {
			// discrete -> unified -> cpu -> discrete
			switch {
			case !s.HW.Unified && s.HW.VRAM > 0:
				s.HW.Unified = true
				s.HW.VRAM = hw.MetalBudget(s.HW.RAM)
				s.HW.GPUs = 1
				m.vramAuto = true
			case s.HW.Unified:
				s.HW.Unified = false
				s.HW.VRAM = 0
				s.HW.GPUs = 0
			default:
				s.HW.VRAM = 24 * hw.GB
				s.HW.GPUs = 1
			}
			s.HW.GPUName = ""
			return nil
		}})

	// VRAM is set per GPU, the way cards are sold; the GPU count multiplies
	// it. (Apple Silicon has one pool: the GPU's working-set limit.)
	nGPU := max(s.HW.GPUs, 1)
	perGPU := s.HW.PerGPU()
	if s.HW.VRAM > 0 || !s.HW.Unified {
		label := "VRAM per GPU"
		hint := ""
		switch {
		case s.HW.Unified:
			label = "GPU memory limit"
			hint = "Metal working set"
		case nGPU > 1:
			hint = fmt.Sprintf("× %d = %s", nGPU, fmtGiB(s.HW.VRAM))
		}
		setPer := func(g float64) {
			s.HW.VRAM = int64(g*hw.GB) * int64(nGPU)
			m.vramAuto = false
			m.fixGPUs() // a card of another size is another card
		}
		cs = append(cs, control{label: label, value: fmtGiB(perGPU), hint: hint,
			step: func(dir int) tea.Cmd {
				setPer(m.nudge(gib(perGPU), 0, 8192, dir))
				return nil
			},
			set: func(x string) error {
				g, err := parseGiB(x)
				if err != nil {
					return err
				}
				setPer(g)
				return nil
			}, editValue: strconv.FormatFloat(gib(perGPU), 'f', -1, 64)})
	}
	if !s.HW.Unified && s.HW.VRAM > 0 {
		cs = append(cs, control{label: "GPUs", value: strconv.Itoa(nGPU), hint: fmtGiB(s.HW.VRAM) + " in total",
			step: func(dir int) tea.Cmd {
				s.HW.SetGPUs(max(1, nGPU+dir), perGPU)
				return nil
			},
			set: func(x string) error {
				n, err := strconv.Atoi(strings.TrimSpace(x))
				if err != nil || n < 1 {
					return fmt.Errorf("invalid GPU count %q", x)
				}
				s.HW.SetGPUs(n, perGPU)
				return nil
			}, editValue: strconv.Itoa(nGPU)})
	}

	// RAM.
	ramLabel := "System RAM"
	if s.HW.Unified {
		ramLabel = "Unified memory"
	}
	cs = append(cs, control{label: ramLabel, value: fmtGiB(s.HW.RAM),
		step: func(dir int) tea.Cmd {
			s.HW.RAM = int64(m.nudge(gib(s.HW.RAM), 1, 16384, dir) * hw.GB)
			m.syncUnified()
			return nil
		},
		set: func(x string) error {
			g, err := parseGiB(x)
			if err != nil {
				return err
			}
			s.HW.RAM = int64(g * hw.GB)
			m.syncUnified()
			return nil
		}, editValue: strconv.FormatFloat(gib(s.HW.RAM), 'f', -1, 64)})

	// Extras.
	extra := func(label string, kind source.ExtraKind, idx *int, offLabel string) {
		es := m.repo.ExtrasOf(kind)
		if len(es) == 0 {
			return
		}
		val := offLabel
		if *idx > 0 && *idx <= len(es) {
			val = fmt.Sprintf("%s (%s)", shorten(es[*idx-1].Name, 30), report.Bytes(es[*idx-1].Bytes))
		}
		cs = append(cs, control{label: label, value: val,
			step: func(dir int) tea.Cmd {
				*idx = cycle(*idx, len(es)+1, dir)
				return nil
			}})
	}
	// Memory bandwidth, which decides the generation speed. A GPU or Apple
	// chip the tool knows brings its own figure; otherwise the row shows the
	// assumption it runs on, to be replaced with the real one.
	{
		mc, assumed := calc.YourMachine(s.HW, 0, 0)
		bw := func(label string, dst *float64, auto float64, guess bool) {
			val, hint := fmt.Sprintf("%.0f GB/s", auto), "from chip"
			if guess {
				hint = "assumed"
			}
			if *dst > 0 {
				val, hint = fmt.Sprintf("%.0f GB/s", *dst), "yours"
			}
			cs = append(cs, control{label: label, value: val, hint: hint,
				step: func(dir int) tea.Cmd {
					cur := *dst
					if cur == 0 {
						cur = auto // start from the looked-up figure
					}
					*dst = m.nudge(cur, 0, 10000, dir)
					return nil
				},
				set: func(x string) error {
					f, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(strings.ToLower(x), "gb/s")), 64)
					if err != nil || !(f >= 0 && f <= 1<<20) {
						return fmt.Errorf("invalid bandwidth %q (GB/s)", x)
					}
					*dst = f
					return nil
				}, editValue: strconv.FormatFloat(*dst, 'f', -1, 64)})
		}
		ramGuess := strings.Contains(assumed, "DDR5")
		switch {
		case s.HW.Unified:
			bw("Memory bandwidth", &s.GPUBW, mc.RAMBW, strings.Contains(assumed, "unified memory"))
		case s.HW.VRAM > 0:
			bw("GPU bandwidth", &s.GPUBW, mc.GPUBW, strings.Contains(assumed, "GB/s GPU"))
			bw("RAM bandwidth", &s.RAMBW, mc.RAMBW, ramGuess)
		default:
			bw("RAM bandwidth", &s.RAMBW, mc.RAMBW, ramGuess)
		}
	}

	extra("Vision projector", source.ExtraMMProj, &m.mmproj, "off")
	extra("Draft model", source.ExtraDraft, &m.draft, "off")
	if v.Weights != nil && v.Weights.Groups[model.GroupLookup].Bytes > 0 {
		extra("Engram/PLE table", source.ExtraLookup, &m.lookup, "as in variant")
	}
	return cs
}

func (m *appModel) fixGPUs() {
	h := &m.settings.HW
	if h.VRAM == 0 {
		h.GPUs = 0
	} else if h.GPUs == 0 {
		h.GPUs = 1
	}
	h.GPUName = ""
}

func (m *appModel) syncUnified() {
	h := &m.settings.HW
	if h.Unified && m.vramAuto {
		h.VRAM = hw.MetalBudget(h.RAM)
	}
	h.GPUName = ""
}

func shorten(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

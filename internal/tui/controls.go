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

var (
	vramSteps = []float64{0, 4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 40, 48, 64, 72, 80, 96, 128, 141, 160, 180, 192, 256, 288, 320, 384, 512, 640, 768, 1024, 1152, 1536, 2048}
	ramSteps  = []float64{8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}
)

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

func ctxSteps(limit int) []float64 {
	var out []float64
	for c := 512; c < limit; c *= 2 {
		out = append(out, float64(c))
	}
	out = append(out, float64(limit))
	return out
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
	if err != nil || f < 0 {
		return 0, fmt.Errorf("invalid size %q (GiB)", s)
	}
	return f * mult, nil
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
	if err != nil || f < 1 {
		return 0, fmt.Errorf("invalid context %q", s)
	}
	return int(f * float64(mult)), nil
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
	limit := calc.MaxContextLimit(arch)
	cs = append(cs, control{label: "Context", value: report.Tokens(s.Context) + " tokens", hint: "max " + report.Tokens(limit),
		step: func(dir int) tea.Cmd {
			s.Context = int(stepIn(ctxSteps(limit), float64(s.Context), dir))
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

	// Parallel sequences.
	cs = append(cs, control{label: "Parallel seqs", value: strconv.Itoa(s.Parallel),
		step: func(dir int) tea.Cmd {
			s.Parallel = max(1, s.Parallel+dir)
			return nil
		},
		set: func(x string) error {
			n, err := strconv.Atoi(strings.TrimSpace(x))
			if err != nil || n < 1 {
				return fmt.Errorf("invalid parallel count %q", x)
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

	// VRAM / GPU limit.
	if s.HW.VRAM > 0 || !s.HW.Unified {
		label := "GPU VRAM (total)"
		hint := ""
		if s.HW.Unified {
			label = "GPU memory limit"
			hint = "Metal working set"
		}
		cs = append(cs, control{label: label, value: fmtGiB(s.HW.VRAM), hint: hint,
			step: func(dir int) tea.Cmd {
				s.HW.VRAM = int64(stepIn(vramSteps, gib(s.HW.VRAM), dir) * hw.GB)
				m.vramAuto = false
				m.fixGPUs()
				return nil
			},
			set: func(x string) error {
				g, err := parseGiB(x)
				if err != nil {
					return err
				}
				s.HW.VRAM = int64(g * hw.GB)
				m.vramAuto = false
				m.fixGPUs()
				return nil
			}, editValue: strconv.FormatFloat(gib(s.HW.VRAM), 'f', -1, 64)})
	}
	if !s.HW.Unified && s.HW.VRAM > 0 {
		cs = append(cs, control{label: "GPUs", value: strconv.Itoa(max(s.HW.GPUs, 1)), hint: "overhead per GPU",
			step: func(dir int) tea.Cmd {
				s.HW.GPUs = max(1, s.HW.GPUs+dir)
				return nil
			},
			set: func(x string) error {
				n, err := strconv.Atoi(strings.TrimSpace(x))
				if err != nil || n < 1 {
					return fmt.Errorf("invalid GPU count %q", x)
				}
				s.HW.GPUs = n
				return nil
			}, editValue: strconv.Itoa(max(s.HW.GPUs, 1))})
	}

	// RAM.
	ramLabel := "System RAM"
	if s.HW.Unified {
		ramLabel = "Unified memory"
	}
	cs = append(cs, control{label: ramLabel, value: fmtGiB(s.HW.RAM),
		step: func(dir int) tea.Cmd {
			s.HW.RAM = int64(stepIn(ramSteps, gib(s.HW.RAM), dir) * hw.GB)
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
	// Bandwidth for the speed estimate (only while the speed panel shows).
	if m.showSpeed {
		mc, _ := calc.YourMachine(s.HW, s.GPUBW, s.RAMBW)
		bw := func(label string, dst *float64, auto float64) {
			val := fmt.Sprintf("auto (%.0f GB/s)", auto)
			if *dst > 0 {
				val = fmt.Sprintf("%.0f GB/s", *dst)
			}
			cs = append(cs, control{label: label, value: val, hint: "e to set, 0 = auto",
				set: func(x string) error {
					f, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimSuffix(strings.ToLower(x), "gb/s")), 64)
					if err != nil || f < 0 {
						return fmt.Errorf("invalid bandwidth %q (GB/s)", x)
					}
					*dst = f
					return nil
				}, editValue: strconv.FormatFloat(*dst, 'f', -1, 64)})
		}
		switch {
		case s.HW.Unified:
			bw("Memory bandwidth", &s.GPUBW, mc.RAMBW)
		case s.HW.VRAM > 0:
			bw("GPU bandwidth", &s.GPUBW, mc.GPUBW)
			bw("RAM bandwidth", &s.RAMBW, mc.RAMBW)
		default:
			bw("RAM bandwidth", &s.RAMBW, mc.RAMBW)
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
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "…"
}

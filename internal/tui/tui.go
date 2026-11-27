// Package tui is the interactive Bubble Tea interface.
package tui

import (
	"context"
	"strings"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"

	"vramcalc/internal/calc"
	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/source"
)

// Config is the initial state passed from the CLI.
type Config struct {
	URL      string
	Client   *hf.Client
	Settings calc.Settings
	Quant    string
	Rev      string
}

type screen int

const (
	screenInput screen = iota
	screenLoading
	screenResults
)

type (
	progressMsg struct {
		stage       string
		done, total int
	}
	openedMsg struct {
		repo *source.Repo
		err  error
	}
	loadedMsg struct {
		v   *source.Variant
		err error
	}
)

type appModel struct {
	cfg    Config
	screen screen
	width  int
	height int

	input   textinput.Model
	edit    textinput.Model
	editing bool
	spin    spinner.Model
	err     string
	status  string

	progress progressMsg
	ch       chan tea.Msg
	cancel   context.CancelFunc

	repo     *source.Repo
	variant  int
	pending  int // variant being loaded
	settings calc.Settings
	quantIdx int // 0 = as stored, i+1 = estimate.QuantPresets[i]
	mmproj   int // 0 = off, i+1 = extras index
	draft    int
	lookup   int
	vramAuto bool // unified: GPU limit follows RAM

	focus      int
	showHelp   bool
	pendingCmd tea.Cmd // async work requested by a control's set()
	result     *calc.Result
}

// Run starts the TUI.
func Run(cfg Config) error {
	ti := textinput.New()
	ti.Placeholder = "https://huggingface.co/org/model  or  org/model"
	ti.Prompt = "  URL › "
	ti.CharLimit = 512
	ti.Width = 72
	ti.SetValue(cfg.URL)
	ti.Focus()

	ed := textinput.New()
	ed.Prompt = "› "
	ed.CharLimit = 32
	ed.Width = 16

	sp := spinner.New(spinner.WithSpinner(spinner.Dot))
	sp.Style = styleAccent

	m := appModel{cfg: cfg, input: ti, edit: ed, spin: sp, settings: cfg.Settings, width: 100, height: 40}
	m.vramAuto = cfg.Settings.HW.Unified && cfg.Settings.HW.VRAM == hw.MetalBudget(cfg.Settings.HW.RAM)
	if cfg.Settings.Quant != nil {
		for i, p := range estimate.QuantPresets {
			if p.Name == cfg.Settings.Quant.Name {
				m.quantIdx = i + 1
			}
		}
	}
	_, err := tea.NewProgram(m, tea.WithAltScreen()).Run()
	return err
}

func (m appModel) Init() tea.Cmd {
	cmds := []tea.Cmd{textinput.Blink}
	if strings.TrimSpace(m.cfg.URL) != "" {
		cmds = append(cmds, func() tea.Msg { return submitMsg{} })
	}
	return tea.Batch(cmds...)
}

type submitMsg struct{}

func listen(ch chan tea.Msg) tea.Cmd {
	return func() tea.Msg {
		msg, ok := <-ch
		if !ok {
			return nil
		}
		return msg
	}
}

func (m *appModel) startOpen() tea.Cmd {
	ref, err := hf.ParseURL(m.input.Value())
	if err != nil {
		m.err = err.Error()
		return nil
	}
	if m.cfg.Rev != "" {
		ref.Revision = m.cfg.Rev
	}
	if m.cancel != nil {
		m.cancel()
	}
	ctx, cancel := context.WithCancel(context.Background())
	m.cancel = cancel
	m.err = ""
	m.screen = screenLoading
	m.progress = progressMsg{stage: "Connecting to Hugging Face"}
	ch := make(chan tea.Msg, 64)
	m.ch = ch
	client := m.cfg.Client
	go func() {
		defer close(ch)
		repo, err := source.Open(ctx, client, ref, func(stage string, done, total int) {
			select {
			case ch <- progressMsg{stage, done, total}:
			default:
			}
		})
		ch <- openedMsg{repo, err}
	}()
	return tea.Batch(listen(ch), m.spin.Tick)
}

func (m *appModel) startLoad(idx int) tea.Cmd {
	v := m.repo.Variants[idx]
	m.pending = idx
	if v.Loaded() {
		m.variant = idx
		m.recompute()
		return nil
	}
	m.screen = screenLoading
	m.progress = progressMsg{stage: "Reading headers of " + v.Name}
	ctx, cancel := context.WithCancel(context.Background())
	if m.cancel != nil {
		m.cancel()
	}
	m.cancel = cancel
	ch := make(chan tea.Msg, 64)
	m.ch = ch
	repo := m.repo
	go func() {
		defer close(ch)
		err := repo.Load(ctx, v, func(stage string, done, total int) {
			select {
			case ch <- progressMsg{stage + " · " + v.Name, done, total}:
			default:
			}
		})
		ch <- loadedMsg{v, err}
	}()
	return tea.Batch(listen(ch), m.spin.Tick)
}

func (m *appModel) recompute() {
	if m.repo == nil || len(m.repo.Variants) == 0 {
		return
	}
	v := m.repo.Variants[m.variant]
	if !v.Loaded() {
		return
	}
	s := m.settings
	s.Quant = nil
	if m.quantIdx > 0 && v.Format != source.FormatGGUF {
		p := estimate.QuantPresets[m.quantIdx-1]
		s.Quant = &p
	}
	pick := func(kind source.ExtraKind, i int) *source.Extra {
		es := m.repo.ExtrasOf(kind)
		if i <= 0 || i > len(es) {
			return nil
		}
		e := es[i-1]
		return &e
	}
	s.MMProj = pick(source.ExtraMMProj, m.mmproj)
	s.Draft = pick(source.ExtraDraft, m.draft)
	s.LookupAlt = pick(source.ExtraLookup, m.lookup)
	arch := m.repo.ArchFor(v)
	if lim := calc.MaxContextLimit(arch); s.Context > lim {
		s.Context = lim
		m.settings.Context = lim
	}
	r := calc.Run(calc.Input{Repo: m.repo, Variant: v, Arch: arch}, s)
	m.result = &r
}

func (m appModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		m.input.Width = min(90, max(20, msg.Width-14))
		return m, nil
	case submitMsg:
		return m, m.startOpen()
	case spinner.TickMsg:
		if m.screen != screenLoading {
			return m, nil
		}
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		return m, cmd
	case progressMsg:
		m.progress = msg
		return m, listen(m.ch)
	case openedMsg:
		if msg.err != nil {
			m.screen = screenInput
			m.err = msg.err.Error()
			return m, nil
		}
		m.repo = msg.repo
		m.variant, m.mmproj, m.draft, m.lookup, m.focus = 0, 0, 0, 0, 0
		m.result = nil
		idx := 0
		if m.cfg.Quant != "" {
			if v, err := m.repo.FindVariant(m.cfg.Quant); err == nil {
				idx = indexOf(m.repo.Variants, v)
			} else {
				m.status = err.Error()
			}
			m.cfg.Quant = ""
		} else if v := m.repo.PreferredVariant(); v != nil {
			idx = indexOf(m.repo.Variants, v)
		} else {
			idx = defaultVariant(m.repo)
		}
		return m, m.startLoad(idx)
	case loadedMsg:
		if msg.err != nil {
			if m.result == nil {
				m.screen = screenInput
				m.err = msg.err.Error()
				return m, nil
			}
			m.status = "load failed: " + msg.err.Error()
			m.screen = screenResults
			return m, nil
		}
		m.variant = m.pending
		m.screen = screenResults
		m.recompute()
		return m, nil
	case tea.KeyMsg:
		return m.handleKey(msg)
	}
	if m.screen == screenInput {
		var cmd tea.Cmd
		m.input, cmd = m.input.Update(msg)
		return m, cmd
	}
	return m, nil
}

func indexOf(vs []*source.Variant, v *source.Variant) int {
	for i, x := range vs {
		if x == v {
			return i
		}
	}
	return 0
}

// defaultVariant picks a sensible starting quant: Q4_K_M-like if present,
// else the checkpoint, else the middle one.
func defaultVariant(r *source.Repo) int {
	prefs := []string{"Q4_K_M", "Q4_K_XL", "Q4_K_S", "Q4_0", "IQ4_XS", "MXFP4"}
	for _, p := range prefs {
		for i, v := range r.Variants {
			if strings.EqualFold(strings.TrimPrefix(strings.ToUpper(v.Name), "UD-"), p) {
				return i
			}
		}
	}
	for i, v := range r.Variants {
		if v.Format != source.FormatGGUF {
			return i
		}
	}
	return len(r.Variants) / 2
}

func (m appModel) handleKey(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	if k.String() == "ctrl+c" {
		if m.cancel != nil {
			m.cancel()
		}
		return m, tea.Quit
	}
	switch m.screen {
	case screenInput:
		switch k.String() {
		case "enter":
			return m, m.startOpen()
		case "esc":
			if m.result != nil {
				m.screen = screenResults
				return m, nil
			}
			return m, tea.Quit
		}
		var cmd tea.Cmd
		m.input, cmd = m.input.Update(k)
		return m, cmd
	case screenLoading:
		switch k.String() {
		case "esc", "q":
			if m.cancel != nil {
				m.cancel()
			}
			if m.result != nil && m.repo != nil {
				m.screen = screenResults
			} else {
				m.screen = screenInput
			}
		}
		return m, nil
	}

	// Results screen.
	if m.editing {
		switch k.String() {
		case "enter":
			ctl := m.controls()[m.focus]
			if ctl.set != nil {
				if err := ctl.set(m.edit.Value()); err != nil {
					m.status = err.Error()
				} else {
					m.status = ""
				}
			}
			m.editing = false
			if cmd := m.pendingCmd; cmd != nil {
				m.pendingCmd = nil
				return m, cmd
			}
			m.recompute()
			return m, nil
		case "esc":
			m.editing = false
			return m, nil
		}
		var cmd tea.Cmd
		m.edit, cmd = m.edit.Update(k)
		return m, cmd
	}
	ctls := m.controls()
	switch k.String() {
	case "q":
		return m, tea.Quit
	case "?":
		m.showHelp = !m.showHelp
	case "b", "esc", "u":
		m.screen = screenInput
		m.input.Focus()
		m.input.CursorEnd()
	case "up", "k", "shift+tab":
		m.focus = (m.focus - 1 + len(ctls)) % len(ctls)
	case "down", "j", "tab":
		m.focus = (m.focus + 1) % len(ctls)
	case "left", "h", "-":
		if c := ctls[m.focus]; c.step != nil {
			return m, m.applyStep(c, -1)
		}
	case "right", "l", "+", "=":
		if c := ctls[m.focus]; c.step != nil {
			return m, m.applyStep(c, +1)
		}
	case "e", "enter":
		if c := ctls[m.focus]; c.set != nil {
			m.editing = true
			m.edit.SetValue(c.editValue)
			m.edit.CursorEnd()
			return m, m.edit.Focus()
		}
	}
	return m, nil
}

func (m *appModel) applyStep(c control, dir int) tea.Cmd {
	cmd := c.step(dir)
	m.status = ""
	if cmd == nil {
		m.recompute()
	}
	return cmd
}

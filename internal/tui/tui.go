// Package tui is the interactive Bubble Tea interface.
package tui

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"

	"vramcalc/internal/calc"
	"vramcalc/internal/estimate"
	"vramcalc/internal/hf"
	"vramcalc/internal/hw"
	"vramcalc/internal/quote"
	"vramcalc/internal/report"
	"vramcalc/internal/source"
)

// Config is the initial state passed from the CLI.
type Config struct {
	URL      string
	Client   *hf.Client
	Settings calc.Settings
	Quant    string
	Rev      string
	// Machine quotes with the user's own model.
	Quote        quote.Settings
	QuoteTimeout time.Duration
	Setup        bool // open the model setup screen first
}

type screen int

const (
	screenInput screen = iota
	screenLoading
	screenResults
	screenSetup // model setup for quotes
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
	quoteDoneMsg struct {
		q   *quote.Quote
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
	showMin    bool    // bottom panel: minimum hardware instead of fit
	showSpeed  bool    // bottom panel: tokens/s estimate
	pendingCmd tea.Cmd // async work requested by a control's set()

	// Quote screen.
	askCountry  bool // the edit box asks for the quote country
	showQuote   bool
	quoting     bool
	quoteCancel context.CancelFunc
	quoteRes    *quote.Quote
	quoteErr    string
	quoteFor    string // what is being quoted
	quoteWith   string // backend name
	quoteScroll int

	// Model setup screen.
	setupBack   screen
	setupFocus  int
	setupNote   string
	setupSaved  string
	probing     bool
	probeInfo   string
	probeErr    string
	probeModels []string

	browserBusy       bool
	browserInstalling bool
	browserStatus     string
	browserErr        string
	offerInstall      bool   // the quote screen asks to install Camoufox
	pendingQuote      bool   // start the quote once the browser is ready
	skipLive          bool   // this quote without live prices
	installLine       string // last line of the install output
	installCh         chan string
	quoteStage        string      // live progress of the running quote
	quoteProg         chan string // progress lines from the quote goroutine
	result            *calc.Result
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
	if cfg.Setup {
		m.openSetup("")
	}
	m.vramAuto = cfg.Settings.HW.Unified && hw.IsDefaultMetalBudget(cfg.Settings.HW.RAM, cfg.Settings.HW.VRAM)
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
	if m.cfg.Quote.LivePrices.Enabled {
		cmds = append(cmds, browserCheckCmd()) // so a quote knows up front
	}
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
		if err == nil {
			// Draft models keep their own KV cache: read their headers too
			// (small files, read once per repo) so it can be sized.
			for _, e := range repo.ExtrasOf(source.ExtraDraft) {
				_, _ = repo.LoadExtraArch(ctx, e)
			}
		}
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
		if m.screen != screenLoading && !m.quoting && !m.probing && !m.browserInstalling && !m.browserBusy {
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
			idx = indexOf(m.repo.Variants, m.repo.DefaultVariant())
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
	case browserMsg:
		m.browserBusy, m.browserInstalling = false, false
		m.browserStatus, m.browserErr = msg.status, ""
		if msg.err != nil {
			m.browserErr, m.browserStatus = msg.err.Error(), ""
		}
		if m.pendingQuote {
			if msg.err == nil {
				m.pendingQuote, m.offerInstall = false, false
				return m, m.startQuote()
			}
			m.offerInstall = true
		}
		return m, nil
	case installLineMsg:
		if msg.ch != m.installCh {
			return m, nil
		}
		m.installLine = msg.s
		return m, listenInstall(msg.ch)
	case quoteStageMsg:
		if msg.ch != m.quoteProg {
			return m, nil // from an earlier quote
		}
		m.quoteStage = msg.s
		return m, listenStage(msg.ch)
	case probeMsg:
		m.probing = false
		m.probeInfo, m.probeErr = msg.info, ""
		if msg.err != nil {
			m.probeErr = msg.err.Error()
		}
		if len(msg.models) > 0 {
			m.probeModels = msg.models
		}
		return m, nil
	case quoteDoneMsg:
		m.quoting = false
		m.quoteRes, m.quoteErr = msg.q, ""
		if msg.err != nil {
			m.quoteErr = msg.err.Error()
		}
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

func (m appModel) handleKey(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	if k.String() == "ctrl+c" {
		if m.cancel != nil {
			m.cancel()
		}
		return m, tea.Quit
	}
	switch m.screen {
	case screenSetup:
		return m.handleSetupKey(k)
	case screenInput:
		switch k.String() {
		case "ctrl+s":
			m.openSetup("")
			return m, nil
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
	if m.askCountry {
		switch k.String() {
		case "enter":
			m.askCountry = false
			country := strings.TrimSpace(m.edit.Value())
			if country == "" {
				return m, nil
			}
			m.cfg.Quote.Country = country
			return m, m.beginQuote()
		case "esc":
			m.askCountry = false
			return m, nil
		}
		var cmd tea.Cmd
		m.edit, cmd = m.edit.Update(k)
		return m, cmd
	}
	if m.showQuote && (m.offerInstall || m.pendingQuote) {
		return m.handleOfferKey(k)
	}
	if m.showQuote {
		switch k.String() {
		case "q":
			if m.quoteCancel != nil {
				m.quoteCancel()
			}
			return m, tea.Quit
		case "esc", "p", "b":
			if m.quoting && m.quoteCancel != nil {
				m.quoteCancel()
				m.quoting = false
			}
			m.showQuote = false
		case "up", "k":
			m.quoteScroll = max(0, m.quoteScroll-1)
		case "down", "j":
			m.quoteScroll++
		case "pgup":
			m.quoteScroll = max(0, m.quoteScroll-10)
		case "pgdown", " ":
			m.quoteScroll += 10
		case "r":
			if !m.quoting {
				return m, m.beginQuote()
			}
		case "n":
			if !m.quoting {
				return m, m.askForCountry()
			}
		}
		return m, nil
	}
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
	case "m":
		m.showMin, m.showSpeed = !m.showMin, false
	case "t":
		m.showSpeed, m.showMin = !m.showSpeed, false
		m.focus = min(m.focus, len(m.controls())-1)
	case "s":
		m.openSetup("")
	case "p":
		if m.quoting || m.quoteRes != nil || m.quoteErr != "" {
			m.showQuote = true // the running or last quote
			return m, nil
		}
		return m, m.askForCountry()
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

// quoteTitle describes the config being quoted.
func (m appModel) quoteTitle() string {
	if m.result == nil {
		return ""
	}
	r := m.result
	return fmt.Sprintf("%s · %s · %s ctx × %d · KV %s", r.Repo, r.Variant, report.Tokens(r.Settings.Context), r.Settings.Parallel, r.Settings.KVType)
}

type quoteStageMsg struct {
	s  string
	ch chan string
}

func listenStage(ch chan string) tea.Cmd {
	return func() tea.Msg {
		s, ok := <-ch
		if !ok {
			return nil
		}
		return quoteStageMsg{s, ch}
	}
}

// askForCountry opens the country prompt for a quote.
func (m *appModel) askForCountry() tea.Cmd {
	l := m.cfg.Quote.LLM
	if l.Provider == "" && l.URL == "" || isHTTP(l.Provider) && l.URL == "" {
		m.openSetup("Set up the model that prices machines first: paste your endpoint, or pick claude / codex / grok.")
		return nil
	}
	m.askCountry = true
	m.edit.SetValue(m.cfg.Quote.Country)
	m.edit.CursorEnd()
	return m.edit.Focus()
}

// startQuote asks the configured model for a machine quote for the current
// result, in the background.
func (m *appModel) startQuote() tea.Cmd {
	if m.result == nil {
		return nil
	}
	llm, err := m.cfg.Quote.LLM.Resolve()
	var be quote.Backend
	if err == nil {
		be, err = quote.New(llm)
	}
	m.showQuote, m.quoteRes, m.quoteScroll = true, nil, 0
	if err != nil {
		m.quoteErr = err.Error()
		return nil
	}
	if m.quoteCancel != nil {
		m.quoteCancel()
	}
	ctx, cancel := context.WithTimeout(context.Background(), m.quoteTimeout())
	m.quoteCancel = cancel
	m.quoting, m.quoteErr, m.quoteWith = true, "", be.Name()
	live, err := m.cfg.Quote.LiveLookup()
	if m.skipLive {
		live, err = nil, nil
	}
	if err != nil {
		cancel()
		m.quoting, m.quoteErr = false, err.Error()
		return nil
	}
	prog := make(chan string, 16)
	m.quoteProg, m.quoteStage = prog, ""
	r := *m.result
	m.quoteFor = m.quoteTitle()
	req := quote.Request{Result: r, DiskBytes: m.repo.Variants[m.variant].Bytes, Country: m.cfg.Quote.Country, Currency: m.cfg.Quote.Currency,
		Buyer: m.cfg.Quote.Buyer, Live: live,
		Progress: func(s string) {
			select {
			case prog <- s:
			default:
			}
		}}
	return tea.Batch(listenStage(prog), func() tea.Msg {
		defer cancel()
		defer close(prog)
		q, err := quote.Run(ctx, be, req)
		if ctx.Err() == context.Canceled {
			err = nil // the user went back; drop silently
		}
		return quoteDoneMsg{q, err}
	}, m.spin.Tick)
}

func (m *appModel) applyStep(c control, dir int) tea.Cmd {
	cmd := c.step(dir)
	m.status = ""
	if cmd == nil {
		m.recompute()
	}
	return cmd
}

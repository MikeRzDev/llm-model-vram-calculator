package tui

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"vramcalc/internal/browse"
	"vramcalc/internal/quote"
)

// The model setup screen configures the bring-your-own model used for
// machine quotes. Every change is saved to the config file right away
// (except the API key, which lives only in this session).

type probeMsg struct {
	info   string
	models []string
	err    error
}

// browserMsg reports the Camoufox install state (after a check or install).
type browserMsg struct {
	status string
	err    error
}

var providerInfo = map[string]string{
	"openai":    "OpenAI-compatible endpoint",
	"anthropic": "Anthropic-compatible endpoint",
	"claude":    "Claude Code, headless",
	"codex":     "Codex CLI, headless",
	"grok":      "Grok CLI, headless",
}

var timeoutSteps = []float64{2, 5, 10, 20, 30, 60}

func isHTTP(provider string) bool { return provider == "openai" || provider == "anthropic" }

// openSetup shows the model setup screen; note is shown on top (e.g. why it
// opened).
func (m *appModel) openSetup(note string) {
	if m.screen != screenSetup {
		m.setupBack = m.screen
	}
	m.screen = screenSetup
	m.setupFocus = 0
	m.setupNote = note
	if m.cfg.Quote.LLM.Provider == "" {
		if m.cfg.Quote.LLM.URL != "" {
			m.cfg.Quote.LLM, _ = m.cfg.Quote.LLM.Resolve()
		} else {
			m.cfg.Quote.LLM.Provider = "openai"
		}
	}
}

func (m *appModel) quoteTimeout() time.Duration {
	if m.cfg.QuoteTimeout > 0 { // --llm-timeout
		return m.cfg.QuoteTimeout
	}
	if m.cfg.Quote.TimeoutMin > 0 {
		return time.Duration(m.cfg.Quote.TimeoutMin) * time.Minute
	}
	return 20 * time.Minute
}

// saveSetup persists the quote setup and reports where.
func (m *appModel) saveSetup() {
	p, err := m.cfg.Quote.Save()
	if err != nil {
		m.setupSaved = "not saved: " + err.Error()
		return
	}
	m.setupSaved = "saved to " + p
}

func (m *appModel) setupControls() []control {
	q := &m.cfg.Quote
	l := &q.LLM
	changed := func() { m.probeInfo, m.probeErr = "", ""; m.saveSetup() }
	text := func(label, value, hint string, dst *string) control {
		return control{label: label, value: value, hint: hint, editValue: *dst,
			set: func(s string) error { *dst = strings.TrimSpace(s); changed(); return nil }}
	}
	var cs []control

	// Backend.
	pi := 0
	for i, p := range quote.Providers {
		if p == l.Provider {
			pi = i
		}
	}
	hint := providerInfo[l.Provider]
	if !isHTTP(l.Provider) {
		if quote.Installed(l.Provider) {
			hint += " · found"
		} else {
			hint += " · not on PATH"
		}
	}
	cs = append(cs, control{label: "Backend", value: l.Provider, hint: hint,
		step: func(dir int) tea.Cmd {
			l.Provider = quote.Providers[cycle(pi, len(quote.Providers), dir)]
			l.Model, m.probeModels = "", nil
			changed()
			return nil
		}})

	if isHTTP(l.Provider) {
		url := l.URL
		if url == "" {
			url = "— (e to paste)"
		}
		cs = append(cs, text("Endpoint URL", url, "e.g. localhost:8080/v1 · :11434/v1 · :1234/v1", &l.URL))
	}

	// Model: free text, or cycle through what the endpoint lists.
	mv := l.Model
	if mv == "" {
		mv = "auto"
		if isHTTP(l.Provider) {
			mv += " (first listed)"
		} else {
			mv += " (CLI default)"
		}
	}
	mc := text("Model", mv, "", &l.Model)
	if len(m.probeModels) > 0 {
		opts := append([]string{""}, m.probeModels...)
		cur := 0
		for i, o := range opts {
			if o == l.Model {
				cur = i
			}
		}
		mc.hint = fmt.Sprintf("%d listed", len(m.probeModels))
		mc.step = func(dir int) tea.Cmd {
			l.Model = opts[cycle(cur, len(opts), dir)]
			m.saveSetup()
			return nil
		}
	}
	cs = append(cs, mc)

	if isHTTP(l.Provider) {
		env := l.APIKeyEnv
		if env == "" {
			env = "—"
		}
		cs = append(cs, text("API key env var", env, "name only; saved", &l.APIKeyEnv))
		kv := "none"
		if l.APIKey != "" {
			kv = "set · this session only"
		}
		kc := text("API key", kv, "never saved", &l.APIKey)
		kc.editValue = ""
		kc.secret = true
		cs = append(cs, kc)
	}

	country := q.Country
	if country == "" {
		country = "— (asked when quoting)"
	}
	cs = append(cs, text("Country", country, "", &q.Country))
	cur := q.Currency
	if cur == "" {
		cur = "local"
	}
	cs = append(cs, text("Currency", cur, "ISO code, blank = local", &q.Currency))

	// Buyer and live prices.
	buyer := q.Buyer
	if buyer == "" {
		buyer = "consumer"
	}
	cs = append(cs, control{label: "Buyer", value: buyer, hint: map[string]string{
		"consumer": "everyday parts and shops", "enterprise": "business-grade, new only, business resellers"}[buyer],
		step: func(int) tea.Cmd {
			if buyer == "consumer" {
				q.Buyer = "enterprise"
			} else {
				q.Buyer = "consumer"
			}
			m.saveSetup()
			return nil
		}})
	lp := &q.LivePrices
	liveVal, liveHint := "off", "prices from the model"
	if lp.Enabled {
		liveVal = "on (Camoufox)"
		switch {
		case m.browserBusy:
			liveHint = "checking…"
		case m.browserErr != "":
			liveHint = "not ready"
		case m.browserStatus != "":
			liveHint = m.browserStatus
		}
	}
	cs = append(cs, control{label: "Live prices", value: liveVal, hint: liveHint,
		step: func(int) tea.Cmd {
			lp.Enabled = !lp.Enabled
			m.saveSetup()
			if lp.Enabled && m.browserStatus == "" && !m.browserBusy {
				return m.checkBrowser()
			}
			return nil
		}})
	if lp.Enabled {
		spec := strings.Join(q.RetailerSpec(), ", ")
		hint := "presets: consumer, enterprise, all"
		if rs, err := browse.Resolve(q.RetailerSpec(), q.CustomRetailers); err == nil {
			var n []string
			for _, r := range rs {
				n = append(n, r.Name)
			}
			hint = strings.Join(n, ", ")
		}
		cs = append(cs, control{label: "Retailers", value: spec, hint: hint, editValue: spec,
			set: func(s string) error {
				list := browse.SplitList(s)
				if _, err := browse.Resolve(list, q.CustomRetailers); err != nil {
					return err
				}
				lp.Retailers = list
				m.saveSetup()
				return nil
			}})
		pv := "none"
		if px, err := browse.ParseProxy(lp.Proxy); err == nil && px != nil {
			pv = px.Server
			if px.Username != "" {
				pv += " (with login)"
			}
		}
		pc := text("Proxy", pv, "buyer's country, e.g. corporate US proxy", &lp.Proxy)
		inner := pc.set
		pc.set = func(s string) error {
			if _, err := browse.ParseProxy(s); err != nil {
				return err
			}
			return inner(s)
		}
		pc.secret = strings.Contains(lp.Proxy, "@")
		cs = append(cs, pc)
		if m.browserErr != "" || m.browserInstalling {
			lbl := "▶ Install browser"
			hint := "Camoufox, ~2.4 GB once"
			if m.browserInstalling {
				lbl, hint = "  Installing browser…", "this takes a few minutes"
			}
			cs = append(cs, control{label: lbl, hint: hint, action: m.installBrowser})
		}
	}

	tmin := m.quoteTimeout().Minutes()
	cs = append(cs, control{label: "Timeout", value: fmt.Sprintf("%.0f min", tmin), hint: "per quote",
		step: func(dir int) tea.Cmd {
			q.TimeoutMin = int(stepIn(timeoutSteps, tmin, dir))
			m.cfg.QuoteTimeout = 0
			m.saveSetup()
			return nil
		},
		set: func(s string) error {
			n, err := strconv.Atoi(strings.TrimSuffix(strings.TrimSpace(s), "m"))
			if err != nil || n <= 0 {
				return fmt.Errorf("invalid timeout %q (minutes)", s)
			}
			q.TimeoutMin = n
			m.cfg.QuoteTimeout = 0
			m.saveSetup()
			return nil
		}, editValue: fmt.Sprintf("%.0f", tmin)})

	cs = append(cs, control{label: "▶ Test connection", hint: "no tokens spent", action: m.startProbe})
	if m.result != nil {
		cs = append(cs, control{label: "▶ Quote a machine", hint: "for the current config", action: func() tea.Cmd {
			m.screen = m.setupBack
			if strings.TrimSpace(q.Country) == "" {
				return m.askForCountry()
			}
			return m.beginQuote()
		}})
	}
	return cs
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return lines[len(lines)-1]
}

func (m *appModel) startProbe() tea.Cmd {
	m.probing, m.probeInfo, m.probeErr = true, "", ""
	l := m.cfg.Quote.LLM
	return tea.Batch(func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		info, models, err := quote.Probe(ctx, l)
		return probeMsg{info, models, err}
	}, m.spin.Tick)
}

func (m appModel) handleSetupKey(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	ctls := m.setupControls()
	m.setupFocus = min(m.setupFocus, len(ctls)-1)
	if m.editing {
		switch k.String() {
		case "enter":
			if c := ctls[m.setupFocus]; c.set != nil {
				if err := c.set(m.edit.Value()); err != nil {
					m.status = err.Error()
				} else {
					m.status = ""
				}
			}
			m.stopEdit()
			return m, nil
		case "esc":
			m.stopEdit()
			return m, nil
		}
		var cmd tea.Cmd
		m.edit, cmd = m.edit.Update(k)
		return m, cmd
	}
	switch k.String() {
	case "esc", "q", "s":
		m.screen = m.setupBack
		m.status = ""
		if m.setupBack == screenInput {
			return m, m.input.Focus()
		}
	case "up", "k", "shift+tab":
		m.setupFocus = (m.setupFocus - 1 + len(ctls)) % len(ctls)
	case "down", "j", "tab":
		m.setupFocus = (m.setupFocus + 1) % len(ctls)
	case "left", "h", "-":
		if c := ctls[m.setupFocus]; c.step != nil {
			return m, c.step(-1)
		}
	case "right", "l", "+", "=":
		if c := ctls[m.setupFocus]; c.step != nil {
			return m, c.step(+1)
		}
	case "e", "enter":
		c := ctls[m.setupFocus]
		switch {
		case c.action != nil:
			return m, c.action()
		case c.set != nil:
			m.editing = true
			m.edit.CharLimit, m.edit.Width = 512, 56
			if c.secret {
				m.edit.EchoMode = textinput.EchoPassword
			}
			m.edit.SetValue(c.editValue)
			m.edit.CursorEnd()
			return m, m.edit.Focus()
		}
	}
	return m, nil
}

// stopEdit ends a setup edit and restores the edit box defaults.
func (m *appModel) stopEdit() {
	m.editing = false
	m.edit.EchoMode = textinput.EchoNormal
	m.edit.CharLimit, m.edit.Width = 32, 16
}

func (m appModel) viewSetup() string {
	w := max(m.width, 60)
	ctls := m.setupControls()
	focus := min(m.setupFocus, len(ctls)-1)
	mm := m
	mm.focus = focus
	var b strings.Builder
	if m.setupNote != "" {
		b.WriteString(styleWarn.Render(m.setupNote) + "\n\n")
	}
	body := mm.viewControlList(ctls, w-8, 20)
	b.WriteString(body + "\n")
	if m.browserErr != "" && m.cfg.Quote.LivePrices.Enabled {
		b.WriteString("\n" + styleErr.Render(shorten("✗ "+m.browserErr, w-10)))
	}
	switch {
	case m.probing:
		b.WriteString("\n" + m.spin.View() + " testing…")
	case m.probeErr != "":
		b.WriteString("\n" + styleErr.Render(shorten("✗ "+m.probeErr, w-10)))
	case m.probeInfo != "":
		b.WriteString("\n" + lipgloss.NewStyle().Foreground(colGood).Render(shorten("✓ "+m.probeInfo, w-10)))
	}
	if m.setupSaved != "" {
		b.WriteString("\n" + styleDim.Render(shorten(m.setupSaved, w-10)))
	}
	lines := []string{
		"",
		styleDim.Render("Your own model prices complete machines for the current config (key p on the results)."),
		styleDim.Render("Endpoints price from the model's knowledge; claude / codex / grok search the web."),
		styleDim.Render("Live prices (Camoufox) read real retailer pages for any backend; the model only matches listings."),
	}
	box := styleBox.Width(w - 4).Render(styleBold.Render("Model setup") + styleDim.Render("  for machine quotes") + "\n" +
		b.String() + strings.Join(lines, "\n"))
	help := styleDim.Render(" ↑↓ select · ←→ change · e/enter edit or run · esc back")
	if m.editing {
		help = styleDim.Render(" enter apply · esc cancel")
	}
	parts := []string{"\n" + m.header(), box}
	if m.status != "" {
		parts = append(parts, styleErr.Render(" "+m.status))
	}
	return lipgloss.JoinVertical(lipgloss.Left, append(parts, help)...)
}

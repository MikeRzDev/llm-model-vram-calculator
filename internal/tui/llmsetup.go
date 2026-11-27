package tui

import (
	"context"
	"fmt"
	"slices"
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
// machine quotes. Every change is saved to the config file right away. It
// never asks for an API key: the agent CLIs use their own sign-in, and an
// endpoint that needs a key gets it from the environment.

type probeMsg struct {
	info   string
	models []quote.Model
	err    error
}

// catalog is what a CLI backend (claude, codex) reported about its models.
type catalog struct {
	models []quote.Model
	err    string
	busy   bool
	done   bool
}

// catalogMsg carries a CLI backend's model list.
type catalogMsg struct {
	provider string
	models   []quote.Model
	err      error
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

func isHTTP(provider string) bool { return provider == "openai" || provider == "anthropic" }

// openSetup shows the model setup screen; note is shown on top (e.g. why it
// opened). The command lists the CLI backend's models.
func (m *appModel) openSetup(note string) tea.Cmd {
	m.showSetup(note)
	return m.detectModels()
}

// detectModels asks the selected CLI backend for its models and reasoning
// efforts in the background, once per session; Test connection asks again.
func (m *appModel) detectModels() tea.Cmd {
	p := m.cfg.Quote.LLM.Provider
	if c := m.catalogs[p]; !quote.HasCatalog(p) || c.busy || c.done || !quote.Installed(p) {
		return nil
	}
	m.catalogs[p] = catalog{busy: true}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		ms, err := quote.CLIModels(ctx, p)
		return catalogMsg{p, ms, err}
	}
}

func (m *appModel) showSetup(note string) {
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
			// Start on an agent that is already installed and signed in:
			// nothing to paste.
			m.cfg.Quote.LLM.Provider = "openai"
			for _, p := range []string{"claude", "codex", "grok"} {
				if quote.Installed(p) {
					m.cfg.Quote.LLM.Provider = p
					break
				}
			}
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
			l.Model, l.Effort, m.probeModels = "", "", nil
			changed()
			return m.detectModels()
		}})

	if isHTTP(l.Provider) {
		url := l.URL
		if url == "" {
			url = "— (enter to paste)"
		}
		cs = append(cs, text("Endpoint URL", url, "e.g. localhost:8080/v1 · :11434/v1 · :1234/v1", &l.URL))
	}

	// Model: free text, or cycle through what the endpoint or the CLI lists.
	models, cli := m.probeModels, quote.HasCatalog(l.Provider)
	cat := m.catalogs[l.Provider]
	if cli {
		models = cat.models
	}
	// A hint is dropped when it does not fit, so cut it to the room left.
	room := func(value, hint string) string {
		if n := max(m.width, 60) - 8 - 28 - len([]rune(value)); n >= 12 {
			return shorten(hint, n)
		}
		return ""
	}
	// An effort the newly chosen model does not take goes back to auto.
	fitEffort := func() {
		if l.Effort != "" && len(models) > 0 && !slices.Contains(quote.EffortsFor(models, l.Model), l.Effort) {
			l.Effort = ""
		}
	}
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
	setModel := mc.set
	mc.set = func(s string) error {
		err := setModel(s)
		fitEffort()
		m.saveSetup()
		return err
	}
	switch {
	case cli && cat.busy:
		mc.hint = "asking " + l.Provider + " for its models…"
	case cli && cat.err != "":
		mc.hint = room(mv, "could not list models, enter to type one: "+cat.err)
	case cli && !quote.Installed(l.Provider):
		mc.hint = "enter to type one"
	}
	if len(models) > 0 {
		opts := []string{""}
		cur := 0
		for i, o := range models {
			opts = append(opts, o.ID)
			if o.ID == l.Model {
				cur = i + 1
			}
		}
		mc.hint = fmt.Sprintf("%d available, ←→ to pick", len(models))
		if md, ok := quote.FindModel(models, l.Model); ok && md.Name != "" {
			mc.hint = md.Name
			if md.Note != "" {
				mc.hint += " · " + md.Note
			}
		}
		mc.hint = room(mv, mc.hint)
		mc.step = func(dir int) tea.Cmd {
			l.Model = opts[cycle(cur, len(opts), dir)]
			fitEffort()
			m.saveSetup()
			return nil
		}
	}
	cs = append(cs, mc)

	// Reasoning effort, for the CLIs that take one.
	if cli {
		efforts := quote.EffortsFor(models, l.Model)
		ev := l.Effort
		if ev == "" {
			ev = "auto (CLI default)"
		}
		ec := control{label: "Effort", value: ev}
		switch {
		case len(models) == 0:
			// Nothing listed (still asking, or it failed): take it as typed.
			ec.hint, ec.editValue = "enter to type, e.g. low, medium, high", l.Effort
			ec.set = func(s string) error {
				e, err := quote.CleanEffort(s)
				if err != nil {
					return err
				}
				l.Effort = e
				changed()
				return nil
			}
		case len(efforts) == 0:
			ec.value, ec.hint = "—", "this model has no effort setting"
		default:
			opts := append([]string{""}, efforts...)
			ec.hint = room(ev, strings.Join(efforts, " · "))
			ec.step = func(dir int) tea.Cmd {
				l.Effort = opts[cycle(max(slices.Index(opts, l.Effort), 0), len(opts), dir)]
				m.saveSetup()
				return nil
			}
		}
		cs = append(cs, ec)
	}

	// Country: ←→ walks the list, enter opens the picker.
	country, known := quote.FindCountry(q.Country)
	cv := quote.CountryLabel(q.Country)
	if cv == "" {
		cv = "— (asked when quoting)"
	}
	cs = append(cs, control{label: "Country", value: cv, hint: "enter to pick from the list",
		step: func(dir int) tea.Cmd {
			i := countryIndex(country.Code)
			if !known {
				if c, ok := localCountry(); ok {
					i = countryIndex(c.Code) - dir // the first press lands on it
				} else {
					i = -(dir + 1) / 2 // → the first country, ← the last
				}
			}
			q.Country = quote.Countries[cycle(i, len(quote.Countries), dir*max(m.accel, 1))].Name
			m.saveSetup()
			return nil
		},
		action: func() tea.Cmd { return m.openCountryPicker(pickForSetup) }})

	// Currency: the country's own, or one of the usual others.
	curOpts := []string{""}
	for _, c := range []string{"USD", "EUR", q.Currency} {
		if c != "" && c != country.Currency && !slices.Contains(curOpts, c) {
			curOpts = append(curOpts, c)
		}
	}
	cur := q.Currency
	if cur == "" {
		cur = "local"
		if known {
			cur = country.Currency + " (local)"
		}
	}
	cs = append(cs, control{label: "Currency", value: cur, hint: "enter to type another ISO code", editValue: q.Currency,
		step: func(dir int) tea.Cmd {
			q.Currency = curOpts[cycle(max(slices.Index(curOpts, q.Currency), 0), len(curOpts), dir)]
			m.saveSetup()
			return nil
		},
		set: func(s string) error {
			c := strings.ToUpper(strings.TrimSpace(s))
			if c != "" && (len(c) != 3 || strings.Trim(c, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") != "") {
				return fmt.Errorf("invalid currency %q (a 3-letter ISO code such as USD)", s)
			}
			if c == country.Currency {
				c = "" // the local one
			}
			q.Currency = c
			m.saveSetup()
			return nil
		}})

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
	liveVal, liveHint := "off", "the model's own search or memory"
	if !lp.Off {
		liveVal, liveHint = "on (Camoufox)", "the model drives it"
		switch {
		case m.browserBusy:
			liveHint = "checking…"
		case m.browserErr != "":
			liveHint = "not ready"
		case m.browserStatus != "":
			liveHint = m.browserStatus
		}
	}
	cs = append(cs, control{label: "Browser", value: liveVal, hint: liveHint,
		step: func(int) tea.Cmd {
			lp.Off = !lp.Off
			m.saveSetup()
			if !lp.Off && m.browserStatus == "" && !m.browserBusy {
				return m.checkBrowser()
			}
			return nil
		}})
	if !lp.Off {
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
			q.TimeoutMin = int(m.nudge(tmin, 1, 600, dir))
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
	if !m.catalogs[l.Provider].busy {
		delete(m.catalogs, l.Provider) // list a CLI's models again
	}
	return tea.Batch(func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		info, models, err := quote.Probe(ctx, l)
		return probeMsg{info, models, err}
	}, m.detectModels(), m.spin.Tick)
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
			m.accel = m.held(-1, m.setupFocus)
			return m, c.step(-1)
		}
	case "right", "l", "+", "=":
		if c := ctls[m.setupFocus]; c.step != nil {
			m.accel = m.held(+1, m.setupFocus)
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
	if m.browserErr != "" && !m.cfg.Quote.LivePrices.Off {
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
		styleDim.Render("With the browser on, every backend's model drives Camoufox itself: it searches the shops, opens the pages and reads the prices."),
		styleDim.Render("With it off, endpoints price from the model's knowledge and claude / codex / grok use their own web search."),
		styleDim.Render("claude and codex list their own models and reasoning efforts here: pick with ←→."),
		styleDim.Render("No API key is ever asked for: the agents use their own sign-in, and an endpoint that needs a key reads it from your environment."),
	}
	box := styleBox.Width(w - 4).Render(styleBold.Render("Model setup") + styleDim.Render("  for machine quotes") + "\n" +
		b.String() + strings.Join(lines, "\n"))
	help := styleDim.Render(" ↑↓ select · ←→ change, hold to go faster · enter type, pick or run · esc back")
	if m.editing {
		help = styleDim.Render(" enter apply · esc cancel")
	}
	parts := []string{"\n" + m.header(), box}
	if m.status != "" {
		parts = append(parts, styleErr.Render(" "+m.status))
	}
	return lipgloss.JoinVertical(lipgloss.Left, append(parts, help)...)
}

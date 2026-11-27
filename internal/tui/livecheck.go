package tui

import (
	"context"
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"vramcalc/internal/browse"
)

// Live prices need uv and the Camoufox browser. The TUI checks them in the
// background, and when a quote needs them and they are missing it offers
// to install them (or to quote with model estimates this time).

type installLineMsg struct {
	s  string
	ch chan string
}

// browserCheckCmd checks uv + Camoufox without touching the model.
func browserCheckCmd() tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		st, err := browse.Ready(ctx)
		return browserMsg{status: st, err: err}
	}
}

func (m *appModel) checkBrowser() tea.Cmd {
	m.browserBusy, m.browserErr = true, ""
	return tea.Batch(browserCheckCmd(), m.spin.Tick)
}

// beginQuote starts a quote, first making sure live prices can run.
func (m *appModel) beginQuote() tea.Cmd {
	m.skipLive = false
	if m.cfg.Quote.LivePrices.Off || (m.browserStatus != "" && m.browserErr == "") {
		return m.startQuote()
	}
	m.showQuote, m.quoteRes, m.quoteErr, m.quoteScroll = true, nil, "", 0
	m.quoteFor = m.quoteTitle()
	m.pendingQuote = true
	if m.browserErr != "" {
		m.offerInstall = true
		return nil
	}
	return m.checkBrowser() // the result decides: quote, or offer the install
}

// installBrowser installs uv (with Homebrew, when missing) and the
// Camoufox browser, streaming the last output line to the screen.
func (m *appModel) installBrowser() tea.Cmd {
	if m.browserInstalling {
		return nil
	}
	m.browserInstalling, m.browserErr, m.installLine = true, "", ""
	lines := make(chan string, 64)
	m.installCh = lines
	send := func(s string) {
		select {
		case lines <- s:
		default:
		}
	}
	return tea.Batch(listenInstall(lines), m.spin.Tick, func() tea.Msg {
		defer close(lines)
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Minute)
		defer cancel()
		out := browse.NewLineWriter(send)
		b, err := browse.Find()
		if browse.IsNoUV(err) {
			if _, ok := browse.UVInstallHint(); !ok {
				return browserMsg{err: err}
			}
			send("Installing uv with Homebrew…")
			if err := browse.InstallUV(ctx, out); err != nil {
				return browserMsg{err: err}
			}
			if b, err = browse.Find(); err != nil {
				return browserMsg{err: err}
			}
		} else if err != nil {
			return browserMsg{err: err}
		}
		send(fmt.Sprintf("Installing Camoufox %s and its browser…", browse.CamoufoxVersion))
		if err := b.Install(ctx, out); err != nil {
			return browserMsg{err: err}
		}
		st, err := b.Status(ctx)
		return browserMsg{status: st, err: err}
	})
}

func listenInstall(ch chan string) tea.Cmd {
	return func() tea.Msg {
		s, ok := <-ch
		if !ok {
			return nil
		}
		return installLineMsg{s, ch}
	}
}

// handleOfferKey handles the "install Camoufox?" prompt on the quote screen.
func (m appModel) handleOfferKey(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.browserInstalling {
		if k.String() == "esc" {
			m.showQuote, m.pendingQuote = false, false // keeps installing in the background
		}
		return m, nil
	}
	switch k.String() {
	case "y", "enter":
		if !m.canInstall() {
			return m, nil
		}
		return m, m.installBrowser()
	case "n":
		m.offerInstall, m.pendingQuote, m.skipLive = false, false, true
		return m, m.startQuote()
	case "s":
		m.offerInstall, m.pendingQuote, m.showQuote = false, false, false
		return m, m.openSetup("")
	case "esc", "q":
		m.offerInstall, m.pendingQuote, m.showQuote = false, false, false
	}
	return m, nil
}

// canInstall reports whether vramcalc can install what is missing itself.
func (m appModel) canInstall() bool {
	if browse.IsNoUV(fmt.Errorf("%s", m.browserErr)) {
		_, ok := browse.UVInstallHint()
		return ok
	}
	return true
}

// offerLines is the body of the install prompt.
func (m appModel) offerLines(width int) []string {
	if m.browserInstalling {
		line := m.installLine
		if line == "" {
			line = "starting…"
		}
		return []string{
			m.spin.View() + " Installing the browser the model drives (~2.4 GB, once)…",
			"",
			styleDim.Render(shorten(line, width)),
			"",
			styleDim.Render("The quote starts by itself when the install finishes. esc hides this; the install continues."),
		}
	}
	why := "The model drives a real browser (Camoufox) to read prices, and it is not installed yet."
	how := fmt.Sprintf("y installs Camoufox %s through uv (~2.4 GB, once).", browse.CamoufoxVersion)
	if browse.IsNoUV(fmt.Errorf("%s", m.browserErr)) {
		cmd, runnable := browse.UVInstallHint()
		why = "The model drives a real browser (Camoufox) to read prices; it needs uv (a Python tool runner), which is not installed."
		if runnable {
			how = "y runs `" + cmd + "`, then installs Camoufox through uv (~2.4 GB, once)."
		} else {
			how = "Install uv first: " + cmd
		}
	}
	lines := []string{styleWarn.Render(why), "", how, ""}
	keys := ""
	if m.canInstall() {
		keys = styleBold.Render("y") + " install now   "
	}
	lines = append(lines, keys+styleBold.Render("n")+" quote with model estimates this time   "+
		styleBold.Render("s")+" setup (turn the browser off)   "+styleBold.Render("esc")+" cancel")
	if m.browserErr != "" && !strings.Contains(m.browserErr, "not installed") && !browse.IsNoUV(fmt.Errorf("%s", m.browserErr)) {
		lines = append(lines, "", styleErr.Render(shorten("last error: "+m.browserErr, width)))
	}
	return lines
}

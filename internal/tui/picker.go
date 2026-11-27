package tui

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"vramcalc/internal/quote"
)

// The country picker is a filter box over the ISO country list, so nobody
// has to remember a code or a spelling. It opens on the saved country, or
// on the one the system is set to.

type pickTarget int

const (
	pickForSetup pickTarget = iota // save the choice
	pickForQuote                   // save it and start the quote
)

var localCountry = sync.OnceValues(quote.LocalCountry)

func (m *appModel) openCountryPicker(target pickTarget) tea.Cmd {
	m.picking, m.pickFor, m.pickIdx = true, target, 0
	m.pick.SetValue("")
	cur, ok := quote.FindCountry(m.cfg.Quote.Country)
	if !ok {
		cur, ok = localCountry()
	}
	if ok {
		m.pickIdx = countryIndex(cur.Code)
	}
	return m.pick.Focus()
}

// countryIndex is the place of a country in the full list (0 if unknown).
func countryIndex(code string) int {
	for i, c := range quote.Countries {
		if c.Code == code {
			return i
		}
	}
	return 0
}

// pickRows is how many countries the picker shows at once.
func (m appModel) pickRows() int { return min(max(m.height-11, 5), 16) }

func (m appModel) handlePickerKey(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	list := quote.MatchCountries(m.pick.Value())
	n := len(list)
	m.pickIdx = min(m.pickIdx, max(n-1, 0))
	switch k.String() {
	case "esc":
		m.picking = false
		m.pick.Blur()
		return m, nil
	case "enter":
		if n == 0 {
			return m, nil
		}
		m.picking = false
		m.pick.Blur()
		m.cfg.Quote.Country = list[m.pickIdx].Name
		m.saveSetup()
		if m.pickFor == pickForQuote {
			return m, m.beginQuote()
		}
		return m, nil
	case "up", "shift+tab":
		if n > 0 {
			m.pickIdx = (m.pickIdx - 1 + n) % n
		}
	case "down", "tab":
		if n > 0 {
			m.pickIdx = (m.pickIdx + 1) % n
		}
	case "pgup":
		m.pickIdx = max(0, m.pickIdx-m.pickRows())
	case "pgdown":
		m.pickIdx = max(0, min(n-1, m.pickIdx+m.pickRows()))
	default:
		before := m.pick.Value()
		var cmd tea.Cmd
		m.pick, cmd = m.pick.Update(k)
		if m.pick.Value() != before {
			m.pickIdx = 0 // the best match
		}
		return m, cmd
	}
	return m, nil
}

func (m appModel) viewCountryPicker() string {
	w := max(m.width, 60)
	list := quote.MatchCountries(m.pick.Value())
	idx := min(m.pickIdx, max(len(list)-1, 0))
	rows := m.pickRows()
	start := max(0, min(idx-rows/2, len(list)-rows))

	what := "saved as your default"
	if m.pickFor == pickForQuote {
		what = "where the machine is bought"
	}
	var b strings.Builder
	b.WriteString(styleBold.Render("Country") + styleDim.Render("  "+what) + "\n")
	b.WriteString(m.pick.View() + "\n\n")
	if len(list) == 0 {
		b.WriteString(styleDim.Render("  no country matches; clear the filter to see them all") + "\n")
	}
	for i := start; i < min(len(list), start+rows); i++ {
		c := list[i]
		line := fmt.Sprintf("%s  %-28s %s", c.Code, c.Name, c.Currency)
		if i == idx {
			b.WriteString(styleSel.Render("› "+line) + "\n")
		} else {
			b.WriteString("  " + line + "\n")
		}
	}
	for i := min(len(list), rows); i < rows; i++ {
		b.WriteString("\n") // keep the box the same height while filtering
	}
	count := fmt.Sprintf("%d countries", len(list))
	if len(list) > 0 {
		count = fmt.Sprintf("%d of %d", idx+1, len(list))
	}
	b.WriteString(styleDim.Render("  " + count + " · code, name, currency"))
	box := styleBox.Width(w - 4).Render(b.String())
	help := styleDim.Render(" type a name or code to filter · ↑↓ move · enter choose · esc cancel")
	return lipgloss.JoinVertical(lipgloss.Left, "\n"+m.header(), box, help)
}

// Held keys. A terminal sends no key-up, only repeats, so presses of the
// same arrow on the same row that follow each other quickly count as one
// hold, and the step grows while it lasts.

const holdGap = 200 * time.Millisecond

// held returns the step multiplier for a ←/→ press on row focus: 1 for a
// single press, then 5 and 10 as the key stays down.
func (m *appModel) held(dir, focus int) int {
	now := time.Now()
	if dir == m.stepDir && focus == m.stepFocus && now.Sub(m.stepAt) < holdGap {
		m.stepRun++
	} else {
		m.stepRun = 0
	}
	m.stepDir, m.stepFocus, m.stepAt = dir, focus, now
	switch {
	case m.stepRun < 5:
		return 1
	case m.stepRun < 15:
		return 5
	}
	return 10
}

// nudge steps a number in tens: to the next multiple of 10 in dir, or of 50
// and then 100 while the key is held, kept within [lo, hi].
func (m *appModel) nudge(cur, lo, hi float64, dir int) float64 {
	step := 10 * float64(max(m.accel, 1))
	v := (math.Floor(cur/step+1e-9) + 1) * step
	if dir < 0 {
		v = (math.Ceil(cur/step-1e-9) - 1) * step
	}
	return min(max(v, lo), hi)
}

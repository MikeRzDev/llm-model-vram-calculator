package tui

import (
	"testing"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
)

func press(t *testing.T, m appModel, key string) appModel {
	t.Helper()
	k := tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(key)}
	if key == "esc" {
		k = tea.KeyMsg{Type: tea.KeyEsc}
	}
	next, _ := m.handleKey(k)
	return next.(appModel)
}

// Esc goes back one step at a time and never out to the model page.
func TestEscGoesOneStepBack(t *testing.T) {
	m := appModel{screen: screenResults, input: textinput.New(), catalogs: map[string]catalog{}}

	m.showSpeed, m.showHelp = true, true
	if m = press(t, m, "esc"); m.showHelp || !m.showSpeed || m.screen != screenResults {
		t.Fatalf("first esc should close the help only: help %v speed %v screen %v", m.showHelp, m.showSpeed, m.screen)
	}
	if m = press(t, m, "esc"); m.showSpeed || m.screen != screenResults {
		t.Fatalf("second esc should close the tok/s panel: speed %v screen %v", m.showSpeed, m.screen)
	}
	m.showMin = true
	if m = press(t, m, "esc"); m.showMin || m.screen != screenResults {
		t.Fatalf("esc should close the min-specs panel: min %v screen %v", m.showMin, m.screen)
	}
	// Nothing left to close: stay on the results, however often it is pressed.
	for i := 0; i < 3; i++ {
		if m = press(t, m, "esc"); m.screen != screenResults {
			t.Fatalf("esc left the results for screen %v", m.screen)
		}
	}
	// The quote closes back to the results.
	m.showQuote = true
	if m = press(t, m, "esc"); m.showQuote || m.screen != screenResults {
		t.Fatalf("esc on the quote: quote %v screen %v", m.showQuote, m.screen)
	}
	// b is the way to another model.
	if m = press(t, m, "b"); m.screen != screenInput {
		t.Fatalf("b should open the model page, got screen %v", m.screen)
	}
}

// Setup returns to wherever it was opened from.
func TestEscFromSetup(t *testing.T) {
	m := appModel{screen: screenResults, input: textinput.New(), edit: textinput.New(), catalogs: map[string]catalog{}}
	m.showSetup("")
	if m.screen != screenSetup {
		t.Fatal("setup did not open")
	}
	if m = press(t, m, "esc"); m.screen != screenResults {
		t.Fatalf("esc from setup went to screen %v, not back to the results", m.screen)
	}
}

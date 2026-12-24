package tui

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"

	"vramcalc/internal/source"
)

// What a cancelled load still reports must not disturb the one after it: it
// used to throw the user back to the URL page with "context canceled".
func TestCancelledLoadIsForgotten(t *testing.T) {
	first, second := make(chan tea.Msg, 1), make(chan tea.Msg, 1)
	m := appModel{screen: screenLoading, input: textinput.New(), catalogs: map[string]catalog{}, ch: first}
	late := listen(first) // waiting when the user presses esc
	m = press(t, m, "esc")
	if m.screen != screenInput {
		t.Fatalf("esc left the user on screen %v", m.screen)
	}
	m.ch, m.screen = second, screenLoading // the next model
	first <- openedMsg{err: context.Canceled}
	next, _ := m.Update(late())
	if m = next.(appModel); m.screen != screenLoading || m.err != "" {
		t.Errorf("after the cancelled load reported: screen %v, error %q", m.screen, m.err)
	}
	second <- openedMsg{err: errors.New("no such repo")}
	next, _ = m.Update(listen(second)())
	if m = next.(appModel); m.screen != screenInput || m.err != "no such repo" {
		t.Errorf("the current load's failure: screen %v, error %q", m.screen, m.err)
	}
}

func TestPickExtras(t *testing.T) {
	m := appModel{cfg: Config{MMProj: true, Draft: true, Lookup: "q6"}, repo: &source.Repo{Extras: []source.Extra{
		{Kind: source.ExtraDraft, Name: "small"}, {Kind: source.ExtraDraft, Name: "large"},
		{Kind: source.ExtraLookup, Name: "Q4_K"}, {Kind: source.ExtraLookup, Name: "Q6_K"},
		{Kind: source.ExtraMMProj, Name: "F16"}, {Kind: source.ExtraMMProj, Name: "F32"}}}}
	m.pickExtras()
	if m.mmproj != 2 || m.draft != 1 || m.lookup != 2 {
		t.Errorf("projector %d, draft %d, lookup %d, want 2, 1, 2", m.mmproj, m.draft, m.lookup)
	}
	m = appModel{cfg: m.cfg, repo: &source.Repo{}}
	if m.pickExtras(); m.mmproj != 0 || m.draft != 0 || m.lookup != 0 {
		t.Errorf("a repo without extras: projector %d, draft %d, lookup %d", m.mmproj, m.draft, m.lookup)
	}
}

// Typed values that are not usable numbers are refused, whatever they would
// overflow to.
func TestParseTypedNumbers(t *testing.T) {
	for _, s := range []string{"nan", "inf", "1e300", "1e300k", "-1", "0", "x", strings.Repeat("9", 30)} {
		if n, err := parseTokens(s); err == nil {
			t.Errorf("parseTokens(%q) = %d", s, n)
		}
	}
	for _, s := range []string{"nan", "inf", "1e300", "-1", "9e9 tb"} {
		if g, err := parseGiB(s); err == nil {
			t.Errorf("parseGiB(%q) = %v", s, g)
		}
	}
	if n, err := parseTokens("32k"); err != nil || n != 32768 {
		t.Errorf("parseTokens(32k) = %d, %v", n, err)
	}
	if g, err := parseGiB("1.5 TB"); err != nil || g != 1536 {
		t.Errorf("parseGiB(1.5 TB) = %v, %v", g, err)
	}
}

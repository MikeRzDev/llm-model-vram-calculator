package quote

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
)

// Model is one model a backend offers.
type Model struct {
	ID       string   `json:"id"`                 // what --llm-model takes
	Name     string   `json:"name,omitempty"`     // display name
	Resolved string   `json:"resolved,omitempty"` // the full model id behind an alias
	Note     string   `json:"note,omitempty"`     // one-line description
	Efforts  []string `json:"efforts,omitempty"`  // reasoning efforts it takes, lowest first; none = not adjustable
}

// HasCatalog reports whether a CLI backend can list its models and takes a
// reasoning effort: claude and codex.
func HasCatalog(provider string) bool { return provider == "claude" || provider == "codex" }

var effortRe = regexp.MustCompile(`^[a-z0-9_-]+$`)

// CleanEffort normalizes a reasoning effort name ("" = the CLI's default).
func CleanEffort(s string) (string, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	if s != "" && !effortRe.MatchString(s) {
		return "", fmt.Errorf("invalid effort %q (e.g. low, medium, high)", s)
	}
	return s, nil
}

// claudeInit is the SDK handshake: the reply lists the models. No prompt
// follows it, so nothing is sent to a model.
const (
	claudeInitID = "vramcalc-models"
	claudeInit   = `{"type":"control_request","request_id":"` + claudeInitID + `","request":{"subtype":"initialize"}}` + "\n"
)

// CLIModels asks a headless CLI which models it offers and the reasoning
// efforts each one takes. It spends no tokens.
func CLIModels(ctx context.Context, provider string) ([]Model, error) {
	if !HasCatalog(provider) {
		return nil, fmt.Errorf("%s cannot list its models", provider)
	}
	bin, err := exec.LookPath(provider)
	if err != nil {
		return nil, fmt.Errorf("%q is not on PATH", provider)
	}
	dir, err := os.MkdirTemp("", "vramcalc-models-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	if provider == "codex" {
		out, err := runCLI(ctx, bin, dir, "", "debug", "models")
		if err != nil {
			return nil, err
		}
		return parseCodexModels(out)
	}
	args := []string{"-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
		"--strict-mcp-config", "--no-session-persistence", "--tools", ""}
	list := func(args ...string) ([]Model, error) {
		out, err := runCLI(ctx, bin, dir, claudeInit, args...)
		if err != nil {
			return nil, err
		}
		return parseClaudeModels(out)
	}
	// --safe-mode keeps the user's hooks and plugins from running for a
	// listing; a build without the flag gets a second try.
	ms, err := list(append([]string{"--safe-mode"}, args...)...)
	if err != nil && ctx.Err() == nil {
		ms, err = list(args...)
	}
	return ms, err
}

// runCLI runs bin in dir and returns its stdout.
func runCLI(ctx context.Context, bin, dir, stdin string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, bin, args...)
	killTree(cmd)
	cmd.Dir = dir
	cmd.Stdin = strings.NewReader(stdin)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		name := filepath.Base(bin)
		if ctx.Err() != nil {
			return nil, fmt.Errorf("%s timed out", name)
		}
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = strings.TrimSpace(stdout.String())
		}
		return nil, fmt.Errorf("%s failed (%v): %s", name, err, snippet([]byte(lastLines(msg, 3))))
	}
	return stdout.Bytes(), nil
}

// parseClaudeModels reads the model list from the reply to claudeInit in
// `claude -p --output-format stream-json` output.
func parseClaudeModels(raw []byte) ([]Model, error) {
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 0, 1<<20), 32<<20)
	for sc.Scan() {
		var ev struct {
			Type     string `json:"type"`
			Response struct {
				Subtype   string `json:"subtype"`
				RequestID string `json:"request_id"`
				Error     string `json:"error"`
				Response  struct {
					Models []struct {
						Value       string   `json:"value"`
						Resolved    string   `json:"resolvedModel"`
						DisplayName string   `json:"displayName"`
						Description string   `json:"description"`
						Efforts     []string `json:"supportedEffortLevels"`
					} `json:"models"`
				} `json:"response"`
			} `json:"response"`
		}
		if json.Unmarshal(sc.Bytes(), &ev) != nil || ev.Type != "control_response" || ev.Response.RequestID != claudeInitID {
			continue
		}
		if ev.Response.Subtype != "success" {
			return nil, fmt.Errorf("claude did not list its models: %s", snippet([]byte(ev.Response.Error)))
		}
		var out []Model
		for _, m := range ev.Response.Response.Models {
			// "default" is what leaving the model unset already gives.
			if m.Value == "" || m.Value == "default" {
				continue
			}
			md := Model{ID: m.Value, Name: m.DisplayName, Note: m.Description, Efforts: m.Efforts}
			if m.Resolved != m.Value {
				md.Resolved = m.Resolved
			}
			out = append(out, md)
		}
		if len(out) == 0 {
			return nil, errors.New("claude listed no models")
		}
		return out, nil
	}
	return nil, errors.New("claude did not answer the model query (an older Claude Code?)")
}

// parseCodexModels reads `codex debug models`: the catalog the model picker
// shows, in its order.
func parseCodexModels(raw []byte) ([]Model, error) {
	var cat struct {
		Models []struct {
			Slug        string `json:"slug"`
			DisplayName string `json:"display_name"`
			Description string `json:"description"`
			Visibility  string `json:"visibility"`
			Priority    int    `json:"priority"`
			Levels      []struct {
				Effort string `json:"effort"`
			} `json:"supported_reasoning_levels"`
		} `json:"models"`
	}
	if err := json.Unmarshal(raw, &cat); err != nil {
		return nil, fmt.Errorf("unexpected codex model catalog: %s", snippet(raw))
	}
	sort.SliceStable(cat.Models, func(i, j int) bool { return cat.Models[i].Priority < cat.Models[j].Priority })
	var out []Model
	for _, m := range cat.Models {
		if m.Slug == "" || m.Visibility != "" && m.Visibility != "list" {
			continue // internal models the picker hides
		}
		md := Model{ID: m.Slug, Name: m.DisplayName, Note: m.Description}
		for _, l := range m.Levels {
			if l.Effort != "" {
				md.Efforts = append(md.Efforts, l.Effort)
			}
		}
		out = append(out, md)
	}
	if len(out) == 0 {
		return nil, errors.New("codex listed no models")
	}
	return out, nil
}

// FindModel returns the catalog entry for id: a listed id, or the full
// name behind an alias.
func FindModel(models []Model, id string) (Model, bool) {
	for _, m := range models {
		if m.ID == id {
			return m, true
		}
	}
	for _, m := range models {
		if id != "" && m.Resolved == id {
			return m, true
		}
	}
	return Model{}, false
}

// EffortsFor lists the reasoning efforts to offer for model id. A listed
// model gives its own. For the CLI's default ("") or an unlisted id, the
// model is not known here, so it is every effort some listed model takes.
func EffortsFor(models []Model, id string) []string {
	if m, ok := FindModel(models, id); ok {
		return m.Efforts
	}
	var out []string
	for _, m := range models {
		at := 0 // keep each model's order: insert after its previous effort
		for _, e := range m.Efforts {
			if i := slices.Index(out, e); i >= 0 {
				at = i + 1
				continue
			}
			out = slices.Insert(out, at, e)
			at++
		}
	}
	return out
}

// CheckEffort rejects an effort the catalog does not offer for the model.
// Claude Code only warns about an unknown --effort and runs at its default,
// so a typo would otherwise go unnoticed.
func CheckEffort(models []Model, c LLM) error {
	if c.Effort == "" || len(models) == 0 {
		return nil
	}
	offered := EffortsFor(models, c.Model)
	if slices.Contains(offered, c.Effort) {
		return nil
	}
	what := c.Provider
	if c.Model != "" {
		what += " model " + c.Model
	}
	if len(offered) == 0 {
		return fmt.Errorf("%s does not take a reasoning effort; drop --llm-effort", what)
	}
	return fmt.Errorf("%s has no effort %q; it takes: %s", what, c.Effort, strings.Join(offered, ", "))
}

// Models lists what the backend c offers: an endpoint's model ids, or a
// CLI's models with their efforts.
func Models(ctx context.Context, c LLM) ([]Model, error) {
	c, err := c.Resolve()
	if err != nil {
		return nil, err
	}
	be, err := New(c)
	if err != nil {
		return nil, err
	}
	if h, ok := be.(*httpBackend); ok {
		ids, err := h.listModels(ctx)
		return idModels(ids), err
	}
	return CLIModels(ctx, c.Provider)
}

func idModels(ids []string) []Model {
	var out []Model
	for _, id := range ids {
		out = append(out, Model{ID: id})
	}
	return out
}

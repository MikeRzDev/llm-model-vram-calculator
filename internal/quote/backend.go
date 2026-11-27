// Package quote asks a bring-your-own model (a local or hosted endpoint, or
// a headless coding-agent CLI) to price a complete machine that meets a
// configuration's minimum hardware in a given country.
package quote

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Providers are the supported backends.
var Providers = []string{"openai", "anthropic", "claude", "codex", "grok"}

// LLM is the user's model configuration.
type LLM struct {
	Provider  string `json:"provider"`              // one of Providers
	URL       string `json:"url,omitempty"`         // endpoint for openai / anthropic
	Model     string `json:"model,omitempty"`       // model id (optional for most local servers)
	APIKeyEnv string `json:"api_key_env,omitempty"` // env var holding the API key
	APIKey    string `json:"-"`                     // never saved
}

// Backend sends one prompt and returns the model's final text reply.
type Backend interface {
	Name() string
	// Browses reports whether the backend can search the web for prices.
	Browses() bool
	Complete(ctx context.Context, system, prompt string) (string, error)
}

// Follower is a Backend that can continue a conversation (used to repair an
// invalid JSON reply cheaply).
type Follower interface {
	FollowUp(ctx context.Context, system string, turns []string) (string, error)
}

// Resolve fills defaults: the provider from the URL and the API key.
func (c LLM) Resolve() (LLM, error) {
	c.Provider = strings.ToLower(strings.TrimSpace(c.Provider))
	c.URL = strings.TrimSpace(c.URL)
	if c.Provider == "" {
		switch {
		case c.URL == "":
			return c, errors.New("no model configured: pass --llm (" + strings.Join(Providers, ", ") + ") or --llm-url <endpoint>")
		case strings.Contains(c.URL, "/messages") || strings.Contains(c.URL, "anthropic"):
			c.Provider = "anthropic"
		default:
			c.Provider = "openai"
		}
	}
	known := false
	for _, p := range Providers {
		known = known || p == c.Provider
	}
	if !known {
		return c, fmt.Errorf("unknown --llm %q (one of %s)", c.Provider, strings.Join(Providers, ", "))
	}
	if c.APIKey == "" {
		for _, env := range c.keyEnvs() {
			if v := os.Getenv(env); v != "" {
				c.APIKey = v
				break
			}
		}
	}
	return c, nil
}

// keyEnvs lists the env vars checked for an API key, in order. The vendor
// variables (OPENAI_API_KEY, ANTHROPIC_API_KEY) are only sent to the vendor's
// own host, never to an arbitrary pasted endpoint.
func (c LLM) keyEnvs() []string {
	envs := []string{}
	if c.APIKeyEnv != "" {
		envs = append(envs, c.APIKeyEnv)
	}
	envs = append(envs, "VRAMCALC_LLM_KEY")
	host := ""
	if u, err := url.Parse(c.URL); err == nil {
		host = u.Hostname()
	}
	switch {
	case c.Provider == "openai" && host == "api.openai.com":
		envs = append(envs, "OPENAI_API_KEY")
	case c.Provider == "openai" && host == "api.x.ai":
		envs = append(envs, "XAI_API_KEY")
	case c.Provider == "anthropic" && host == "api.anthropic.com":
		envs = append(envs, "ANTHROPIC_API_KEY")
	}
	return envs
}

// New builds the backend for c (after Resolve).
func New(c LLM) (Backend, error) {
	switch c.Provider {
	case "openai", "anthropic":
		if c.URL == "" {
			return nil, fmt.Errorf("--llm %s needs --llm-url, e.g. http://localhost:8080/v1 (llama-server), http://localhost:11434/v1 (Ollama), http://localhost:1234/v1 (LM Studio)", c.Provider)
		}
		u, err := url.Parse(c.URL)
		if err != nil || u.Scheme == "" || u.Host == "" {
			return nil, fmt.Errorf("invalid --llm-url %q", c.URL)
		}
		h := &httpBackend{cfg: c, client: &http.Client{}}
		h.chatURL, h.modelsURL = endpoints(c.Provider, u)
		return h, nil
	case "claude", "codex", "grok":
		bin, err := exec.LookPath(c.Provider)
		if err != nil {
			return nil, fmt.Errorf("--llm %s: %q is not on PATH", c.Provider, c.Provider)
		}
		return &cliBackend{cfg: c, bin: bin}, nil
	}
	return nil, fmt.Errorf("unknown provider %q", c.Provider)
}

// endpoints derives the chat and model-list URLs from whatever the user
// pasted: a server root, a /v1 base, or the full chat endpoint.
func endpoints(provider string, u *url.URL) (chat, models string) {
	p := strings.TrimRight(u.Path, "/")
	suffix := "/chat/completions"
	if provider == "anthropic" {
		suffix = "/messages"
	}
	base := strings.TrimSuffix(p, suffix)
	if base == "" {
		base = "/v1" // a bare server root: every compatible server serves /v1
	}
	mk := func(path string) string {
		v := *u
		v.Path = path
		v.RawQuery = u.RawQuery
		return v.String()
	}
	return mk(base + suffix), mk(base + "/models")
}

// ---- OpenAI- and Anthropic-compatible HTTP endpoints ----

type httpBackend struct {
	cfg       LLM
	client    *http.Client
	chatURL   string
	modelsURL string
}

func (h *httpBackend) Name() string {
	m := h.cfg.Model
	if m == "" {
		m = "auto-detected model"
	}
	return fmt.Sprintf("%s-compatible endpoint %s (%s)", h.cfg.Provider, h.chatURL, m)
}

func (h *httpBackend) Browses() bool { return false }

func (h *httpBackend) official() bool {
	u, _ := url.Parse(h.chatURL)
	return u != nil && u.Hostname() == "api.anthropic.com"
}

func (h *httpBackend) setHeaders(r *http.Request) {
	r.Header.Set("Content-Type", "application/json")
	if h.cfg.APIKey == "" {
		return
	}
	if h.cfg.Provider == "anthropic" {
		r.Header.Set("x-api-key", h.cfg.APIKey)
		if h.official() {
			return
		}
	}
	r.Header.Set("Authorization", "Bearer "+h.cfg.APIKey)
}

// listModels returns the ids from the endpoint's model list.
func (h *httpBackend) listModels(ctx context.Context) ([]string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.modelsURL, nil)
	if err != nil {
		return nil, err
	}
	h.setHeaders(req)
	if h.cfg.Provider == "anthropic" {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("cannot reach %s: %w", h.modelsURL, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s returned %s: %s", h.modelsURL, resp.Status, snippet(raw))
	}
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("unexpected model list from %s: %s", h.modelsURL, snippet(raw))
	}
	var ids []string
	for _, d := range list.Data {
		ids = append(ids, d.ID)
	}
	return ids, nil
}

// model returns the configured model, or the first one the server lists.
func (h *httpBackend) model(ctx context.Context) string {
	if h.cfg.Model != "" {
		return h.cfg.Model
	}
	if h.official() {
		h.cfg.Model = "claude-opus-5-5"
		return h.cfg.Model
	}
	if ids, err := h.listModels(ctx); err == nil && len(ids) > 0 {
		h.cfg.Model = ids[0]
		return h.cfg.Model
	}
	// Single-model servers (llama-server) accept any name.
	return "default"
}

// Probe checks a backend without spending tokens: it lists an endpoint's
// models, or runs a CLI's --version. It returns a one-line status and, for
// endpoints, the model ids.
func Probe(ctx context.Context, c LLM) (string, []string, error) {
	c, err := c.Resolve()
	if err != nil {
		return "", nil, err
	}
	be, err := New(c)
	if err != nil {
		return "", nil, err
	}
	switch b := be.(type) {
	case *httpBackend:
		ids, err := b.listModels(ctx)
		if err != nil {
			return "", nil, err
		}
		if len(ids) == 0 {
			return "reachable; it lists no models (single-model servers accept any name)", nil, nil
		}
		return fmt.Sprintf("reachable; %d model(s): %s", len(ids), strings.Join(firstN(ids, 4), ", ")), ids, nil
	case *cliBackend:
		out, err := exec.CommandContext(ctx, b.bin, "--version").CombinedOutput()
		if err != nil {
			return "", nil, fmt.Errorf("%s --version failed: %v", b.bin, err)
		}
		v := strings.TrimSpace(lastLines(string(out), 1))
		return fmt.Sprintf("found %s (%s); sign-in is checked when you quote", b.bin, v), nil, nil
	}
	return "", nil, nil
}

// Installed reports whether a CLI provider is on PATH.
func Installed(provider string) bool {
	_, err := exec.LookPath(provider)
	return err == nil
}

func firstN(s []string, n int) []string {
	if len(s) > n {
		return append(s[:n:n], "…")
	}
	return s
}

func (h *httpBackend) Complete(ctx context.Context, system, prompt string) (string, error) {
	return h.FollowUp(ctx, system, []string{prompt})
}

// FollowUp sends alternating user / assistant turns (starting and ending
// with a user turn).
func (h *httpBackend) FollowUp(ctx context.Context, system string, turns []string) (string, error) {
	type msg struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	var msgs []msg
	if h.cfg.Provider == "openai" {
		msgs = append(msgs, msg{"system", system})
	}
	for i, t := range turns {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, msg{role, t})
	}
	model := h.model(ctx)
	var body any
	if h.cfg.Provider == "anthropic" {
		body = map[string]any{"model": model, "max_tokens": 16000, "system": system, "messages": msgs}
	} else {
		body = map[string]any{"model": model, "max_tokens": 8192, "messages": msgs}
	}
	buf, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.chatURL, bytes.NewReader(buf))
	if err != nil {
		return "", err
	}
	h.setHeaders(req)
	if h.cfg.Provider == "anthropic" {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	resp, err := h.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("calling %s: %w", h.chatURL, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%s returned %s: %s", h.chatURL, resp.Status, snippet(raw))
	}
	if h.cfg.Provider == "anthropic" {
		var r struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			StopReason string `json:"stop_reason"`
		}
		if err := json.Unmarshal(raw, &r); err != nil {
			return "", fmt.Errorf("unexpected reply from %s: %s", h.chatURL, snippet(raw))
		}
		if r.StopReason == "refusal" {
			return "", errors.New("the model declined the request")
		}
		var b strings.Builder
		for _, c := range r.Content {
			if c.Type == "text" {
				b.WriteString(c.Text)
			}
		}
		return b.String(), nil
	}
	var r struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &r); err != nil || len(r.Choices) == 0 {
		return "", fmt.Errorf("unexpected reply from %s: %s", h.chatURL, snippet(raw))
	}
	return r.Choices[0].Message.Content, nil
}

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > 300 {
		s = s[:300] + "…"
	}
	return s
}

// ---- headless agent CLIs ----

type cliBackend struct {
	cfg LLM
	bin string
}

func (c *cliBackend) Name() string {
	if c.cfg.Model != "" {
		return fmt.Sprintf("%s headless (%s)", c.cfg.Provider, c.cfg.Model)
	}
	return c.cfg.Provider + " headless"
}

func (c *cliBackend) Browses() bool { return true }

// Complete runs the CLI in an empty temporary directory, so the agent sees
// no project files, with only web tools (or a read-only sandbox) allowed.
func (c *cliBackend) Complete(ctx context.Context, system, prompt string) (string, error) {
	dir, err := os.MkdirTemp("", "vramcalc-quote-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	full := system + "\n\n" + prompt
	var args []string
	stdin := full
	lastFile := filepath.Join(dir, "last-message.txt")
	switch c.cfg.Provider {
	case "claude":
		args = []string{"-p", "--output-format", "json",
			"--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch",
			"--strict-mcp-config", "--no-session-persistence"}
		if c.cfg.Model != "" {
			args = append(args, "--model", c.cfg.Model)
		}
	case "codex":
		args = []string{"--search", "exec", "--skip-git-repo-check", "--ephemeral",
			"--sandbox", "read-only", "--color", "never", "-o", lastFile}
		if c.cfg.Model != "" {
			args = append(args, "-m", c.cfg.Model)
		}
		args = append(args, "-")
	case "grok":
		pf := filepath.Join(dir, "prompt.txt")
		if err := os.WriteFile(pf, []byte(full), 0o600); err != nil {
			return "", err
		}
		// dontAsk denies every tool call that would need approval (shell,
		// file writes), so injected web content can't make it act locally;
		// its web search stays available.
		args = []string{"--prompt-file", pf, "--output-format", "plain", "--no-subagents",
			"--permission-mode", "dontAsk"}
		if c.cfg.Model != "" {
			args = append(args, "-m", c.cfg.Model)
		}
		stdin = ""
	}
	cmd := exec.CommandContext(ctx, c.bin, args...)
	cmd.Dir = dir
	cmd.Stdin = strings.NewReader(stdin)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return "", fmt.Errorf("%s timed out: %w", c.cfg.Provider, ctx.Err())
		}
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = strings.TrimSpace(stdout.String())
		}
		return "", fmt.Errorf("%s failed (%v): %s", c.cfg.Provider, err, snippet([]byte(lastLines(msg, 6))))
	}
	switch c.cfg.Provider {
	case "claude":
		return claudeResult(stdout.Bytes())
	case "codex":
		b, err := os.ReadFile(lastFile)
		if err != nil || len(bytes.TrimSpace(b)) == 0 {
			return stdout.String(), nil
		}
		return string(b), nil
	}
	return stdout.String(), nil
}

// claudeResult extracts the final answer from `claude -p --output-format
// json`: either one result object or a list of events ending with one.
func claudeResult(raw []byte) (string, error) {
	type result struct {
		Type    string `json:"type"`
		IsError bool   `json:"is_error"`
		Result  string `json:"result"`
	}
	var events []result
	if err := json.Unmarshal(raw, &events); err != nil {
		var one result
		if err := json.Unmarshal(raw, &one); err != nil {
			return "", fmt.Errorf("unexpected claude output: %s", snippet(raw))
		}
		events = []result{one}
	}
	for i := len(events) - 1; i >= 0; i-- {
		if e := events[i]; e.Type == "result" {
			if e.IsError {
				return "", fmt.Errorf("claude: %s", snippet([]byte(e.Result)))
			}
			return e.Result, nil
		}
	}
	return "", fmt.Errorf("no result in claude output: %s", snippet(raw))
}

func lastLines(s string, n int) string {
	lines := strings.Split(s, "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

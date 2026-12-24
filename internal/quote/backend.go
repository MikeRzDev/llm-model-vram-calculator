// Package quote asks a bring-your-own model (a local or hosted endpoint, or
// a headless coding-agent CLI) to price a complete machine that meets a
// configuration's minimum hardware in a given country.
package quote

import (
	"bufio"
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
	"unicode"
	"unicode/utf8"

	"vramcalc/internal/browse"
)

// Providers are the supported backends.
var Providers = []string{"openai", "anthropic", "claude", "codex", "grok"}

// LLM is the user's model configuration.
type LLM struct {
	Provider string `json:"provider"`        // one of Providers
	URL      string `json:"url,omitempty"`   // endpoint for openai / anthropic
	Model    string `json:"model,omitempty"` // model id (optional for most local servers)
	// APIKey is read from the environment by Resolve. There is no flag,
	// prompt or saved setting for it: vramcalc never asks for a key.
	APIKey string `json:"-"`
	// Effort is the reasoning effort for claude / codex ("" = the CLI's own).
	Effort string `json:"effort,omitempty"`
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
	var err error
	if c.Effort, err = CleanEffort(c.Effort); err != nil {
		return c, err
	}
	if c.Effort != "" && !HasCatalog(c.Provider) {
		return c, fmt.Errorf("a reasoning effort (--llm-effort) applies to --llm claude or codex, not %s", c.Provider)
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
// own host over https, never to an arbitrary pasted endpoint.
func (c LLM) keyEnvs() []string {
	envs := []string{"VRAMCALC_LLM_KEY"}
	host := ""
	if u, err := url.Parse(c.URL); err == nil && u.Scheme == "https" {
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
		h := &httpBackend{cfg: c, client: &http.Client{CheckRedirect: keepKeyHome}}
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

// keepKeyHome drops the API key when an endpoint redirects to another host.
// (net/http does so for Authorization, but not for x-api-key.)
func keepKeyHome(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	if req.URL.Host != via[0].URL.Host || req.URL.Scheme != via[0].URL.Scheme {
		req.Header.Del("x-api-key")
		req.Header.Del("Authorization")
	}
	return nil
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
// endpoints, the models (CLIModels lists a CLI's).
func Probe(ctx context.Context, c LLM) (string, []Model, error) {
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
		return fmt.Sprintf("reachable; %d model(s): %s", len(ids), strings.Join(firstN(ids, 4), ", ")), idModels(ids), nil
	case *cliBackend:
		out, err := exec.CommandContext(ctx, b.bin, "--version").CombinedOutput()
		if err != nil {
			return "", nil, fmt.Errorf("%s --version failed: %v", b.bin, err)
		}
		v := lastLines(strings.TrimSpace(string(out)), 1)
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
	body := map[string]any{"model": model, "messages": msgs}
	switch u, _ := url.Parse(h.chatURL); {
	case h.cfg.Provider == "anthropic":
		body["max_tokens"], body["system"] = 16000, system
	case u != nil && u.Hostname() == "api.openai.com":
		// OpenAI deprecated max_tokens, and its reasoning models refuse it;
		// other servers may know only the old name.
		body["max_completion_tokens"] = 16000
	default:
		body["max_tokens"] = 8192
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
		if r.StopReason == "max_tokens" {
			return "", errCut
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
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &r); err != nil || len(r.Choices) == 0 {
		return "", fmt.Errorf("unexpected reply from %s: %s", h.chatURL, snippet(raw))
	}
	if r.Choices[0].FinishReason == "length" {
		return "", errCut
	}
	return r.Choices[0].Message.Content, nil
}

// errCut is a reply that ran out of tokens before its end.
var errCut = errors.New("the model's reply was cut at the token limit, before the quote was complete: use a model that reasons less, or give a local server a larger context")

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > 300 {
		s = cut(s, 300) + "…"
	}
	return s
}

// cut returns at most n bytes of s, without splitting a character.
func cut(s string, n int) string {
	for n > 0 && n < len(s) && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:min(n, len(s))]
}

// oneLine is text from a page or a model as one printable line: control
// characters (terminal escapes among them) and line breaks become spaces.
func oneLine(s string) string {
	return strings.Join(strings.FieldsFunc(s, func(r rune) bool { return unicode.IsSpace(r) || unicode.IsControl(r) }), " ")
}

// CompleteWithBrowser lets the endpoint's model drive the Camoufox browser:
// it asks for one tool call per chat turn (plain JSON, so it needs no
// tool-calling API) until it writes its answer. The pages it read are
// returned with the answer.
func (h *httpBackend) CompleteWithBrowser(ctx context.Context, system, prompt string, lv *Live) (string, []browse.Page, error) {
	var closeBrowser func()
	tb := &toolbox{shops: lv.shops(), cur: lv.currencies(),
		open: func() (Driver, error) {
			d, done, err := lv.Session(ctx)
			closeBrowser = done
			return d, err
		},
		emit: func(a Activity) { emit(ctx, a.Kind, a.Text) }}
	defer func() {
		if closeBrowser != nil {
			closeBrowser()
		}
	}()
	reply, err := driveChat(ctx, h, system, prompt+chatToolRules(browserTools(tb.shops)), tb)
	return reply, tb.Pages(), err
}

// ---- headless agent CLIs ----

type cliBackend struct {
	cfg LLM
	bin string
}

func (c *cliBackend) Name() string {
	var opts []string
	if c.cfg.Model != "" {
		opts = append(opts, c.cfg.Model)
	}
	if c.cfg.Effort != "" {
		opts = append(opts, c.cfg.Effort+" effort")
	}
	if len(opts) > 0 {
		return fmt.Sprintf("%s headless (%s)", c.cfg.Provider, strings.Join(opts, ", "))
	}
	return c.cfg.Provider + " headless"
}

func (c *cliBackend) Browses() bool { return true }

// Complete runs the CLI in an empty temporary directory, so the agent sees
// no project files, with only web tools (or a read-only sandbox) allowed.
func (c *cliBackend) Complete(ctx context.Context, system, prompt string) (string, error) {
	return c.run(ctx, system, prompt, "")
}

// CompleteWithBrowser runs the CLI with the Camoufox browser as its only
// tools, served to it by this same program as an MCP server. What the
// model does in the browser is reported as activity, and the pages it read
// are returned with its answer.
func (c *cliBackend) CompleteWithBrowser(ctx context.Context, system, prompt string, lv *Live) (string, []browse.Page, error) {
	journal, err := newJournal(lv)
	if err != nil {
		return "", nil, err
	}
	defer os.RemoveAll(journal)
	stop, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		followJournal(journal, func(a Activity) { emit(ctx, a.Kind, a.Text) }, stop)
	}()
	reply, err := c.run(ctx, system, prompt, journal)
	close(stop)
	<-done
	return reply, journalPagesRead(journal), err
}

// mcpName is the name the browser's MCP server is registered under.
const mcpName = "browser"

// run runs the CLI once. With a journal it gets the browser's MCP server
// (see ServeBrowserMCP) instead of its own web tools.
func (c *cliBackend) run(ctx context.Context, system, prompt, journal string) (string, error) {
	dir, err := os.MkdirTemp("", "vramcalc-quote-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	self, mcpArgs := "", []string{"--browser-mcp", journal}
	if journal != "" {
		if self, err = os.Executable(); err != nil {
			return "", fmt.Errorf("cannot find this program to serve the browser: %w", err)
		}
	}
	var tools, env []string
	for _, t := range browserTools([]string{"x"}) {
		tools = append(tools, "mcp__"+mcpName+"__"+t.Name)
	}
	full := system + "\n\n" + prompt
	var args []string
	stdin := full
	lastFile := filepath.Join(dir, "last-message.txt")
	switch c.cfg.Provider {
	case "claude":
		// stream-json: one event per line as it happens (searches, pages),
		// ending with the result.
		args = []string{"-p", "--output-format", "stream-json", "--verbose", "--strict-mcp-config", "--no-session-persistence"}
		if journal == "" {
			args = append(args, "--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch")
		} else {
			cfg, _ := json.Marshal(map[string]any{"mcpServers": map[string]any{
				mcpName: map[string]any{"command": self, "args": mcpArgs}}})
			args = append(args, "--tools", "", "--mcp-config", string(cfg), "--allowedTools", strings.Join(tools, ","))
		}
		if c.cfg.Model != "" {
			args = append(args, "--model", c.cfg.Model)
		}
		if c.cfg.Effort != "" {
			args = append(args, "--effort", c.cfg.Effort)
		}
	case "codex":
		// --ignore-user-config: `-c mcp_servers=...` merges into the user's
		// own server list instead of replacing it (Codex 0.170), so their
		// config.toml, with its tool servers (chrome-devtools, node_repl,
		// cua_repl...) and hooks, is not loaded at all. Auth still works.
		args = []string{"exec", "--json", "--ignore-user-config", "--skip-git-repo-check", "--ephemeral",
			"--sandbox", "read-only", "--color", "never", "-o", lastFile}
		// Never the user's own browser, computer use, or ChatGPT apps and
		// plugins (codex_apps: site deploys, page edits, its own web search):
		// a quote must not open their Chrome or act on their machine or
		// account.
		for _, f := range []string{"browser_use", "browser_use_external", "in_app_browser", "computer_use", "apps", "plugins"} {
			args = append(args, "--disable", f)
		}
		if journal == "" {
			args = append([]string{"--search"}, args...) // its own web search
		} else {
			// The browser is the only tool server, its calls are approved up
			// front (exec cannot ask), and Codex's own browsers and web
			// search are off: the model drives Camoufox and nothing else.
			q, _ := json.Marshal(self)
			a, _ := json.Marshal(mcpArgs)
			args = append(args,
				"-c", fmt.Sprintf(`mcp_servers={%s={command=%s,args=%s,default_tools_approval_mode="approve"}}`, mcpName, q, a),
				"-c", `web_search="disabled"`)
		}
		if c.cfg.Model != "" {
			args = append(args, "-m", c.cfg.Model)
		}
		if c.cfg.Effort != "" {
			args = append(args, "-c", `model_reasoning_effort="`+c.cfg.Effort+`"`)
		}
		args = append(args, "-")
	case "grok":
		pf := filepath.Join(dir, "prompt.txt")
		if err := os.WriteFile(pf, []byte(full), 0o600); err != nil {
			return "", err
		}
		// Grok offers far more than a quote may use: it reads files in every
		// permission mode, and by default it loads the tool servers, skills
		// and hooks of the user's Claude and Cursor setups (which is how a
		// quote once drove their Chrome). So its built-in tools are cut to
		// the ones named here, and those imports are off for the run.
		args = []string{"--prompt-file", pf, "--output-format", "plain", "--no-subagents", "--no-memory",
			"--permission-mode", "dontAsk"}
		for _, vendor := range []string{"CLAUDE", "CURSOR"} {
			for _, what := range []string{"MCPS", "SKILLS", "HOOKS", "RULES", "AGENTS"} {
				env = append(env, "GROK_"+vendor+"_"+what+"_ENABLED=false")
			}
		}
		if journal == "" {
			args = append(args, "--tools", "web_search,web_fetch") // its own web search, nothing else
		} else {
			// The browser's tool server comes from the project config of
			// this empty directory. Folder trust is what would stop a
			// project's server from starting; here the project is ours.
			q, _ := json.Marshal(self)
			a, _ := json.Marshal(mcpArgs)
			conf := fmt.Sprintf("[mcp_servers.%s]\ncommand = %s\nargs = %s\nenabled = true\n", mcpName, q, a)
			if err := os.MkdirAll(filepath.Join(dir, ".grok"), 0o700); err != nil {
				return "", err
			}
			if err := os.WriteFile(filepath.Join(dir, ".grok", "config.toml"), []byte(conf), 0o600); err != nil {
				return "", err
			}
			env = append(env, "GROK_FOLDER_TRUST=0")
			// todo_write is harmless and keeps the allowlist non-empty; the
			// gateway to tool servers (search_tool, use_tool) stays with it.
			args = append(args, "--disable-web-search", "--tools", "todo_write", "--allow", "MCPTool("+mcpName+"__*)")
		}
		if c.cfg.Model != "" {
			args = append(args, "-m", c.cfg.Model)
		}
		stdin = ""
	}
	cmd := exec.CommandContext(ctx, c.bin, args...)
	killTree(cmd)
	cmd.Dir = dir
	cmd.Stdin = strings.NewReader(stdin)
	if len(env) > 0 {
		cmd.Env = append(os.Environ(), env...)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return "", err
	}
	if err := cmd.Start(); err != nil {
		return "", fmt.Errorf("%s did not start: %w", c.cfg.Provider, err)
	}
	// Read the output as it comes: every line of claude and codex is an
	// event, reported as activity so the wait shows what is going on.
	var (
		plain  bytes.Buffer // output that is not events (grok)
		result []byte       // claude's result event
		last   string       // codex's latest message
		tail   []string     // the last lines, for an error message
	)
	rd := bufio.NewReaderSize(pipe, 1<<20)
	for {
		line, rerr := rd.ReadBytes('\n')
		if text := bytes.TrimSpace(line); len(text) > 0 {
			switch c.cfg.Provider {
			case "claude":
				if claudeEvent(ctx, text) {
					result = append([]byte(nil), text...)
				}
			case "codex":
				if m := codexEvent(ctx, text); m != "" {
					last = m
				}
			default:
				plain.Write(line)
			}
			if tail = append(tail, snippet(text)); len(tail) > 6 {
				tail = tail[1:]
			}
		}
		if rerr != nil {
			break
		}
	}
	if err := cmd.Wait(); err != nil {
		if ctx.Err() != nil {
			return "", fmt.Errorf("%s timed out: %w", c.cfg.Provider, ctx.Err())
		}
		if result != nil { // claude says why in its result
			if _, rerr := claudeResult(result); rerr != nil {
				return "", rerr
			}
		}
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = strings.Join(tail, "\n")
		}
		return "", fmt.Errorf("%s failed (%v): %s", c.cfg.Provider, err, snippet([]byte(lastLines(msg, 6))))
	}
	switch c.cfg.Provider {
	case "claude":
		if result == nil {
			return "", fmt.Errorf("no result in claude output: %s", snippet([]byte(strings.Join(tail, "\n"))))
		}
		return claudeResult(result)
	case "codex":
		b, err := os.ReadFile(lastFile)
		if err != nil || len(bytes.TrimSpace(b)) == 0 {
			return last, nil
		}
		return string(b), nil
	}
	return plain.String(), nil
}

// claudeResult extracts the final answer from claude's result event (or
// from a list of events ending with one, as --output-format json prints).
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

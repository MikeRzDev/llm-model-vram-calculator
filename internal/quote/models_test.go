package quote

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// claudeInitReply is `claude -p --output-format stream-json` answering the
// initialize request (Claude Code 2.1.332, trimmed): one event per line.
const claudeInitReply = `{"type":"system","subtype":"hook_started","hook_name":"SessionStart:startup"}
not json at all
{"type":"control_response","response":{"subtype":"success","request_id":"someone-else","response":{"models":[{"value":"wrong"}]}}}
` + `{"type":"control_response","response":{"subtype":"success","request_id":"vramcalc-models","response":{"commands":[],"models":[` +
	`{"value":"default","resolvedModel":"claude-opus-5-5","displayName":"Default (recommended)","description":"Opus 5.5 · Best for everyday, complex tasks","supportsEffort":true,"supportedEffortLevels":["low","medium","high","xhigh","max"]},` +
	`{"value":"opus","resolvedModel":"claude-opus-5-5","displayName":"Opus 5.5","description":"For complex work and everyday tasks","supportsEffort":true,"supportedEffortLevels":["low","medium","high","xhigh","max"]},` +
	`{"value":"claude-haiku-4-5-20251001","resolvedModel":"claude-haiku-4-5-20251001","displayName":"Haiku 4.5","description":"Fastest for quick answers","supportsThinkingOff":true},` +
	`{"value":"claude-sonnet-4-6","resolvedModel":"claude-sonnet-4-6","displayName":"Sonnet 4.6","description":"Efficient for routine tasks","supportsEffort":true,"supportedEffortLevels":["low","medium","high","max"]}],` +
	`"account":{"apiProvider":"firstParty"}}}}` + "\n"

// codexCatalog is `codex debug models` (codex-cli 0.170.0, trimmed).
const codexCatalog = `{"models":[
 {"slug":"gpt-6-luna","display_name":"GPT-6-Luna","description":"Small and quick.","visibility":"list","priority":8,
  "supported_reasoning_levels":[{"effort":"low","description":"x"},{"effort":"medium"},{"effort":"high"},{"effort":"xhigh"},{"effort":"max"}]},
 {"slug":"gpt-reserve","display_name":"GPT-Reserve","visibility":"hide","priority":4,"supported_reasoning_levels":[{"effort":"low"}]},
 {"slug":"gpt-6.2-sol","display_name":"GPT-6.2-Sol","description":"Fast, go-to model for coding and everyday work.","default_reasoning_level":"low","visibility":"list","priority":1,
  "supported_reasoning_levels":[{"effort":"low"},{"effort":"medium"},{"effort":"high"},{"effort":"xhigh"},{"effort":"max"},{"effort":"ultra"}],
  "base_instructions":"You are Codex"}]}`

func TestParseClaudeModels(t *testing.T) {
	ms, err := parseClaudeModels([]byte(claudeInitReply))
	if err != nil {
		t.Fatal(err)
	}
	// "default" is dropped: leaving the model unset already means it.
	if len(ms) != 3 || ms[0].ID != "opus" || ms[0].Resolved != "claude-opus-5-5" || ms[0].Name != "Opus 5.5" {
		t.Fatalf("models = %+v", ms)
	}
	if got := strings.Join(ms[0].Efforts, ","); got != "low,medium,high,xhigh,max" {
		t.Errorf("opus efforts = %s", got)
	}
	if ms[1].Resolved != "" || len(ms[1].Efforts) != 0 {
		t.Errorf("Haiku 4.5 takes no effort and is no alias: %+v", ms[1])
	}
	for _, bad := range []string{"", `{"type":"result","result":"hi"}`,
		`{"type":"control_response","response":{"subtype":"error","request_id":"vramcalc-models","error":"nope"}}`,
		`{"type":"control_response","response":{"subtype":"success","request_id":"vramcalc-models","response":{"models":[]}}}`} {
		if ms, err := parseClaudeModels([]byte(bad)); err == nil {
			t.Errorf("%q parsed as %+v", bad, ms)
		}
	}
}

func TestParseCodexModels(t *testing.T) {
	ms, err := parseCodexModels([]byte(codexCatalog))
	if err != nil {
		t.Fatal(err)
	}
	// By priority, without the hidden model.
	if len(ms) != 2 || ms[0].ID != "gpt-6.2-sol" || ms[1].ID != "gpt-6-luna" {
		t.Fatalf("models = %+v", ms)
	}
	if got := strings.Join(ms[0].Efforts, ","); got != "low,medium,high,xhigh,max,ultra" {
		t.Errorf("efforts = %s", got)
	}
	for _, bad := range []string{"", "error: unrecognized subcommand 'models'", `{"models":[]}`} {
		if _, err := parseCodexModels([]byte(bad)); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

func TestEfforts(t *testing.T) {
	ms, _ := parseClaudeModels([]byte(claudeInitReply))
	for id, want := range map[string]string{
		"opus":                      "low,medium,high,xhigh,max",
		"claude-opus-5-5":           "low,medium,high,xhigh,max", // the name behind the alias
		"claude-sonnet-4-6":         "low,medium,high,max",
		"claude-haiku-4-5-20251001": "",
		// The CLI's default and unlisted ids: every effort some model takes, in order.
		"":             "low,medium,high,xhigh,max",
		"claude-other": "low,medium,high,xhigh,max",
	} {
		if got := strings.Join(EffortsFor(ms, id), ","); got != want {
			t.Errorf("EffortsFor(%q) = %s, want %s", id, got, want)
		}
	}
	cx, _ := parseCodexModels([]byte(codexCatalog))
	if got := strings.Join(EffortsFor(cx, ""), ","); got != "low,medium,high,xhigh,max,ultra" {
		t.Errorf("codex default efforts = %s", got)
	}

	for _, c := range []struct {
		llm LLM
		ok  bool
	}{
		{LLM{Provider: "claude", Model: "opus", Effort: "xhigh"}, true},
		{LLM{Provider: "claude", Model: "opus"}, true},
		{LLM{Provider: "claude", Effort: "max"}, true},
		{LLM{Provider: "claude", Model: "claude-sonnet-4-6", Effort: "xhigh"}, false},
		{LLM{Provider: "claude", Model: "claude-haiku-4-5-20251001", Effort: "low"}, false},
		{LLM{Provider: "claude", Effort: "ultra"}, false},
	} {
		if err := CheckEffort(ms, c.llm); (err == nil) != c.ok {
			t.Errorf("CheckEffort(%+v) = %v", c.llm, err)
		}
	}
	if err := CheckEffort(nil, LLM{Provider: "claude", Effort: "anything"}); err != nil {
		t.Errorf("no catalog must not reject: %v", err)
	}
}

func TestResolveEffort(t *testing.T) {
	c, err := LLM{Provider: "codex", Effort: " High "}.Resolve()
	if err != nil || c.Effort != "high" {
		t.Errorf("%+v %v", c, err)
	}
	for _, bad := range []LLM{
		{Provider: "codex", Effort: `high" other="x`},
		{Provider: "grok", Effort: "high"},
		{URL: "http://localhost:8080/v1", Effort: "high"},
	} {
		if _, err := bad.Resolve(); err == nil {
			t.Errorf("%+v resolved", bad)
		}
	}
}

// fakeCLIs puts stand-ins for claude and codex on PATH. They log their
// arguments (one "arg:" line each, "run-end" after a run) to the returned file.
func fakeCLIs(t *testing.T) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	dir := t.TempDir()
	log := filepath.Join(dir, "args.log")
	for name, body := range map[string]string{
		"claude": `for a in "$@"; do
  if [ "$a" = "--safe-mode" ] && [ -n "$FAKE_NO_SAFE_MODE" ]; then echo "error: unknown option '--safe-mode'" >&2; exit 1; fi
done
case " $* " in
  *" --input-format "*) cat "$FAKE_DIR/claude-init.jsonl" ;;
  *) cat "$FAKE_DIR/claude-quote.jsonl" ;;
esac`,
		"grok": `for v in GROK_FOLDER_TRUST GROK_CLAUDE_MCPS_ENABLED GROK_CURSOR_MCPS_ENABLED GROK_CLAUDE_SKILLS_ENABLED GROK_CLAUDE_HOOKS_ENABLED; do
  eval "printf 'arg:env:%s=%s\\n' $v \"\$$v\"" >> "$FAKE_DIR/args.log"
done
if [ -f .grok/config.toml ]; then printf 'arg:project:%s\n' "$(tr '\n' ' ' < .grok/config.toml)" >> "$FAKE_DIR/args.log"; fi
echo run-end >> "$FAKE_DIR/args.log"
printf 'grok says hi'`,
		"codex": `if [ "$1" = "debug" ]; then cat "$FAKE_DIR/codex-models.json"; exit 0; fi
cat "$FAKE_DIR/codex-quote.jsonl"
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then printf 'codex says hi' > "$2"; fi
  shift
done`,
	} {
		script := "#!/bin/sh\nfor a in \"$@\"; do printf 'arg:%s\\n' \"$a\" >> \"$FAKE_DIR/args.log\"; done\necho run-end >> \"$FAKE_DIR/args.log\"\n" + body + "\n"
		if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	os.WriteFile(filepath.Join(dir, "claude-init.jsonl"), []byte(claudeInitReply), 0o644)
	os.WriteFile(filepath.Join(dir, "claude-quote.jsonl"), []byte(claudeStream), 0o644)
	os.WriteFile(filepath.Join(dir, "codex-quote.jsonl"), []byte(codexStream), 0o644)
	os.WriteFile(filepath.Join(dir, "codex-models.json"), []byte(codexCatalog), 0o644)
	t.Setenv("FAKE_DIR", dir)
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	return log
}

// runs returns the argument lists logged since the file was last cleared.
func runs(t *testing.T, log string) [][]string {
	t.Helper()
	b, err := os.ReadFile(log)
	if err != nil {
		t.Fatal(err)
	}
	os.Remove(log)
	var out [][]string
	for _, run := range strings.Split(strings.TrimSuffix(string(b), "run-end\n"), "run-end\n") {
		var args []string
		for _, l := range strings.Split(strings.TrimSuffix(run, "\n"), "\n") {
			args = append(args, strings.TrimPrefix(l, "arg:")) // an argument may be empty
		}
		out = append(out, args)
	}
	return out
}

func TestCLIModels(t *testing.T) {
	log := fakeCLIs(t)
	ctx := context.Background()

	ms, err := CLIModels(ctx, "claude")
	if err != nil || len(ms) != 3 {
		t.Fatalf("claude: %+v %v", ms, err)
	}
	// One run, in safe mode, with no tools and no prompt.
	if r := runs(t, log); len(r) != 1 || !slices.Contains(r[0], "--safe-mode") || !slices.Contains(r[0], "-p") {
		t.Errorf("claude runs = %q", r)
	}

	// A build without --safe-mode is asked again without it.
	t.Setenv("FAKE_NO_SAFE_MODE", "1")
	if ms, err := CLIModels(ctx, "claude"); err != nil || len(ms) != 3 {
		t.Fatalf("claude without --safe-mode: %+v %v", ms, err)
	}
	if r := runs(t, log); len(r) != 2 || slices.Contains(r[1], "--safe-mode") {
		t.Errorf("fallback runs = %q", r)
	}

	ms, err = CLIModels(ctx, "codex")
	if err != nil || len(ms) != 2 || ms[0].ID != "gpt-6.2-sol" {
		t.Fatalf("codex: %+v %v", ms, err)
	}
	if r := runs(t, log); len(r) != 1 || strings.Join(r[0], " ") != "debug models" {
		t.Errorf("codex runs = %q", r)
	}

	if _, err := CLIModels(ctx, "grok"); err == nil {
		t.Error("grok has no catalog")
	}
	// Models covers both kinds of backend.
	if ms, err := Models(ctx, LLM{Provider: "codex"}); err != nil || len(ms) != 2 {
		t.Errorf("Models(codex) = %+v %v", ms, err)
	}
}

func TestCLIPassesModelAndEffort(t *testing.T) {
	log := fakeCLIs(t)
	for _, c := range []struct {
		llm  LLM
		want []string // consecutive arguments
		not  string
	}{
		{LLM{Provider: "claude", Model: "opus", Effort: "xhigh"}, []string{"--model", "opus", "--effort", "xhigh"}, ""},
		{LLM{Provider: "claude"}, nil, "--effort"},
		{LLM{Provider: "codex", Model: "gpt-6.2-sol", Effort: "high"}, []string{"-m", "gpt-6.2-sol", "-c", `model_reasoning_effort="high"`}, ""},
		{LLM{Provider: "codex"}, nil, "model_reasoning_effort"},
	} {
		llm, err := c.llm.Resolve()
		if err != nil {
			t.Fatal(err)
		}
		be, err := New(llm)
		if err != nil {
			t.Fatal(err)
		}
		out, err := be.Complete(context.Background(), "system", "prompt")
		if err != nil || !strings.Contains(out, "says hi") {
			t.Fatalf("%+v: %q %v", c.llm, out, err)
		}
		args := runs(t, log)[0]
		if len(c.want) > 0 && !strings.Contains(strings.Join(args, "\x00"), strings.Join(c.want, "\x00")) {
			t.Errorf("%+v ran with %q, want %q", c.llm, args, c.want)
		}
		if c.not != "" && strings.Contains(strings.Join(args, " "), c.not) {
			t.Errorf("%+v ran with %q", c.llm, args)
		}
		if c.llm.Effort != "" && !strings.Contains(be.Name(), c.llm.Effort+" effort") {
			t.Errorf("name %q does not show the effort", be.Name())
		}
	}
}

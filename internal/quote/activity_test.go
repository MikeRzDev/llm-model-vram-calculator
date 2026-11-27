package quote

import (
	"context"
	"strings"
	"testing"
)

// claudeStream is what `claude -p --output-format stream-json --verbose`
// printed for a small web task (Claude Code 2.1.332; ids and long texts cut).
const claudeStream = `{"type":"system","subtype":"hook_started","hook_name":"SessionStart:startup"}
{"type":"system","subtype":"init","model":"claude-haiku-5-5","permissionMode":"bypassPermissions"}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_01","name":"WebSearch","input":{"query":"RTX 5090 MSRP","mode":"standard"},"caller":{"type":"direct"}}]}}
{"type":"rate_limit_event","rate_limit_info":{}}
{"type":"user","message":{"role":"user","content":[{"tool_use_id":"toolu_01","type":"tool_result","content":"Web search results for query: ..."}]}}
{"type":"system","subtype":"thinking_tokens","estimated_tokens":179,"estimated_tokens_delta":129}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"sig"}]}}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_02","name":"WebFetch","input":{"url":"https://www.hothardware.com/news/geforce-rtx-5090-gpus-at-msrp/","prompt":"What is the MSRP?"},"caller":{"type":"direct"}}]}}
{"type":"user","message":{"role":"user","content":"a plain string"}}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_03","name":"mcp__browser__open_page","input":{"url":"https://www.newegg.com/p/1"}}]}}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"claude says hi"}]}}
{"type":"result","subtype":"success","is_error":false,"result":"claude says hi","num_turns":3}
`

// codexStream is what `codex exec --json` printed for the same task
// (codex-cli 0.170.0; results cut).
const codexStream = `{"type":"thread.started","thread_id":"01a21ba1"}
{"type":"item.completed","item":{"id":"item_0","type":"error","message":"a config warning"}}
{"type":"turn.started"}
{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"I’ll check NVIDIA’s published price."}}
{"type":"item.started","item":{"id":"exec-1","type":"web_search","query":"","action":{"type":"other"}}}
{"type":"item.completed","item":{"id":"exec-1","type":"web_search","query":"RTX 5090 MSRP","action":{"type":"search","query":"RTX 5090 MSRP"},"results":[{"type":"text_result","domain":"www.tomshardware.com"}]}}
{"type":"item.started","item":{"id":"exec-2","type":"web_search","query":"","action":{"type":"other"}}}
{"type":"item.completed","item":{"id":"exec-2","type":"web_search","query":"","action":{"type":"other"},"results":[{"type":"text_result","domain":"www.nvidia.com","snippet":"Total lines: 568"}]}}
{"type":"item.completed","item":{"id":"item_5","type":"agent_message","text":"codex says hi"}}
{"type":"turn.completed","usage":{"input_tokens":93558,"output_tokens":123}}
`

// collect gathers the activity reported under the returned context.
func collect() (context.Context, *[]string) {
	var got []string
	return withActivity(context.Background(), func(a Activity) { got = append(got, a.Kind+"|"+a.Text) }), &got
}

func TestClaudeEvents(t *testing.T) {
	ctx, got := collect()
	results := 0
	for _, line := range strings.Split(strings.TrimSpace(claudeStream), "\n") {
		if claudeEvent(ctx, []byte(line)) {
			results++
		}
	}
	want := []string{
		"note|model: claude-haiku-5-5",
		"search|RTX 5090 MSRP",
		"status|thinking (about 179 tokens)",
		"status|thinking",
		"page|hothardware.com/news/geforce-rtx-5090-gpus-at-msrp",
		"note|claude says hi",
	}
	if results != 1 || strings.Join(*got, "\n") != strings.Join(want, "\n") {
		t.Errorf("results %d, activity:\n%s\nwant:\n%s", results, strings.Join(*got, "\n"), strings.Join(want, "\n"))
	}
	// Anything else on the stream is ignored, not fatal.
	for _, line := range []string{"", "not json", `{"type":"assistant","message":{"content":"text"}}`, `[1,2]`} {
		if claudeEvent(ctx, []byte(line)) {
			t.Errorf("%q taken for a result", line)
		}
	}
}

func TestCodexEvents(t *testing.T) {
	ctx, got := collect()
	last := ""
	for _, line := range strings.Split(strings.TrimSpace(codexStream), "\n") {
		if m := codexEvent(ctx, []byte(line)); m != "" {
			last = m
		}
	}
	want := []string{
		"status|thinking",
		"note|I’ll check NVIDIA’s published price.",
		"status|searching the web",
		"search|RTX 5090 MSRP",
		"status|searching the web",
		"page|nvidia.com",
		"note|codex says hi",
	}
	if last != "codex says hi" || strings.Join(*got, "\n") != strings.Join(want, "\n") {
		t.Errorf("last %q, activity:\n%s\nwant:\n%s", last, strings.Join(*got, "\n"), strings.Join(want, "\n"))
	}
}

func TestSayAndActivityText(t *testing.T) {
	ctx, got := collect()
	say(ctx, `{"country":"Mexico","quotes":[]}`)                  // the answer itself
	say(ctx, "```json\n{}\n```")                                  // fenced
	say(ctx, strings.Repeat("a long explanation of prices ", 12)) // too long for a log line
	say(ctx, "  Checking two\n retailers first.  ")
	want := "status|writing the quote\nstatus|writing the quote\nstatus|writing the quote\nnote|Checking two retailers first."
	if strings.Join(*got, "\n") != want {
		t.Errorf("activity:\n%s", strings.Join(*got, "\n"))
	}
	for in, want := range map[Activity]string{
		{Kind: "search", Text: "rtx 5090"}:     "searching: rtx 5090",
		{Kind: "page", Text: "nvidia.com/x"}:   "reading: nvidia.com/x",
		{Kind: "price", Text: "$1,999 at B&H"}: "found: $1,999 at B&H",
		{Kind: "note", Text: "model: sonnet"}:  "model: sonnet",
	} {
		if got := in.String(); got != want {
			t.Errorf("%+v = %q, want %q", in, got, want)
		}
	}
	if pageName("https://www.amazon.com.mx/dp/B0XYZ/?tag=1") != "amazon.com.mx/dp/B0XYZ" || pageName("not a url") != "not a url" {
		t.Error("pageName")
	}
}

// A CLI's events reach the caller while it runs, and the answer still comes
// back whole.
func TestCLIReportsActivity(t *testing.T) {
	log := fakeCLIs(t)
	for provider, want := range map[string][]string{
		"claude": {"search|RTX 5090 MSRP", "page|hothardware.com/news/geforce-rtx-5090-gpus-at-msrp"},
		"codex":  {"search|RTX 5090 MSRP", "page|nvidia.com"},
	} {
		be, err := New(LLM{Provider: provider})
		if err != nil {
			t.Fatal(err)
		}
		ctx, got := collect()
		out, err := be.Complete(ctx, "system", "prompt")
		if err != nil || out != provider+" says hi" {
			t.Fatalf("%s: %q %v", provider, out, err)
		}
		all := strings.Join(*got, "\n")
		for _, w := range want {
			if !strings.Contains(all, w) {
				t.Errorf("%s did not report %q:\n%s", provider, w, all)
			}
		}
		args := strings.Join(runs(t, log)[0], " ")
		if provider == "claude" && !strings.Contains(args, "--output-format stream-json --verbose") ||
			provider == "codex" && !strings.Contains(args, "exec --json") {
			t.Errorf("%s was not asked for its events: %s", provider, args)
		}
	}
}

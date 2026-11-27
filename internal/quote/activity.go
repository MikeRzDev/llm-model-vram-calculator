package quote

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
)

// Activity is one thing a running quote is doing: a web search, a page
// being read, a price found. It is what keeps a quote that takes minutes
// from looking stuck.
type Activity struct {
	// Kind is "search", "page", "price" or "note". "status" is transient
	// (thinking, writing the reply): only the latest one matters.
	Kind string
	Text string
}

// Verb is how a kind reads in a log line.
func (a Activity) Verb() string {
	switch a.Kind {
	case "search":
		return "searching"
	case "page":
		return "reading"
	case "price":
		return "found"
	}
	return ""
}

// String is the activity as one line: "searching: rtx 5090 precio".
func (a Activity) String() string {
	if v := a.Verb(); v != "" {
		return v + ": " + a.Text
	}
	return a.Text
}

type activityKey struct{}

// withActivity lets the backend running under ctx report what it does.
func withActivity(ctx context.Context, fn func(Activity)) context.Context {
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, activityKey{}, fn)
}

func emit(ctx context.Context, kind, text string) {
	text = strings.Join(strings.Fields(text), " ")
	if fn, ok := ctx.Value(activityKey{}).(func(Activity)); ok && text != "" {
		fn(Activity{Kind: kind, Text: text})
	}
}

// pageName shortens a URL to what tells pages apart: the host and path.
func pageName(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return raw
	}
	return strings.TrimPrefix(u.Host, "www.") + strings.TrimSuffix(u.Path, "/")
}

// say reports a line the agent wrote before its answer ("I'll check the
// retailer first"). The answer itself is a long JSON object: that is
// "writing the quote".
func say(ctx context.Context, text string) {
	text = strings.TrimSpace(text)
	switch {
	case text == "":
	case len(text) > 200 || strings.HasPrefix(text, "{") || strings.HasPrefix(text, "```"):
		emit(ctx, "status", "writing the quote")
	default:
		emit(ctx, "note", text)
	}
}

// claudeEvent reports one line of `claude -p --output-format stream-json`.
// It returns true for the final result event.
func claudeEvent(ctx context.Context, line []byte) (isResult bool) {
	var ev struct {
		Type    string `json:"type"`
		Subtype string `json:"subtype"`
		Model   string `json:"model"`
		Tokens  int    `json:"estimated_tokens"`
		Message struct {
			Content []struct {
				Type  string `json:"type"`
				Name  string `json:"name"`
				Text  string `json:"text"`
				Input struct {
					Query string `json:"query"`
					URL   string `json:"url"`
				} `json:"input"`
			} `json:"content"`
		} `json:"message"`
	}
	// A tool result's content can be a plain string, which fails the struct
	// above; the type is all that matters for those.
	if json.Unmarshal(line, &ev) != nil && ev.Type == "" {
		return false
	}
	switch {
	case ev.Type == "result":
		return true
	case ev.Type == "system" && ev.Subtype == "init" && ev.Model != "":
		emit(ctx, "note", "model: "+ev.Model)
	case ev.Type == "system" && ev.Subtype == "thinking_tokens":
		emit(ctx, "status", fmt.Sprintf("thinking (about %d tokens)", ev.Tokens))
	case ev.Type == "assistant":
		for _, b := range ev.Message.Content {
			switch {
			case b.Type == "thinking":
				emit(ctx, "status", "thinking")
			case b.Type == "text":
				say(ctx, b.Text)
			case b.Type == "tool_use" && strings.HasPrefix(b.Name, "mcp__"+mcpName+"__"):
				// the browser reports its own steps, as it takes them
			case b.Type == "tool_use" && b.Input.Query != "":
				emit(ctx, "search", b.Input.Query)
			case b.Type == "tool_use" && b.Input.URL != "":
				emit(ctx, "page", pageName(b.Input.URL))
			case b.Type == "tool_use":
				emit(ctx, "note", "using "+b.Name)
			}
		}
	}
	return false
}

// codexEvent reports one line of `codex exec --json`. It returns the text
// of an agent message, the last of which is the answer.
func codexEvent(ctx context.Context, line []byte) (message string) {
	var ev struct {
		Type string `json:"type"`
		Item struct {
			Type   string `json:"type"`
			Query  string `json:"query"`
			Text   string `json:"text"`
			Action struct {
				Type  string `json:"type"`
				Query string `json:"query"`
				URL   string `json:"url"`
			} `json:"action"`
			Results []struct {
				Domain string `json:"domain"`
			} `json:"results"`
		} `json:"item"`
	}
	if json.Unmarshal(line, &ev) != nil {
		return ""
	}
	it := ev.Item
	switch {
	case ev.Type == "turn.started":
		emit(ctx, "status", "thinking")
	case ev.Type == "item.started" && it.Type == "web_search":
		emit(ctx, "status", "searching the web")
	case ev.Type == "item.completed" && it.Type == "web_search":
		q := it.Action.Query
		if q == "" {
			q = it.Query
		}
		switch {
		case q != "":
			emit(ctx, "search", q)
		case it.Action.URL != "":
			emit(ctx, "page", pageName(it.Action.URL))
		case len(it.Results) > 0 && it.Results[0].Domain != "":
			// an opened page: only its site is reported
			emit(ctx, "page", strings.TrimPrefix(it.Results[0].Domain, "www."))
		}
	case ev.Type == "item.completed" && it.Type == "reasoning":
		emit(ctx, "status", "thinking")
	case ev.Type == "item.completed" && it.Type == "agent_message":
		say(ctx, it.Text)
		return it.Text
	}
	return ""
}

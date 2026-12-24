package hf

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Client is a minimal Hugging Face Hub client.
type Client struct {
	HTTP     *http.Client
	Token    string
	Endpoint string // default https://huggingface.co
}

// NewClient returns a client using token, or HF_TOKEN / HUGGING_FACE_HUB_TOKEN
// from the environment when token is empty.
func NewClient(token string) *Client {
	if token == "" {
		token = os.Getenv("HF_TOKEN")
	}
	if token == "" {
		token = os.Getenv("HUGGING_FACE_HUB_TOKEN")
	}
	return &Client{
		HTTP:     &http.Client{Timeout: 60 * time.Second},
		Token:    token,
		Endpoint: "https://huggingface.co",
	}
}

// ErrAuth is returned for 401/403 responses (gated or private repos).
// Hugging Face gives the same answer for a repo that does not exist.
var ErrAuth = errors.New("access denied: the repo does not exist (check the spelling), or it is gated or private (accept its license on huggingface.co and set HF_TOKEN)")

// ErrNotFound is returned for 404 responses.
var ErrNotFound = errors.New("not found on Hugging Face")

func (c *Client) newRequest(ctx context.Context, rawURL string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "vramcalc/1.0")
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	return req, nil
}

func (c *Client) do(req *http.Request) (*http.Response, error) {
	resp, err := c.HTTP.Do(req)
	if err != nil {
		var dns *net.DNSError
		if errors.As(err, &dns) && dns.IsNotFound {
			return nil, err // offline, or no such host: it will not appear in a second
		}
		return nil, &passing{err: err}
	}
	switch code := resp.StatusCode; {
	case code == http.StatusUnauthorized || code == http.StatusForbidden:
		resp.Body.Close()
		return nil, ErrAuth
	case code == http.StatusNotFound:
		resp.Body.Close()
		return nil, fmt.Errorf("%w: %s", ErrNotFound, req.URL.Path)
	case code >= 400:
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		resp.Body.Close()
		err := fmt.Errorf("GET %s: HTTP %d: %s", req.URL.Path, code, strings.TrimSpace(string(body)))
		if code != http.StatusTooManyRequests && code < 500 {
			return nil, err
		}
		wait, _ := strconv.Atoi(resp.Header.Get("Retry-After"))
		if wait > maxRetryAfter {
			return nil, fmt.Errorf("%w (Hugging Face asks to wait %d seconds)", err, wait)
		}
		return nil, &passing{err: err, wait: time.Duration(wait) * time.Second}
	}
	return resp, nil
}

// passing is a failure that may be gone on the next try: a dropped
// connection, a 429 or a 5xx.
type passing struct {
	err  error
	wait time.Duration // what the server asked for
}

func (p *passing) Error() string { return p.err.Error() }
func (p *passing) Unwrap() error { return p.err }

const (
	maxTries      = 3
	maxRetryAfter = 10 // seconds; a longer wait is reported instead
)

// retryDelay is the pause before the second try; it triples for the third.
var retryDelay = 500 * time.Millisecond

// get requests rawURL and hands the response to read, again when either
// fails in passing. rng is a Range header, "" for the whole file.
func (c *Client) get(ctx context.Context, rawURL, rng string, read func(*http.Response) error) error {
	for try, delay := 1, retryDelay; ; try, delay = try+1, delay*3 {
		req, err := c.newRequest(ctx, rawURL)
		if err != nil {
			return err
		}
		if rng != "" {
			req.Header.Set("Range", rng)
		}
		resp, err := c.do(req)
		if err == nil {
			err = read(resp)
			resp.Body.Close()
		}
		var p *passing
		if err == nil || !errors.As(err, &p) || try == maxTries || ctx.Err() != nil {
			return err
		}
		select {
		case <-time.After(max(delay, p.wait)):
		case <-ctx.Done():
			return err
		}
	}
}

// readBody reads up to n bytes; a connection that breaks on the way is worth
// another try.
func readBody(resp *http.Response, n int64) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(resp.Body, n))
	if err != nil {
		return nil, &passing{err: fmt.Errorf("the connection broke: %w", err)}
	}
	return b, nil
}

// maxJSON bounds an API reply (a page of a file listing is about 200 KB).
const maxJSON = 64 << 20

func (c *Client) getJSON(ctx context.Context, rawURL string, v any) (hdr http.Header, err error) {
	err = c.get(ctx, rawURL, "", func(resp *http.Response) error {
		b, err := readBody(resp, maxJSON)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, v); err != nil {
			return fmt.Errorf("decode %s: %w", rawURL, err)
		}
		hdr = resp.Header
		return nil
	})
	return hdr, err
}

// ModelInfo is the subset of /api/models/{repo} that we use.
type ModelInfo struct {
	ID          string          `json:"id"`
	SHA         string          `json:"sha"`
	Tags        []string        `json:"tags"`
	PipelineTag string          `json:"pipeline_tag"`
	Gated       json.RawMessage `json:"gated"`
	Config      json.RawMessage `json:"config"`
	Safetensors *struct {
		Parameters map[string]int64 `json:"parameters"`
		Total      int64            `json:"total"`
	} `json:"safetensors"`
	GGUF *struct {
		Total         int64  `json:"total"`
		Architecture  string `json:"architecture"`
		ContextLength int64  `json:"context_length"`
	} `json:"gguf"`
	CardData *struct {
		BaseModel json.RawMessage `json:"base_model"` // a repo id, or a list of them
	} `json:"cardData"`
}

// BaseModel is the one repo the card names as its base model ("" when it
// names none, or several, as a merge does).
func (mi *ModelInfo) BaseModel() string {
	if mi == nil || mi.CardData == nil || len(mi.CardData.BaseModel) == 0 {
		return ""
	}
	var one string
	if json.Unmarshal(mi.CardData.BaseModel, &one) == nil {
		return one
	}
	var list []string
	if json.Unmarshal(mi.CardData.BaseModel, &list) == nil && len(list) == 1 {
		return list[0]
	}
	return ""
}

// ModelInfo fetches repo metadata.
func (c *Client) ModelInfo(ctx context.Context, repo, rev string) (*ModelInfo, error) {
	u := c.Endpoint + "/api/models/" + repo
	if rev != "" && rev != "main" {
		u += "/revision/" + url.PathEscape(rev)
	}
	var mi ModelInfo
	if _, err := c.getJSON(ctx, u, &mi); err != nil {
		return nil, err
	}
	return &mi, nil
}

// File is one entry of a repo tree listing.
type File struct {
	Type string `json:"type"` // "file" or "directory"
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		Size int64 `json:"size"`
	} `json:"lfs"`
}

// Bytes returns the real file size (LFS size when present).
func (f File) Bytes() int64 {
	if f.LFS != nil && f.LFS.Size > 0 {
		return f.LFS.Size
	}
	return f.Size
}

var linkNextRe = regexp.MustCompile(`<([^>]+)>;\s*rel="next"`)

// ListFiles lists every file in the repo at rev (recursively, following pagination).
func (c *Client) ListFiles(ctx context.Context, repo, rev string) ([]File, error) {
	if rev == "" {
		rev = "main"
	}
	next := c.Endpoint + "/api/models/" + repo + "/tree/" + url.PathEscape(rev) + "?recursive=true&expand=false"
	var out []File
	for page := 0; next != "" && page < 1000; page++ {
		var files []File
		hdr, err := c.getJSON(ctx, next, &files)
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			if f.Type == "file" {
				out = append(out, f)
			}
		}
		next = ""
		if m := linkNextRe.FindStringSubmatch(hdr.Get("Link")); m != nil {
			next = m[1]
			if strings.HasPrefix(next, "/") {
				next = c.Endpoint + next
			}
			if !strings.HasPrefix(next, c.Endpoint+"/") { // it would be sent the token
				return nil, fmt.Errorf("the file listing continues on another site (%s)", next)
			}
		}
	}
	return out, nil
}

// ResolveURL returns the download URL of a file in the repo.
func (c *Client) ResolveURL(repo, rev, path string) string {
	if rev == "" {
		rev = "main"
	}
	segs := strings.Split(path, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return c.Endpoint + "/" + repo + "/resolve/" + url.PathEscape(rev) + "/" + strings.Join(segs, "/")
}

// GetFile downloads a whole (small) file, capped at maxBytes.
func (c *Client) GetFile(ctx context.Context, repo, rev, path string, maxBytes int64) ([]byte, error) {
	var b []byte
	err := c.get(ctx, c.ResolveURL(repo, rev, path), "", func(resp *http.Response) (err error) {
		b, err = readBody(resp, maxBytes+1)
		return err
	})
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > maxBytes {
		return nil, fmt.Errorf("%s is larger than %d bytes", path, maxBytes)
	}
	return b, nil
}

// fetchRange reads bytes [off, off+n) of a remote file.
func (c *Client) fetchRange(ctx context.Context, rawURL string, off, n int64) ([]byte, error) {
	var b []byte
	err := c.get(ctx, rawURL, fmt.Sprintf("bytes=%d-%d", off, off+n-1), func(resp *http.Response) (err error) {
		switch resp.StatusCode {
		case http.StatusPartialContent:
		case http.StatusOK:
			// Server ignored the range: read only what we need from the start.
			if _, err := io.CopyN(io.Discard, resp.Body, off); err != nil {
				return err
			}
		default:
			return fmt.Errorf("range GET %s: HTTP %d", rawURL, resp.StatusCode)
		}
		b, err = readBody(resp, n)
		return err
	})
	return b, err
}

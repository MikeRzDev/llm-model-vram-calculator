package browse

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// SessionConfig is what a browser session is opened with.
type SessionConfig struct {
	Retailers []Retailer `json:"retailers,omitempty"` // the shops shop_search knows
	Proxy     *Proxy     `json:"proxy,omitempty"`
	Region    string     `json:"region,omitempty"`  // DuckDuckGo region for web searches
	Locale    string     `json:"locale,omitempty"`  // browser locale
	Timeout   int        `json:"timeout,omitempty"` // seconds per page load
}

// Hit is one search result.
type Hit struct {
	Title string `json:"title"`
	URL   string `json:"url"`
}

// Page is what was read from a page a model opened.
type Page struct {
	URL          string `json:"url"`
	Title        string `json:"title"`
	Retailer     string `json:"retailer"`
	Name         string `json:"name"`
	Price        string `json:"price"`
	Currency     string `json:"currency"`
	Availability string `json:"availability"`
	Condition    string `json:"condition"`
	How          string `json:"how"`  // where the price was read: json-ld, meta, microdata, dom
	Text         string `json:"text"` // the start of the visible text
}

// Session is a Camoufox browser kept open so that a model can drive it:
// search a shop, open a page, read what is there. Commands run one at a
// time. It only reads public pages.
type Session struct {
	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	dir  string
	mu   sync.Mutex
	n    int
	tail []string // the helper's last stderr lines
	tmu  sync.Mutex
}

// Open starts a browser session. It takes a few seconds: the browser
// launches before Open returns.
func (b *Browser) Open(ctx context.Context, cfg SessionConfig) (*Session, error) {
	dir, err := os.MkdirTemp("", "vramcalc-browser-")
	if err != nil {
		return nil, err
	}
	script := filepath.Join(dir, "vramcalc_prices.py")
	if err := os.WriteFile(script, helper, 0o600); err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	c := b.cmd(ctx, script, "serve")
	c.Dir = dir
	in, _ := c.StdinPipe()
	out, _ := c.StdoutPipe()
	errPipe, _ := c.StderrPipe()
	if err := c.Start(); err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	s := &Session{cmd: c, in: in, out: bufio.NewReaderSize(out, 1<<20), dir: dir}
	go func() {
		sc := bufio.NewScanner(errPipe)
		for sc.Scan() {
			s.tmu.Lock()
			if s.tail = append(s.tail, sc.Text()); len(s.tail) > 8 {
				s.tail = s.tail[1:]
			}
			s.tmu.Unlock()
		}
	}()
	line, _ := json.Marshal(cfg)
	if _, err := in.Write(append(line, '\n')); err != nil {
		s.Close()
		return nil, s.failed("the browser did not start", err)
	}
	var ready struct{ Ready bool }
	if raw, err := s.out.ReadBytes('\n'); err != nil || json.Unmarshal(raw, &ready) != nil || !ready.Ready {
		s.Close()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, s.failed("the browser did not start", err)
	}
	return s, nil
}

func (s *Session) failed(what string, err error) error {
	s.tmu.Lock()
	defer s.tmu.Unlock()
	if len(s.tail) > 0 {
		return fmt.Errorf("%s: %s", what, strings.Join(s.tail, " | "))
	}
	if err != nil {
		return fmt.Errorf("%s: %w", what, err)
	}
	return errors.New(what)
}

// call sends one command and reads its reply into out.
func (s *Session) call(cmd map[string]any, out any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.n++
	cmd["id"] = s.n
	line, _ := json.Marshal(cmd)
	if _, err := s.in.Write(append(line, '\n')); err != nil {
		return s.failed("the browser is gone", err)
	}
	raw, err := s.out.ReadBytes('\n')
	if err != nil {
		return s.failed("the browser stopped", err)
	}
	var head struct {
		OK    bool   `json:"ok"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return fmt.Errorf("unexpected reply from the browser: %s", strings.TrimSpace(string(raw)))
	}
	if !head.OK {
		return errors.New(head.Error)
	}
	return json.Unmarshal(raw, out)
}

// ShopSearch searches one of the configured shops (by name or domain) on
// its own site and returns its product links.
func (s *Session) ShopSearch(retailer, query string) ([]Hit, error) {
	var r struct{ Results []Hit }
	err := s.call(map[string]any{"op": "shop_search", "retailer": retailer, "query": query}, &r)
	return r.Results, err
}

// WebSearch searches the web (DuckDuckGo, which may refuse automated use).
func (s *Session) WebSearch(query string) ([]Hit, error) {
	var r struct{ Results []Hit }
	err := s.call(map[string]any{"op": "web_search", "query": query}, &r)
	return r.Results, err
}

// Page opens a page and reads its product data and the start of its text.
func (s *Session) Page(url string) (*Page, error) {
	var r struct{ Page Page }
	if err := s.call(map[string]any{"op": "open", "url": url}, &r); err != nil {
		return nil, err
	}
	return &r.Page, nil
}

// Close ends the session and its browser.
func (s *Session) Close() error {
	s.in.Close() // the helper leaves its loop at end of input
	err := s.cmd.Wait()
	os.RemoveAll(s.dir)
	return err
}

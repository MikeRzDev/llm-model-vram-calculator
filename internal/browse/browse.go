// Package browse looks up live product prices on shopping sites with
// Camoufox (a Firefox build for automation), through an embedded Python
// helper run by uv. It only reads public product pages.
package browse

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

//go:embed helper.py
var helper []byte

// Python and Camoufox versions the helper runs with (uv installs them on
// first use; pinned so an upstream release can't change what runs).
const (
	pythonVersion = "3.12"
	// CamoufoxVersion is the pinned Camoufox Python package.
	CamoufoxVersion = "0.5.9"
	camoufoxPkg     = "camoufox==" + CamoufoxVersion
)

// Browser runs Camoufox through uv.
type Browser struct {
	uv string
}

// Find locates uv.
func Find() (*Browser, error) {
	uv, err := exec.LookPath("uv")
	if err != nil {
		return nil, errors.New("live prices need uv to run Camoufox: install it from https://docs.astral.sh/uv/ (e.g. brew install uv)")
	}
	return &Browser{uv: uv}, nil
}

func (b *Browser) cmd(ctx context.Context, args ...string) *exec.Cmd {
	full := append([]string{"run", "--quiet", "--no-project", "--python", pythonVersion, "--with", camoufoxPkg, "python"}, args...)
	return exec.CommandContext(ctx, b.uv, full...)
}

// Install downloads the Camoufox package and browser (a few hundred MB,
// once), streaming its output to out.
func (b *Browser) Install(ctx context.Context, out io.Writer) error {
	c := b.cmd(ctx, "-m", "camoufox", "fetch")
	c.Stdout, c.Stderr = out, out
	if err := c.Run(); err != nil {
		return fmt.Errorf("installing Camoufox: %w", err)
	}
	return nil
}

// Status reports whether the browser is installed, with its version.
func (b *Browser) Status(ctx context.Context) (string, error) {
	c := b.cmd(ctx, "-m", "camoufox", "version")
	c.Env = append(os.Environ(), "COLUMNS=200", "NO_COLOR=1")
	out, err := c.CombinedOutput()
	fields := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		if f := strings.Fields(line); len(f) >= 2 {
			fields[strings.Join(f[:len(f)-1], " ")] = f[len(f)-1]
		}
	}
	if err != nil || fields["Installed"] != "Yes" {
		return "", errors.New("the Camoufox browser is not installed: run vramcalc --browser-setup (downloads ~2.4 GB once)")
	}
	return fmt.Sprintf("Camoufox %s · browser %s", fields["Camoufox"], fields["Current browser"]), nil
}

// Job is one product to look up.
type Job struct {
	ID      string   `json:"id"`
	Query   string   `json:"query"`
	Domains []string `json:"domains,omitempty"` // overrides Request.Domains
}

// Request is a batch of lookups.
type Request struct {
	Region     string     `json:"region,omitempty"`    // DuckDuckGo region, e.g. mx-es, us-en, de-de
	Locale     string     `json:"locale,omitempty"`    // browser locale, e.g. es-MX
	Domains    []string   `json:"domains,omitempty"`   // search-engine fallback filter (no retailers)
	Retailers  []Retailer `json:"retailers,omitempty"` // searched on their own sites
	Proxy      *Proxy     `json:"proxy,omitempty"`
	MaxResults int        `json:"max_results,omitempty"` // product pages per retailer and job
	Concurrent int        `json:"concurrency,omitempty"`
	Delay      float64    `json:"delay,omitempty"` // seconds between page loads per tab
	Jobs       []Job      `json:"jobs"`
	// OnEvent, optional, hears what the browser does as it does it: kind is
	// "search" (a shop's search), "page" (a product page, text is its URL),
	// "price" (a price read from a page) or "note".
	OnEvent func(kind, text string) `json:"-"`
}

// Listing is one product page that showed a price.
type Listing struct {
	Retailer     string `json:"retailer"`
	Condition    string `json:"condition"`
	URL          string `json:"url"`
	Name         string `json:"name"`
	Price        string `json:"price"`
	Currency     string `json:"currency"`
	Availability string `json:"availability"`
	How          string `json:"how"` // json-ld, meta, microdata, dom
}

// Result is the outcome of one job.
type Result struct {
	ID       string    `json:"id"`
	Listings []Listing `json:"listings"`
	Blocked  []string  `json:"blocked"` // retailers that answered with a bot / access challenge
	Error    string    `json:"error"`
}

// Lookup runs the jobs; progress gets (done, total) as jobs finish.
func (b *Browser) Lookup(ctx context.Context, req Request, progress func(done, total int)) ([]Result, error) {
	dir, err := os.MkdirTemp("", "vramcalc-browse-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	script := filepath.Join(dir, "vramcalc_prices.py")
	if err := os.WriteFile(script, helper, 0o600); err != nil {
		return nil, err
	}
	in, _ := json.Marshal(req)
	c := b.cmd(ctx, script)
	c.Dir = dir
	c.Stdin = bytes.NewReader(in)
	stdout, _ := c.StdoutPipe()
	stderr, _ := c.StderrPipe()
	if err := c.Start(); err != nil {
		return nil, err
	}
	var errTail []string
	done := make(chan struct{})
	go func() {
		defer close(done)
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			line := sc.Text()
			if report(line, req, progress) {
				continue
			}
			errTail = append(errTail, line)
			if len(errTail) > 8 {
				errTail = errTail[1:]
			}
		}
	}()
	var results []Result
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		var r Result
		if json.Unmarshal(sc.Bytes(), &r) == nil && r.ID != "" {
			results = append(results, r)
		}
	}
	<-done
	if err := c.Wait(); err != nil {
		if ctx.Err() != nil {
			return results, ctx.Err()
		}
		return results, fmt.Errorf("price lookup failed: %v: %s", err, strings.Join(errTail, " | "))
	}
	return results, nil
}

// report handles one stderr line of the helper when it is progress
// ("progress <done> <total>") or an event ("event {kind, text}"), and says
// whether it was one; anything else is diagnostics.
func report(line string, req Request, progress func(done, total int)) bool {
	if f := strings.Fields(line); len(f) == 3 && f[0] == "progress" {
		d, _ := strconv.Atoi(f[1])
		t, _ := strconv.Atoi(f[2])
		if progress != nil {
			progress(d, t)
		}
		return true
	}
	if ev, ok := strings.CutPrefix(line, "event "); ok {
		var e struct{ Kind, Text string }
		if json.Unmarshal([]byte(ev), &e) == nil && req.OnEvent != nil {
			req.OnEvent(e.Kind, e.Text)
		}
		return true
	}
	return false
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}

// LineWriter calls fn with each line (split on \n or \r, so progress bars
// report as they redraw) written to it.
type LineWriter struct {
	fn  func(string)
	buf []byte
}

// NewLineWriter returns a LineWriter for fn.
func NewLineWriter(fn func(string)) *LineWriter { return &LineWriter{fn: fn} }

func (w *LineWriter) Write(p []byte) (int, error) {
	for _, c := range p {
		if c == '\n' || c == '\r' {
			if s := strings.TrimSpace(string(w.buf)); s != "" {
				w.fn(s)
			}
			w.buf = w.buf[:0]
			continue
		}
		w.buf = append(w.buf, c)
	}
	return len(p), nil
}

// UVInstallHint is how to get uv on this machine, and whether vramcalc can
// run it (Homebrew present).
func UVInstallHint() (cmd string, runnable bool) {
	if _, err := exec.LookPath("brew"); err == nil {
		return "brew install uv", true
	}
	return "curl -LsSf https://astral.sh/uv/install.sh | sh   (see https://docs.astral.sh/uv/)", false
}

// InstallUV runs "brew install uv", streaming its output to out.
func InstallUV(ctx context.Context, out io.Writer) error {
	brew, err := exec.LookPath("brew")
	if err != nil {
		return errors.New("Homebrew not found: install uv from https://docs.astral.sh/uv/")
	}
	c := exec.CommandContext(ctx, brew, "install", "uv")
	c.Stdout, c.Stderr = out, out
	if err := c.Run(); err != nil {
		return fmt.Errorf("brew install uv: %w", err)
	}
	return nil
}

// Ready checks uv and the browser: nil when a live lookup can run.
func Ready(ctx context.Context) (string, error) {
	b, err := Find()
	if err != nil {
		return "", err
	}
	return b.Status(ctx)
}

// IsNoUV reports whether err is the missing-uv error from Find.
func IsNoUV(err error) bool { return err != nil && strings.Contains(err.Error(), "need uv") }

// Package hf talks to the Hugging Face Hub: it parses model URLs, lists repo
// files, fetches model metadata and reads byte ranges of remote files.
package hf

import (
	"fmt"
	"net/url"
	"strings"
)

// Ref identifies a model repo, optionally at a revision and pointing at a file.
type Ref struct {
	Repo     string // "org/name"
	Revision string // branch, tag or commit; "main" when unspecified
	Path     string // optional file or directory inside the repo
}

// ParseURL accepts:
//
//	https://huggingface.co/org/repo
//	https://hf.co/org/repo/tree/<rev>[/dir]
//	https://huggingface.co/org/repo/blob/<rev>/<path>
//	https://huggingface.co/org/repo/resolve/<rev>/<path>
//	org/repo
func ParseURL(s string) (Ref, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return Ref{}, fmt.Errorf("empty model URL")
	}
	raw := s
	if !strings.Contains(s, "://") {
		if strings.HasPrefix(s, "huggingface.co/") || strings.HasPrefix(s, "hf.co/") || strings.HasPrefix(s, "www.huggingface.co/") {
			s = "https://" + s
		} else {
			s = "https://huggingface.co/" + strings.TrimPrefix(s, "/")
		}
	}
	u, err := url.Parse(s)
	if err != nil {
		return Ref{}, fmt.Errorf("invalid URL %q: %w", raw, err)
	}
	host := strings.TrimPrefix(strings.ToLower(u.Host), "www.")
	if host != "huggingface.co" && host != "hf.co" {
		return Ref{}, fmt.Errorf("not a Hugging Face URL: %q", raw)
	}
	parts := strings.Split(strings.Trim(u.Path, "/"), "/")
	if len(parts) > 0 && parts[0] == "models" { // huggingface.co/models/org/repo (legacy)
		parts = parts[1:]
	}
	if len(parts) > 0 && (parts[0] == "datasets" || parts[0] == "spaces") {
		return Ref{}, fmt.Errorf("%q is a %s URL, not a model", raw, parts[0])
	}
	if len(parts) < 2 || parts[0] == "" || parts[1] == "" {
		return Ref{}, fmt.Errorf("URL %q does not name a model repo (expected org/name)", raw)
	}
	ref := Ref{Repo: parts[0] + "/" + parts[1], Revision: "main"}
	if len(parts) >= 4 {
		switch parts[2] {
		case "tree", "blob", "resolve":
			ref.Revision = parts[3]
			if len(parts) > 4 {
				p, _ := url.PathUnescape(strings.Join(parts[4:], "/"))
				ref.Path = p
			}
		}
	}
	return ref, nil
}

// URL returns the canonical web URL of the repo.
func (r Ref) URL() string { return "https://huggingface.co/" + r.Repo }

package hf

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

func TestParseURL(t *testing.T) {
	cases := []struct {
		in   string
		want Ref
		err  bool
	}{
		{"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash", Ref{Repo: "deepseek-ai/DeepSeek-V4.1-Flash", Revision: "main"}, false},
		{"https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/", Ref{Repo: "unsloth/DeepSeek-V4.1-Flash-1017-GGUF", Revision: "main"}, false},
		{"hf.co/Qwen/Qwen3-8B", Ref{Repo: "Qwen/Qwen3-8B", Revision: "main"}, false},
		{"Qwen/Qwen3-8B", Ref{Repo: "Qwen/Qwen3-8B", Revision: "main"}, false},
		{"https://huggingface.co/unsloth/X-GGUF/tree/main/UD-Q4_K_XL", Ref{Repo: "unsloth/X-GGUF", Revision: "main", Path: "UD-Q4_K_XL"}, false},
		{"https://huggingface.co/bartowski/M-GGUF/blob/dev/M-Q4_K_M.gguf", Ref{Repo: "bartowski/M-GGUF", Revision: "dev", Path: "M-Q4_K_M.gguf"}, false},
		{"https://huggingface.co/org/m/resolve/main/a%20b.gguf?download=true", Ref{Repo: "org/m", Revision: "main", Path: "a b.gguf"}, false},
		{"HuggingFace.co/Qwen/Qwen3-8B", Ref{Repo: "Qwen/Qwen3-8B", Revision: "main"}, false},
		{"https://huggingface.co/Qwen/Qwen3-8B/tree/refs%2Fpr%2F1", Ref{Repo: "Qwen/Qwen3-8B", Revision: "refs/pr/1"}, false},
		{"https://huggingface.co/org/m/blob/main/100%25/a.gguf", Ref{Repo: "org/m", Revision: "main", Path: "100%/a.gguf"}, false},
		{"org/m extra", Ref{}, true},
		{"org/..", Ref{}, true},
		{"https://huggingface.co/org/m%3Fx=1", Ref{}, true},
		{"https://github.com/org/repo", Ref{}, true},
		{"https://huggingface.co/datasets/org/ds", Ref{}, true},
		{"https://huggingface.co/justorg", Ref{}, true},
		{"", Ref{}, true},
	}
	for _, c := range cases {
		got, err := ParseURL(c.in)
		if (err != nil) != c.err {
			t.Errorf("ParseURL(%q) err = %v", c.in, err)
			continue
		}
		if !c.err && got != c.want {
			t.Errorf("ParseURL(%q) = %+v, want %+v", c.in, got, c.want)
		}
	}
}

func TestListFilesPagination(t *testing.T) {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, "/api/models/o/m/tree/main") {
			http.NotFound(w, r)
			return
		}
		if r.URL.Query().Get("cursor") == "" {
			w.Header().Set("Link", fmt.Sprintf(`<%s/api/models/o/m/tree/main?recursive=true&cursor=2>; rel="next"`, srv.URL))
			fmt.Fprint(w, `[{"type":"directory","path":"d","size":0},{"type":"file","path":"a.gguf","size":10,"lfs":{"size":1000}}]`)
			return
		}
		fmt.Fprint(w, `[{"type":"file","path":"d/b.gguf","size":20}]`)
	}))
	defer srv.Close()
	c := NewClient("")
	c.Endpoint = srv.URL
	files, err := c.ListFiles(context.Background(), "o/m", "main")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 2 || files[0].Bytes() != 1000 || files[1].Path != "d/b.gguf" {
		t.Fatalf("files = %+v", files)
	}
}

func TestRangeReaderAndAuth(t *testing.T) {
	data := make([]byte, 3<<20+123)
	for i := range data {
		data[i] = byte(i * 7)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.Path, "gated") {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		var from, to int
		if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &from, &to); err != nil {
			t.Errorf("bad range %q", r.Header.Get("Range"))
		}
		if to >= len(data) {
			to = len(data) - 1
		}
		w.Header().Set("Content-Range", "bytes "+strconv.Itoa(from)+"-"+strconv.Itoa(to)+"/"+strconv.Itoa(len(data)))
		w.WriteHeader(http.StatusPartialContent)
		w.Write(data[from : to+1])
	}))
	defer srv.Close()
	c := NewClient("")
	c.Endpoint = srv.URL
	rr := c.NewRangeReader(context.Background(), "o/m", "main", "f.bin", int64(len(data)))
	buf := make([]byte, 2<<20) // spans chunk boundaries
	n, err := rr.ReadAt(buf, 1<<20-5)
	if err != nil || n != len(buf) {
		t.Fatalf("ReadAt n=%d err=%v", n, err)
	}
	for i := range buf {
		if buf[i] != data[1<<20-5+i] {
			t.Fatalf("byte %d mismatch", i)
		}
	}
	// read past EOF
	tail := make([]byte, 500)
	n, err = rr.ReadAt(tail, int64(len(data))-100)
	if n != 100 || err != io.EOF {
		t.Fatalf("tail read n=%d err=%v", n, err)
	}
	g := c.NewRangeReader(context.Background(), "o/gated", "main", "f.bin", 100)
	if _, err := g.ReadAt(make([]byte, 8), 0); err == nil || !strings.Contains(err.Error(), "gated") {
		t.Fatalf("want auth error, got %v", err)
	}
}

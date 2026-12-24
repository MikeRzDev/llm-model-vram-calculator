package hf

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func testClient(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	old := retryDelay
	retryDelay = time.Millisecond
	t.Cleanup(func() { retryDelay = old })
	c := NewClient("secret")
	c.Endpoint = srv.URL
	return c
}

// Reading a model takes up to hundreds of requests: one that fails in
// passing must not lose the rest.
func TestRetriesPassingFailures(t *testing.T) {
	for name, fail := range map[string]http.HandlerFunc{
		"503": func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) },
		"429": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests)
		},
		"connection dropped": func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) },
		"body cut short": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Length", "10")
			w.Write([]byte("abc"))
		},
	} {
		t.Run(name, func(t *testing.T) {
			var n atomic.Int32
			c := testClient(t, func(w http.ResponseWriter, r *http.Request) {
				if n.Add(1) < 3 {
					fail(w, r)
					return
				}
				w.Write([]byte("0123456789"))
			})
			b, err := c.GetFile(context.Background(), "o/m", "main", "f", 100)
			if err != nil || string(b) != "0123456789" {
				t.Errorf("GetFile = %q, %v", b, err)
			}
			n.Store(0)
			if b, err := c.fetchRange(context.Background(), c.Endpoint+"/x", 2, 3); err != nil || string(b) != "234" {
				t.Errorf("fetchRange = %q, %v", b, err)
			}
		})
	}
}

func TestDoesNotRetryAnswers(t *testing.T) {
	for code, want := range map[int]error{http.StatusUnauthorized: ErrAuth, http.StatusNotFound: ErrNotFound, http.StatusBadRequest: nil} {
		var n atomic.Int32
		c := testClient(t, func(w http.ResponseWriter, _ *http.Request) { n.Add(1); w.WriteHeader(code) })
		_, err := c.ModelInfo(context.Background(), "o/m", "main")
		if err == nil || want != nil && !errors.Is(err, want) {
			t.Errorf("HTTP %d: err = %v", code, err)
		}
		if n.Load() != 1 {
			t.Errorf("HTTP %d was asked %d times", code, n.Load())
		}
	}
}

func TestRateLimitedForLong(t *testing.T) {
	var n atomic.Int32
	c := testClient(t, func(w http.ResponseWriter, _ *http.Request) {
		n.Add(1)
		w.Header().Set("Retry-After", "300")
		w.WriteHeader(http.StatusTooManyRequests)
	})
	_, err := c.ModelInfo(context.Background(), "o/m", "main")
	if err == nil || !strings.Contains(err.Error(), "300 seconds") || n.Load() != 1 {
		t.Errorf("after %d requests: %v", n.Load(), err)
	}
}

func TestRetryStopsWhenCancelled(t *testing.T) {
	c := testClient(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusBadGateway) })
	retryDelay = time.Minute
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	if _, err := c.ModelInfo(ctx, "o/m", "main"); err == nil || time.Since(start) > 5*time.Second {
		t.Errorf("err = %v after %v", err, time.Since(start))
	}
}

// The next page of a listing is asked with the token, so only from the hub.
func TestListFilesStaysOnTheHub(t *testing.T) {
	var leaked atomic.Bool
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leaked.Store(r.Header.Get("Authorization") != "")
		w.Write([]byte(`[]`))
	}))
	defer other.Close()
	c := testClient(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Link", "<"+other.URL+`/next>; rel="next"`)
		w.Write([]byte(`[]`))
	})
	if _, err := c.ListFiles(context.Background(), "o/m", "main"); err == nil || leaked.Load() {
		t.Errorf("err = %v, token sent elsewhere: %v", err, leaked.Load())
	}
}

// A chunk that comes back shorter than the file says is an error, not the
// end of the file.
func TestShortChunk(t *testing.T) {
	c := testClient(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusPartialContent)
		w.Write([]byte("abc"))
	})
	if _, err := c.NewRangeReader(context.Background(), "o/m", "main", "f", 100).ReadAt(make([]byte, 50), 0); err == nil || !strings.Contains(err.Error(), "3 of 100 bytes") {
		t.Errorf("err = %v", err)
	}
}

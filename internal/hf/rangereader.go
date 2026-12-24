package hf

import (
	"context"
	"fmt"
	"io"
	"sync"
)

// RangeReader is an io.ReaderAt over a remote file that fetches fixed-size
// chunks on demand and caches them. It is meant for reading file headers.
type RangeReader struct {
	c         *Client
	ctx       context.Context
	url       string
	size      int64 // total file size, used to clamp reads; <=0 means unknown
	chunkSize int64

	mu     sync.Mutex
	chunks map[int64][]byte
	order  []int64
	max    int
	// Fetched counts bytes downloaded, for diagnostics.
	Fetched int64
}

// NewRangeReader creates a reader for repo/path at rev. size is the known file
// size (from the tree listing) or 0 if unknown.
func (c *Client) NewRangeReader(ctx context.Context, repo, rev, path string, size int64) *RangeReader {
	return &RangeReader{
		c:         c,
		ctx:       ctx,
		url:       c.ResolveURL(repo, rev, path),
		size:      size,
		chunkSize: 1 << 20,
		chunks:    map[int64][]byte{},
		max:       64,
	}
}

// Size returns the known file size.
func (r *RangeReader) Size() int64 { return r.size }

func (r *RangeReader) chunk(idx int64) ([]byte, error) {
	r.mu.Lock()
	if b, ok := r.chunks[idx]; ok {
		r.mu.Unlock()
		return b, nil
	}
	r.mu.Unlock()

	off := idx * r.chunkSize
	n := r.chunkSize
	if r.size > 0 && off+n > r.size {
		n = r.size - off
	}
	if n <= 0 {
		return nil, io.EOF
	}
	b, err := r.c.fetchRange(r.ctx, r.url, off, n)
	if err != nil {
		return nil, err
	}
	if r.size > 0 && int64(len(b)) < n {
		return nil, fmt.Errorf("%s: got %d of %d bytes at offset %d", r.url, len(b), n, off)
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	r.Fetched += int64(len(b))
	r.chunks[idx] = b
	r.order = append(r.order, idx)
	if len(r.order) > r.max {
		delete(r.chunks, r.order[0])
		r.order = r.order[1:]
	}
	return b, nil
}

// ReadAt implements io.ReaderAt.
func (r *RangeReader) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 {
		return 0, io.ErrUnexpectedEOF
	}
	total := 0
	for total < len(p) {
		pos := off + int64(total)
		if r.size > 0 && pos >= r.size {
			return total, io.EOF
		}
		idx := pos / r.chunkSize
		b, err := r.chunk(idx)
		if err != nil {
			return total, err
		}
		inner := pos - idx*r.chunkSize
		if inner >= int64(len(b)) {
			return total, io.EOF
		}
		total += copy(p[total:], b[inner:])
	}
	return total, nil
}

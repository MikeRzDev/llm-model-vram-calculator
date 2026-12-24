package gguf

import (
	"bytes"
	"io"
	"math"
	"runtime/debug"
	"strings"
	"testing"
)

// header starts a GGUF v3 header with the given counts.
func header(tensors, kvs uint64) *writer {
	w := &writer{}
	w.WriteString("GGUF")
	w.u32(3)
	w.u64(tensors)
	w.u64(kvs)
	return w
}

func (w *writer) tensor(name string, typ GGMLType, off uint64, dims ...uint64) {
	w.str(name)
	w.u32(uint32(len(dims)))
	for _, d := range dims {
		w.u64(d)
	}
	w.u32(uint32(typ))
	w.u64(off)
}

// zeros is a remote file of any size: b, then zero bytes. It counts what is
// read of it, the way a download would.
type zeros struct {
	b    []byte
	size int64
	read int64
}

func (z *zeros) ReadAt(p []byte, off int64) (int, error) {
	if off >= z.size {
		return 0, io.EOF
	}
	n := int(min(int64(len(p)), z.size-off))
	clear(p[:n])
	if off < int64(len(z.b)) {
		copy(p[:n], z.b[off:])
	}
	z.read += int64(n)
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

// A header that lies about its sizes is refused, without a crash and without
// reading the whole file.
func TestReadHostileHeaders(t *testing.T) {
	defer debug.SetMaxStack(debug.SetMaxStack(8 << 20))
	cases := []struct {
		name string
		w    func() *writer
		want string // in the error
	}{
		{"array length overflows when multiplied by the element size", func() *writer {
			w := header(0, 1)
			w.str("a")
			w.u32(tArray)
			w.u32(tUint64)
			w.u64(1 << 61)
			return w
		}, "array"},
		{"negative string length in a skipped array", func() *writer {
			w := header(0, 1)
			w.str("a")
			w.u32(tArray)
			w.u32(tString)
			w.u64(1000)
			for i := 0; i < 1000; i++ {
				w.u64(1 << 63)
			}
			return w
		}, "string length"},
		{"arrays nested without end", func() *writer {
			w := header(0, 1)
			w.str("a")
			w.u32(tArray)
			for i := 0; i < 200_000; i++ {
				w.u32(tArray)
				w.u64(1)
			}
			return w
		}, "nested"},
		{"an array as long as the weights", func() *writer {
			w := header(0, 1)
			w.str("a")
			w.u32(tArray)
			w.u32(tUint8)
			w.u64(39 << 30)
			return w
		}, "header"},
		{"alignment that overflows the data offset", func() *writer {
			w := header(0, 1)
			w.str("general.alignment")
			w.u32(tUint64)
			w.u64(math.MaxInt64)
			return w
		}, "alignment"},
		{"negative dimension", func() *writer {
			w := header(1, 0)
			w.tensor("t", 0, 0, 1<<63)
			return w
		}, "dimension"},
		{"element count overflows", func() *writer {
			w := header(1, 0)
			w.tensor("t", 0, 0, 1<<40, 1<<40)
			return w
		}, "dimension"},
		{"tensor past the end of the file", func() *writer {
			w := header(2, 0)
			w.tensor("a", 0, 0, 4)
			w.tensor("b", 0, 1<<60, 4)
			return w
		}, "outside the file"},
		{"tensor at a negative offset", func() *writer {
			w := header(1, 0)
			w.tensor("a", 0, 1<<63, 4)
			return w
		}, "outside the file"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			z := &zeros{b: c.w().Bytes(), size: 40 << 30}
			_, err := Read(z, z.size)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("err = %v, want one about %q", err, c.want)
			}
			if z.read > 1<<30 {
				t.Errorf("read %d MiB of the file", z.read>>20)
			}
		})
	}
}

// Counts are claims until the entries are read: a tiny file must not make
// the parser reserve gigabytes.
func TestReadCountsDoNotPreallocate(t *testing.T) {
	data := header(1<<24, 1<<24).Bytes()
	got := testing.Benchmark(func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := Read(bytes.NewReader(data), int64(len(data))); err == nil {
				b.Fatal("truncated header accepted")
			}
		}
	})
	if n := got.AllocedBytesPerOp(); n > 64<<20 {
		t.Errorf("%d MiB allocated for a %d-byte file", n>>20, len(data))
	}
}

// Every way of cutting a valid header short is an error, never a panic or a
// silent partial result.
func TestReadTruncated(t *testing.T) {
	data, start := buildGGUF(t, []tinfo{{"token_embd.weight", []uint64{64, 100}, 1}, {"blk.0.attn_q.weight", []uint64{256, 64}, 12}},
		func(i int) int64 { return []int64{12800, 9216}[i] })
	last := int(start) - 31 // the header may end up to 31 padding bytes earlier
	for n := 0; n < last; n += 1 + n/200 {
		if _, err := Read(bytes.NewReader(data[:n]), int64(n)); err == nil {
			t.Fatalf("header cut at byte %d of %d was accepted", n, start)
		}
	}
}

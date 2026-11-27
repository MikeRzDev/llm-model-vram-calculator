package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

// writer builds a GGUF v3 file in memory.
type writer struct{ bytes.Buffer }

func (w *writer) u32(v uint32) { binary.Write(&w.Buffer, binary.LittleEndian, v) }
func (w *writer) u64(v uint64) { binary.Write(&w.Buffer, binary.LittleEndian, v) }
func (w *writer) str(s string) { w.u64(uint64(len(s))); w.WriteString(s) }
func (w *writer) kvU32(k string, v uint32) {
	w.str(k)
	w.u32(tUint32)
	w.u32(v)
}

type tinfo struct {
	name string
	dims []uint64
	typ  GGMLType
}

func buildGGUF(t *testing.T, tensors []tinfo, dataSize func(i int) int64) ([]byte, int64) {
	t.Helper()
	var w writer
	w.WriteString("GGUF")
	w.u32(3)
	w.u64(uint64(len(tensors)))
	w.u64(7) // kv count

	w.str("general.architecture")
	w.u32(tString)
	w.str("llama")
	w.kvU32("llama.block_count", 2)
	w.kvU32("llama.attention.head_count", 8)
	// per-layer KV heads as an int32 array
	w.str("llama.attention.head_count_kv")
	w.u32(tArray)
	w.u32(tInt32)
	w.u64(2)
	w.u32(2)
	w.u32(0)
	// f32 value
	w.str("llama.rope.freq_base")
	w.u32(tFloat32)
	w.u32(math.Float32bits(10000))
	// a big string array that must be skipped
	w.str("tokenizer.ggml.tokens")
	w.u32(tArray)
	w.u32(tString)
	w.u64(1000)
	for i := 0; i < 1000; i++ {
		w.str("tok")
	}
	// bool
	w.str("general.flag")
	w.u32(tBool)
	w.WriteByte(1)

	var off uint64
	var offsets []uint64
	for i, ti := range tensors {
		w.str(ti.name)
		w.u32(uint32(len(ti.dims)))
		for _, d := range ti.dims {
			w.u64(d)
		}
		w.u32(uint32(ti.typ))
		w.u64(off)
		offsets = append(offsets, off)
		sz := uint64(dataSize(i))
		off += (sz + 31) / 32 * 32
	}
	// pad to alignment then append data
	for w.Len()%32 != 0 {
		w.WriteByte(0)
	}
	dataStart := int64(w.Len())
	w.Write(make([]byte, off))
	return w.Bytes(), dataStart
}

func TestReadSynthetic(t *testing.T) {
	tensors := []tinfo{
		{"token_embd.weight", []uint64{64, 100}, 1},           // F16: 6400 el -> 12800 B
		{"blk.0.attn_q.weight", []uint64{256, 64}, 12},        // Q4_K: 16384 el /256*144 = 9216 B
		{"blk.1.ffn_gate_exps.weight", []uint64{32, 32}, 999}, // unknown type: sized by gap
	}
	sizes := []int64{12800, 9216, 777}
	data, dataStart := buildGGUF(t, tensors, func(i int) int64 { return sizes[i] })
	f, err := Read(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	if f.String("general.architecture") != "llama" {
		t.Fatalf("arch = %q", f.String("general.architecture"))
	}
	if v, _ := f.Int("llama.block_count"); v != 2 {
		t.Fatalf("block_count = %d", v)
	}
	if kv := f.Ints("llama.attention.head_count_kv"); len(kv) != 2 || kv[0] != 2 || kv[1] != 0 {
		t.Fatalf("head_count_kv = %v", kv)
	}
	if ai, ok := f.Metadata["tokenizer.ggml.tokens"].(ArrayInfo); !ok || ai.Len != 1000 {
		t.Fatalf("tokens = %#v", f.Metadata["tokenizer.ggml.tokens"])
	}
	if b, ok := f.Metadata["general.flag"].(bool); !ok || !b {
		t.Fatalf("flag = %#v", f.Metadata["general.flag"])
	}
	if f.DataStart != dataStart {
		t.Fatalf("data start %d, want %d", f.DataStart, dataStart)
	}
	if len(f.Tensors) != 3 {
		t.Fatalf("%d tensors", len(f.Tensors))
	}
	if got := f.Tensors[0].Bytes; got != 12800 {
		t.Errorf("F16 tensor bytes = %d", got)
	}
	if got := f.Tensors[1].Bytes; got != 9216 {
		t.Errorf("Q4_K tensor bytes = %d", got)
	}
	// unknown type: last tensor, gap to EOF = padded size (800)
	if got := f.Tensors[2].Bytes; got != 800 {
		t.Errorf("unknown-type tensor bytes = %d, want 800 (padded gap)", got)
	}
}

func TestTypeSizes(t *testing.T) {
	cases := map[GGMLType]struct {
		n    int64
		want int64
	}{
		0:  {10, 40},   // F32
		8:  {64, 68},   // Q8_0
		14: {256, 210}, // Q6_K
		19: {512, 100}, // IQ1_S
		39: {32, 17},   // MXFP4
		30: {3, 6},     // BF16
	}
	for typ, c := range cases {
		if got := typ.TensorBytes(c.n); got != c.want {
			t.Errorf("%s: %d elems -> %d bytes, want %d", typ, c.n, got, c.want)
		}
	}
	if GGMLType(12345).TensorBytes(10) != -1 {
		t.Error("unknown type should report -1")
	}
}

func TestNotGGUF(t *testing.T) {
	if _, err := Read(bytes.NewReader([]byte("GGML0000")), 8); err == nil {
		t.Fatal("expected error for bad magic")
	}
}

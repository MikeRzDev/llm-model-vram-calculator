package gguf

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sort"
)

// Tensor is one tensor info entry.
type Tensor struct {
	Name   string
	Dims   []int64
	Type   GGMLType
	Offset int64 // relative to the start of the data section
	Bytes  int64
}

// Params returns the number of elements.
func (t Tensor) Params() int64 {
	n := int64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// File is a parsed GGUF header.
type File struct {
	Version   uint32
	Metadata  map[string]any
	Tensors   []Tensor
	DataStart int64 // absolute offset of the tensor data section
}

// Limits on what we keep in memory from metadata arrays.
const (
	maxKeptArray       = 4096 // numeric arrays longer than this are skipped
	maxKeptStringArray = 256  // string arrays longer than this are skipped
)

// Limits on what a header may claim. The files come from anyone's repo, so
// no length in them is trusted before it is checked.
const (
	maxHeader   = 256 << 20 // bytes; real headers, tokenizer included, are some tens of MiB
	maxNesting  = 8         // arrays of arrays
	maxPrealloc = 1 << 16   // entries reserved ahead for a claimed count
	maxElements = 1 << 56   // of one tensor: far above any real one, and its byte size cannot overflow
)

const (
	tUint8 = iota
	tInt8
	tUint16
	tInt16
	tUint32
	tInt32
	tFloat32
	tBool
	tString
	tArray
	tUint64
	tInt64
	tFloat64
)

var scalarSize = map[uint32]int64{
	tUint8: 1, tInt8: 1, tUint16: 2, tInt16: 2, tUint32: 4, tInt32: 4,
	tFloat32: 4, tBool: 1, tUint64: 8, tInt64: 8, tFloat64: 8,
}

type reader struct {
	br    *bufio.Reader
	pos   int64
	limit int64 // where the header has to end: the file size, or maxHeader
	ver   uint32
}

// need checks that n more bytes can be part of the header.
func (r *reader) need(n uint64) error {
	if n <= uint64(r.limit-r.pos) {
		return nil
	}
	if r.limit == maxHeader {
		return fmt.Errorf("the header is longer than %d MiB", maxHeader>>20)
	}
	return fmt.Errorf("the file ends inside its header: %w", io.ErrUnexpectedEOF)
}

func (r *reader) read(n int) ([]byte, error) {
	if err := r.need(uint64(n)); err != nil {
		return nil, err
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r.br, b); err != nil {
		return nil, err
	}
	r.pos += int64(n)
	return b, nil
}

func (r *reader) skip(n uint64) error {
	if err := r.need(n); err != nil {
		return err
	}
	d, err := r.br.Discard(int(n))
	r.pos += int64(d)
	return err
}

func (r *reader) u32() (uint32, error) {
	b, err := r.read(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (r *reader) u64() (uint64, error) {
	b, err := r.read(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

// count reads a length/count field (uint32 in GGUF v1, uint64 later).
func (r *reader) count() (uint64, error) {
	if r.ver == 1 {
		v, err := r.u32()
		return uint64(v), err
	}
	return r.u64()
}

func (r *reader) str() (string, error) {
	n, err := r.count()
	if err != nil {
		return "", err
	}
	if err := r.need(n); err != nil {
		return "", fmt.Errorf("string length %d: %w", n, err)
	}
	b, err := r.read(int(n))
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *reader) skipStr() error {
	n, err := r.count()
	if err != nil {
		return err
	}
	if err := r.skip(n); err != nil {
		return fmt.Errorf("string length %d: %w", n, err)
	}
	return nil
}

func (r *reader) scalar(t uint32) (any, error) {
	sz, ok := scalarSize[t]
	if !ok {
		return nil, fmt.Errorf("unknown metadata value type %d", t)
	}
	b, err := r.read(int(sz))
	if err != nil {
		return nil, err
	}
	switch t {
	case tUint8:
		return int64(b[0]), nil
	case tInt8:
		return int64(int8(b[0])), nil
	case tUint16:
		return int64(binary.LittleEndian.Uint16(b)), nil
	case tInt16:
		return int64(int16(binary.LittleEndian.Uint16(b))), nil
	case tUint32:
		return int64(binary.LittleEndian.Uint32(b)), nil
	case tInt32:
		return int64(int32(binary.LittleEndian.Uint32(b))), nil
	case tFloat32:
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(b))), nil
	case tBool:
		return b[0] != 0, nil
	case tUint64:
		return int64(binary.LittleEndian.Uint64(b)), nil
	case tInt64:
		return int64(binary.LittleEndian.Uint64(b)), nil
	case tFloat64:
		return math.Float64frombits(binary.LittleEndian.Uint64(b)), nil
	}
	return nil, fmt.Errorf("unhandled type %d", t)
}

// value reads a value of type t. Large arrays are skipped and returned as
// ArrayInfo so that callers still know their length. depth counts the arrays
// around the value.
func (r *reader) value(t uint32, depth int) (any, error) {
	switch t {
	case tString:
		return r.str()
	case tArray:
		et, err := r.u32()
		if err != nil {
			return nil, err
		}
		n, err := r.count()
		if err != nil {
			return nil, err
		}
		if err := r.need(n); err != nil { // every element takes a byte or more
			return nil, fmt.Errorf("array of %d elements: %w", n, err)
		}
		if depth++; depth > maxNesting {
			return nil, fmt.Errorf("arrays nested more than %d deep", maxNesting)
		}
		switch {
		case et == tString && n > maxKeptStringArray:
			for i := uint64(0); i < n; i++ {
				if err := r.skipStr(); err != nil {
					return nil, err
				}
			}
			return ArrayInfo{ElemType: et, Len: int64(n)}, nil
		case et == tArray:
			out := make([]any, 0, min(n, maxKeptArray))
			for i := uint64(0); i < n; i++ {
				v, err := r.value(tArray, depth)
				if err != nil {
					return nil, err
				}
				if i < maxKeptArray {
					out = append(out, v)
				}
			}
			return out, nil
		case et != tString && n > maxKeptArray:
			sz, ok := scalarSize[et]
			if !ok {
				return nil, fmt.Errorf("unknown array element type %d", et)
			}
			if err := r.skip(n * uint64(sz)); err != nil {
				return nil, err
			}
			return ArrayInfo{ElemType: et, Len: int64(n)}, nil
		}
		out := make([]any, 0, n)
		for i := uint64(0); i < n; i++ {
			v, err := r.value(et, depth)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	default:
		return r.scalar(t)
	}
}

// ArrayInfo stands in for a metadata array that was too large to keep.
type ArrayInfo struct {
	ElemType uint32
	Len      int64
}

// Read parses a GGUF header from ra. fileSize is the total file size (used to
// size the last tensor); pass 0 if unknown.
func Read(ra io.ReaderAt, fileSize int64) (*File, error) {
	limit := int64(maxHeader)
	if fileSize > 0 {
		limit = min(limit, fileSize)
	}
	r := &reader{br: bufio.NewReaderSize(io.NewSectionReader(ra, 0, limit), 1<<20), limit: limit}
	magic, err := r.read(4)
	if err != nil {
		return nil, fmt.Errorf("read magic: %w", err)
	}
	if string(magic) != "GGUF" {
		return nil, fmt.Errorf("not a GGUF file (magic %q)", magic)
	}
	if r.ver, err = r.u32(); err != nil {
		return nil, err
	}
	if r.ver < 1 || r.ver > 3 {
		return nil, fmt.Errorf("unsupported GGUF version %d", r.ver)
	}
	nTensors, err := r.count()
	if err != nil {
		return nil, err
	}
	nKV, err := r.count()
	if err != nil {
		return nil, err
	}
	if nTensors > 1<<24 || nKV > 1<<24 {
		return nil, fmt.Errorf("implausible GGUF counts (tensors=%d kv=%d)", nTensors, nKV)
	}
	f := &File{Version: r.ver, Metadata: make(map[string]any, min(nKV, maxPrealloc))}
	for i := uint64(0); i < nKV; i++ {
		key, err := r.str()
		if err != nil {
			return nil, fmt.Errorf("kv %d key: %w", i, err)
		}
		t, err := r.u32()
		if err != nil {
			return nil, err
		}
		v, err := r.value(t, 0)
		if err != nil {
			return nil, fmt.Errorf("kv %q: %w", key, err)
		}
		f.Metadata[key] = v
	}
	f.Tensors = make([]Tensor, 0, min(nTensors, maxPrealloc))
	for i := uint64(0); i < nTensors; i++ {
		name, err := r.str()
		if err != nil {
			return nil, fmt.Errorf("tensor %d name: %w", i, err)
		}
		nd, err := r.u32()
		if err != nil {
			return nil, err
		}
		if nd > 8 {
			return nil, fmt.Errorf("tensor %q has %d dims", name, nd)
		}
		dims := make([]int64, nd)
		elems := uint64(1)
		for d := range dims {
			v, err := r.count()
			if err != nil {
				return nil, err
			}
			if v > maxElements || v > 0 && elems > maxElements/v {
				return nil, fmt.Errorf("tensor %q: implausible dimension %d", name, v)
			}
			elems *= v
			dims[d] = int64(v)
		}
		tt, err := r.u32()
		if err != nil {
			return nil, err
		}
		off, err := r.u64()
		if err != nil {
			return nil, err
		}
		f.Tensors = append(f.Tensors, Tensor{Name: name, Dims: dims, Type: GGMLType(tt), Offset: int64(off)})
	}
	align := int64(32)
	if a, ok := f.Metadata["general.alignment"].(int64); ok && a > 0 {
		if a > 1<<30 {
			return nil, fmt.Errorf("implausible alignment %d", a)
		}
		align = a
	}
	f.DataStart = (r.pos + align - 1) / align * align
	for _, t := range f.Tensors {
		if t.Offset < 0 || fileSize > 0 && t.Offset > fileSize-f.DataStart {
			return nil, fmt.Errorf("the data of tensor %q is outside the file: it is corrupted or incomplete", t.Name)
		}
	}
	f.sizeTensors(fileSize)
	return f, nil
}

// sizeTensors computes each tensor's byte size. The gap to the next tensor's
// offset (or the file end) is exact for any type, including ggml types newer
// than our table, so it is preferred; the type table is the fallback when the
// gap cannot be computed (last tensor with unknown file size).
func (f *File) sizeTensors(fileSize int64) {
	idx := make([]int, len(f.Tensors))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return f.Tensors[idx[a]].Offset < f.Tensors[idx[b]].Offset })
	for k, i := range idx {
		t := &f.Tensors[i]
		tableBytes := t.Type.TensorBytes(t.Params())
		end := int64(-1)
		if k+1 < len(idx) {
			end = f.Tensors[idx[k+1]].Offset
		} else if fileSize > 0 {
			end = fileSize - f.DataStart
		}
		gap := end - t.Offset
		switch {
		case end >= 0 && gap > 0:
			// gap includes up to (alignment-1) padding bytes; use the table
			// value when it is known and the difference is only padding.
			if d := gap - tableBytes; tableBytes >= 0 && d >= 0 && d < 256 {
				t.Bytes = tableBytes
			} else {
				t.Bytes = gap
			}
		case tableBytes >= 0:
			t.Bytes = tableBytes
		}
	}
}

// String returns a string metadata value.
func (f *File) String(key string) string {
	s, _ := f.Metadata[key].(string)
	return s
}

// Int returns an integer metadata value (floats are truncated).
func (f *File) Int(key string) (int64, bool) {
	switch v := f.Metadata[key].(type) {
	case int64:
		return v, true
	case float64:
		return int64(v), true
	case bool:
		if v {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

// Ints returns an integer array metadata value. A scalar is returned as a
// single-element slice.
func (f *File) Ints(key string) []int64 {
	switch v := f.Metadata[key].(type) {
	case []any:
		out := make([]int64, 0, len(v))
		for _, e := range v {
			switch x := e.(type) {
			case int64:
				out = append(out, x)
			case float64:
				out = append(out, int64(x))
			case bool:
				if x {
					out = append(out, 1)
				} else {
					out = append(out, 0)
				}
			}
		}
		return out
	case int64:
		return []int64{v}
	}
	return nil
}

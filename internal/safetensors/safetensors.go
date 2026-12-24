// Package safetensors parses safetensors file headers.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
)

// MaxHeader caps the JSON header size we are willing to read.
const MaxHeader = 100 << 20

// Tensor describes one tensor in a safetensors file.
type Tensor struct {
	Name  string
	DType string
	Shape []int64
	Bytes int64
}

// Params returns the number of elements.
func (t Tensor) Params() int64 {
	n := int64(1)
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// maxElements bounds one tensor, far above any real one, so that element
// counts cannot overflow.
const maxElements = 1 << 56

// check refuses a shape or data range that no tensor can have.
func check(shape []int64, offsets [2]int64) error {
	n := int64(1)
	for _, d := range shape {
		if d < 0 || d > maxElements || d > 0 && n > maxElements/d {
			return fmt.Errorf("implausible shape %v", shape)
		}
		n *= d
	}
	if offsets[0] < 0 || offsets[1] < offsets[0] {
		return fmt.Errorf("invalid data_offsets %v", offsets)
	}
	return nil
}

// ReadHeader reads and parses the header of a safetensors file.
func ReadHeader(r io.ReaderAt) ([]Tensor, map[string]string, error) {
	var lenBuf [8]byte
	if _, err := r.ReadAt(lenBuf[:], 0); err != nil {
		return nil, nil, fmt.Errorf("read header length: %w", err)
	}
	n := binary.LittleEndian.Uint64(lenBuf[:])
	if n == 0 || n > MaxHeader {
		return nil, nil, fmt.Errorf("implausible safetensors header length %d", n)
	}
	buf := make([]byte, n)
	if got, err := r.ReadAt(buf, 8); got < len(buf) {
		if err == io.EOF {
			return nil, nil, fmt.Errorf("the file ends inside its header: %w", io.ErrUnexpectedEOF)
		}
		return nil, nil, fmt.Errorf("read header: %w", err)
	}
	return ParseHeader(buf)
}

// ParseHeader parses the JSON header bytes.
func ParseHeader(b []byte) ([]Tensor, map[string]string, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, nil, fmt.Errorf("parse header JSON: %w", err)
	}
	var meta map[string]string
	tensors := make([]Tensor, 0, len(raw))
	for name, v := range raw {
		if name == "__metadata__" {
			_ = json.Unmarshal(v, &meta)
			continue
		}
		var t struct {
			DType   string   `json:"dtype"`
			Shape   []int64  `json:"shape"`
			Offsets [2]int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(v, &t); err != nil {
			return nil, nil, fmt.Errorf("tensor %s: %w", name, err)
		}
		if err := check(t.Shape, t.Offsets); err != nil {
			return nil, nil, fmt.Errorf("tensor %s: %w", name, err)
		}
		tensors = append(tensors, Tensor{
			Name:  name,
			DType: t.DType,
			Shape: t.Shape,
			Bytes: t.Offsets[1] - t.Offsets[0],
		})
	}
	return tensors, meta, nil
}

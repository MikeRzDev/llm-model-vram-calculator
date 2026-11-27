package safetensors

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func TestReadHeader(t *testing.T) {
	hdr := []byte(`{"__metadata__":{"format":"pt"},` +
		`"model.embed_tokens.weight":{"dtype":"BF16","shape":[100,64],"data_offsets":[0,12800]},` +
		`"model.layers.0.mlp.experts.3.down_proj.weight":{"dtype":"I8","shape":[64,32],"data_offsets":[12800,14848]}}`)
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint64(len(hdr)))
	buf.Write(hdr)
	ts, meta, err := ReadHeader(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if meta["format"] != "pt" {
		t.Errorf("meta = %v", meta)
	}
	if len(ts) != 2 {
		t.Fatalf("%d tensors", len(ts))
	}
	got := map[string]Tensor{}
	for _, x := range ts {
		got[x.Name] = x
	}
	e := got["model.embed_tokens.weight"]
	if e.Bytes != 12800 || e.Params() != 6400 || e.DType != "BF16" {
		t.Errorf("embed = %+v", e)
	}
	if x := got["model.layers.0.mlp.experts.3.down_proj.weight"]; x.Bytes != 2048 {
		t.Errorf("expert bytes = %d", x.Bytes)
	}
}

func TestBadLength(t *testing.T) {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint64(1<<40))
	if _, _, err := ReadHeader(bytes.NewReader(buf.Bytes())); err == nil {
		t.Fatal("expected error for huge header")
	}
}

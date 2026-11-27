// Package gguf parses GGUF file headers (metadata and tensor infos).
package gguf

import "fmt"

// GGMLType is a ggml tensor element type.
type GGMLType uint32

type typeInfo struct {
	name      string
	blockSize int64
	typeSize  int64
}

// ggmlTypes mirrors ggml.h / ggml.c type traits.
var ggmlTypes = map[GGMLType]typeInfo{
	0:  {"F32", 1, 4},
	1:  {"F16", 1, 2},
	2:  {"Q4_0", 32, 18},
	3:  {"Q4_1", 32, 20},
	6:  {"Q5_0", 32, 22},
	7:  {"Q5_1", 32, 24},
	8:  {"Q8_0", 32, 34},
	9:  {"Q8_1", 32, 36},
	10: {"Q2_K", 256, 84},
	11: {"Q3_K", 256, 110},
	12: {"Q4_K", 256, 144},
	13: {"Q5_K", 256, 176},
	14: {"Q6_K", 256, 210},
	15: {"Q8_K", 256, 292},
	16: {"IQ2_XXS", 256, 66},
	17: {"IQ2_XS", 256, 74},
	18: {"IQ3_XXS", 256, 98},
	19: {"IQ1_S", 256, 50},
	20: {"IQ4_NL", 32, 18},
	21: {"IQ3_S", 256, 110},
	22: {"IQ2_S", 256, 82},
	23: {"IQ4_XS", 256, 136},
	24: {"I8", 1, 1},
	25: {"I16", 1, 2},
	26: {"I32", 1, 4},
	27: {"I64", 1, 8},
	28: {"F64", 1, 8},
	29: {"IQ1_M", 256, 56},
	30: {"BF16", 1, 2},
	34: {"TQ1_0", 256, 54},
	35: {"TQ2_0", 256, 66},
	39: {"MXFP4", 32, 17},
	40: {"NVFP4", 64, 36},
	41: {"Q1_0", 128, 18},
	42: {"Q2_0", 64, 18},
	// F8_E4M3 is one byte per element in ggml. Files in the wild also store
	// it with a scale per 32 elements; sizeTensors takes the real size from
	// the tensor offsets, so this entry is only the fallback.
	43: {"F8_E4M3", 1, 1},
}

// String returns the ggml type name.
func (t GGMLType) String() string {
	if ti, ok := ggmlTypes[t]; ok {
		return ti.name
	}
	return fmt.Sprintf("type%d", uint32(t))
}

// Known reports whether the size of this type is known.
func (t GGMLType) Known() bool { _, ok := ggmlTypes[t]; return ok }

// TensorBytes returns the byte size of n elements of type t, or -1 if unknown.
func (t GGMLType) TensorBytes(n int64) int64 {
	ti, ok := ggmlTypes[t]
	if !ok {
		return -1
	}
	return (n + ti.blockSize - 1) / ti.blockSize * ti.typeSize
}

// FileTypeName maps general.file_type (llama_ftype) to a label.
func FileTypeName(ft int64) string {
	names := map[int64]string{
		0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
		10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
		16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
		22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
		28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
		37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3",
	}
	if n, ok := names[ft]; ok {
		return n
	}
	return fmt.Sprintf("ftype%d", ft)
}

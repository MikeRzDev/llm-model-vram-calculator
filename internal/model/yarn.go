package model

import (
	"math"
	"regexp"
	"strconv"
)

// YaRN is a context extension the model's own card documents: RoPE scaled
// by Factor over the OrigContext tokens the model was trained with natively.
// Qwen's cards, for one, give it as llama.cpp flags or as the rope_scaling
// block to add to config.json.
type YaRN struct {
	Factor      float64 `json:"factor"`
	OrigContext int     `json:"original_context"`
}

// Context is the longest context the extension reaches.
func (y *YaRN) Context() int {
	if y == nil {
		return 0
	}
	return int(math.Round(y.Factor * float64(y.OrigContext)))
}

var (
	yarnWordRe   = regexp.MustCompile(`(?i)\byarn\b`)
	yarnScaleRe  = regexp.MustCompile(`--rope-scale[= ]+([0-9]+(?:\.[0-9]+)?)`)
	yarnOrigRe   = regexp.MustCompile(`--yarn-orig-ctx[= ]+([0-9]+)`)
	yarnBlockRe  = regexp.MustCompile(`\{[^{}]*\}`)
	yarnTypeRe   = regexp.MustCompile(`"(?:rope_)?type"\s*:\s*"yarn"`)
	yarnFactorRe = regexp.MustCompile(`"factor"\s*:\s*([0-9]+(?:\.[0-9]+)?)`)
	yarnOrigKey  = regexp.MustCompile(`"original_max_position_embeddings"\s*:\s*([0-9]+)`)
)

// YaRNFromCard reads the YaRN recipe a model card (README.md) documents,
// as llama.cpp flags (--rope-scale 4 --yarn-orig-ctx 32768) or as a
// rope_scaling block ({"rope_type": "yarn", "factor": 4.0,
// "original_max_position_embeddings": 32768}). nil when the card gives none.
func YaRNFromCard(card []byte) *YaRN {
	if !yarnWordRe.Match(card) {
		return nil
	}
	ok := func(y YaRN) *YaRN {
		if y.Factor > 1 && y.Factor <= 64 && y.OrigContext >= 1024 {
			return &y
		}
		return nil
	}
	if s, o := yarnScaleRe.FindSubmatch(card), yarnOrigRe.FindSubmatch(card); s != nil && o != nil {
		f, _ := strconv.ParseFloat(string(s[1]), 64)
		n, _ := strconv.Atoi(string(o[1]))
		if y := ok(YaRN{Factor: f, OrigContext: n}); y != nil {
			return y
		}
	}
	for _, blk := range yarnBlockRe.FindAll(card, -1) {
		if !yarnTypeRe.Match(blk) {
			continue
		}
		fm, om := yarnFactorRe.FindSubmatch(blk), yarnOrigKey.FindSubmatch(blk)
		if fm == nil || om == nil {
			continue
		}
		f, _ := strconv.ParseFloat(string(fm[1]), 64)
		n, _ := strconv.Atoi(string(om[1]))
		if y := ok(YaRN{Factor: f, OrigContext: n}); y != nil {
			return y
		}
	}
	return nil
}

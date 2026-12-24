// Package source turns a Hugging Face repo into loadable model variants
// (GGUF quants or a safetensors checkpoint) and reads their headers.
package source

import (
	"context"
	"fmt"
	"path"
	"regexp"
	"sort"
	"strings"
	"sync"
	"unicode"

	"vramcalc/internal/gguf"
	"vramcalc/internal/hf"
	"vramcalc/internal/model"
	"vramcalc/internal/safetensors"
)

// Format of a variant's weight files.
type Format string

const (
	FormatGGUF        Format = "gguf"
	FormatSafetensors Format = "safetensors"
	FormatPyTorch     Format = "pytorch"
)

// ExtraKind classifies optional files.
type ExtraKind string

const (
	ExtraMMProj ExtraKind = "mmproj" // vision/audio projector for GGUF
	ExtraDraft  ExtraKind = "draft"  // draft / MTP / speculative model
	ExtraLookup ExtraKind = "lookup" // alternate engram / PLE table
)

// Extra is an optional add-on file.
type Extra struct {
	Kind  ExtraKind `json:"kind"`
	Name  string    `json:"name"`
	Path  string    `json:"path"`
	Bytes int64     `json:"bytes"`
}

// Variant is one loadable set of weight files.
type Variant struct {
	Name   string    `json:"name"`
	Format Format    `json:"format"`
	Files  []hf.File `json:"-"`
	Bytes  int64     `json:"bytes"` // sum of file sizes

	Weights *model.Weights `json:"-"`
	Arch    *model.Arch    `json:"-"` // GGUF variants carry their own arch
	loaded  bool
	mu      sync.Mutex
}

// FirstPath returns the path of the first (or only) shard.
func (v *Variant) FirstPath() string {
	if len(v.Files) == 0 {
		return ""
	}
	return v.Files[0].Path
}

// Loaded reports whether headers were read.
func (v *Variant) Loaded() bool { v.mu.Lock(); defer v.mu.Unlock(); return v.loaded }

// Repo is an opened model repo.
type Repo struct {
	Ref   hf.Ref
	Info  *hf.ModelInfo
	Files []hf.File
	Arch  *model.Arch // from config.json, when present
	// YaRN is the context extension the model card documents (its own
	// card, else its base model's), nil when neither gives one.
	YaRN     *model.YaRN
	Variants []*Variant
	Extras   []Extra
	client   *hf.Client

	extraMu   sync.Mutex
	extraArch map[string]*model.Arch // by path, filled by LoadExtraArch
}

// Progress reports loading progress.
type Progress func(stage string, done, total int)

func noop(string, int, int) {}

var (
	shardRe  = regexp.MustCompile(`(?i)-(\d{5})-of-(\d{5})\.gguf$`)
	quantRe  = regexp.MustCompile(`(?i)(UD-)?(IQ\d_[A-Z0-9]+|Q\d_K(_[A-Z]+)?|Q\d_\d(_\d_\d)?|TQ\d_\d|MXFP\d(_MOE)?|BF16|F16|F32|FP16|FP8)`)
	stShard  = regexp.MustCompile(`\.safetensors$`)
	binShard = regexp.MustCompile(`(?i)^(pytorch_model|model)[-0-9of]*\.bin$`)
)

// Open lists the repo, reads config.json and groups files into variants.
func Open(ctx context.Context, c *hf.Client, ref hf.Ref, prog Progress) (*Repo, error) {
	if prog == nil {
		prog = noop
	}
	prog("Fetching model info", 0, 3)
	info, err := c.ModelInfo(ctx, ref.Repo, ref.Revision)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", ref.Repo, err)
	}
	prog("Listing files", 1, 3)
	files, err := c.ListFiles(ctx, ref.Repo, ref.Revision)
	if err != nil {
		return nil, fmt.Errorf("list files: %w", err)
	}
	r := &Repo{Ref: ref, Info: info, Files: files, client: c}
	for _, f := range files {
		if f.Path == "config.json" {
			prog("Reading config.json", 2, 3)
			b, err := c.GetFile(ctx, ref.Repo, ref.Revision, f.Path, 8<<20)
			if err != nil {
				return nil, fmt.Errorf("%s: config.json: %w", ref.Repo, err) // without it the KV cache would be left out
			}
			if a, err := model.ArchFromConfig(b); err == nil {
				r.Arch = a
			}
			break
		}
	}
	r.group()
	if len(r.Variants) == 0 {
		return nil, fmt.Errorf("%s has no .gguf, .safetensors or .bin weight files", ref.Repo)
	}
	r.YaRN = readYaRN(ctx, c, ref, info, files)
	if r.Arch != nil {
		r.Arch.YaRN = r.YaRN
	}
	prog("Done", 3, 3)
	return r, nil
}

// cardMax bounds a model card read.
const cardMax = 1 << 20

// readYaRN reads the YaRN recipe from the repo's model card, or, when that
// card gives none, from the card of the one base model it names: quantized
// copies often keep only a short card of their own.
func readYaRN(ctx context.Context, c *hf.Client, ref hf.Ref, info *hf.ModelInfo, files []hf.File) *model.YaRN {
	for _, f := range files {
		if f.Path == "README.md" {
			if b, err := c.GetFile(ctx, ref.Repo, ref.Revision, f.Path, cardMax); err == nil {
				if y := model.YaRNFromCard(b); y != nil {
					return y
				}
			}
			break
		}
	}
	if base := info.BaseModel(); base != "" && base != ref.Repo {
		if b, err := c.GetFile(ctx, base, "main", "README.md", cardMax); err == nil {
			return model.YaRNFromCard(b)
		}
	}
	return nil
}

// draftPrefixRe matches files that are a draft / MTP head by themselves:
// "mtp-<model>.gguf", "dspark-<model>-Q8_0.gguf", "dflash-<model>.gguf", or anything in an MTP/
// dspark/ draft/ directory.
var draftPrefixRe = regexp.MustCompile(`^(mtp|dspark|dflash|draft|eagle)([-_.]|$)`)

// draftSizeRatio: a file only named like a draft ("-mtp", "draft" somewhere
// in the name) is taken as one when a model in the repo is this many times
// larger. Whole models that merely include MTP layers ("M-MTP-Q4_K_M.gguf")
// carry the same marker.
const draftSizeRatio = 4

func (r *Repo) group() {
	ggufGroups := map[string][]hf.File{}
	stGroups := map[string][]hf.File{}
	var bins []hf.File
	var maybeDraft []hf.File
	addGGUF := func(f hf.File) {
		stem := shardRe.ReplaceAllString(path.Base(f.Path), "")
		stem = strings.TrimSuffix(stem, ".gguf")
		key := path.Dir(f.Path) + "/" + stem
		ggufGroups[key] = append(ggufGroups[key], f)
	}
	addDraft := func(f hf.File) {
		r.Extras = append(r.Extras, Extra{Kind: ExtraDraft, Name: strings.TrimSuffix(path.Base(f.Path), ".gguf"), Path: f.Path, Bytes: f.Bytes()})
	}
	for _, f := range r.Files {
		if strings.ContainsFunc(f.Path, unicode.IsControl) {
			continue // no real file: names are printed, and this one could steer the terminal
		}
		base := path.Base(f.Path)
		lower := strings.ToLower(base)
		dir := path.Dir(f.Path)
		switch {
		case strings.HasSuffix(lower, ".gguf") || strings.HasSuffix(lower, ".gguf_file"):
			switch {
			case strings.Contains(lower, "imatrix"):
				continue
			case strings.HasPrefix(lower, "mmproj") || strings.Contains(lower, "-mmproj") || strings.Contains(lower, "mmproj-"):
				r.Extras = append(r.Extras, Extra{Kind: ExtraMMProj, Name: strings.TrimSuffix(base, ".gguf"), Path: f.Path, Bytes: f.Bytes()})
				continue
			case strings.Contains(lower, "engram") || strings.Contains(lower, "-ple-") || strings.HasPrefix(lower, "ple-"):
				if strings.HasSuffix(lower, ".gguf_file") || !shardRe.MatchString(lower) {
					r.Extras = append(r.Extras, Extra{Kind: ExtraLookup, Name: labelFor(base), Path: f.Path, Bytes: f.Bytes()})
					continue
				}
			case draftPrefixRe.MatchString(lower) || draftPrefixRe.MatchString(strings.ToLower(path.Base(dir))):
				addDraft(f)
				continue
			case strings.Contains(lower, "dspark") || strings.Contains(lower, "draft") || strings.Contains(lower, "-mtp") ||
				strings.Contains(lower, "_mtp") || strings.Contains(lower, "eagle"):
				if strings.HasSuffix(lower, ".gguf_file") {
					addDraft(f)
				} else {
					maybeDraft = append(maybeDraft, f) // decided below, by size
				}
				continue
			case strings.HasSuffix(lower, ".gguf_file"):
				continue
			}
			addGGUF(f)
		case stShard.MatchString(lower):
			if strings.Contains(lower, "adapter") {
				continue
			}
			stGroups[dir] = append(stGroups[dir], f)
		case binShard.MatchString(base) && dir == ".":
			bins = append(bins, f)
		}
	}

	// Files only named like a draft: add-ons next to a much larger model,
	// models otherwise.
	var largest int64
	for _, fs := range ggufGroups {
		var b int64
		for _, f := range fs {
			b += f.Bytes()
		}
		largest = max(largest, b)
	}
	for _, f := range maybeDraft {
		if f.Bytes()*draftSizeRatio <= largest {
			addDraft(f)
		} else {
			addGGUF(f)
		}
	}

	// GGUF variants.
	dirCount := map[string]int{}
	for key := range ggufGroups {
		dirCount[path.Dir(key)]++
	}
	for key, fs := range ggufGroups {
		sort.Slice(fs, func(i, j int) bool { return fs[i].Path < fs[j].Path })
		dir, stem := path.Dir(key), path.Base(key)
		name := labelFor(stem)
		if dir != "." && dirCount[dir] == 1 {
			name = path.Base(dir)
		}
		r.Variants = append(r.Variants, newVariant(name, FormatGGUF, fs))
	}
	// Disambiguate duplicate names.
	seen := map[string]int{}
	for _, v := range r.Variants {
		seen[v.Name]++
	}
	for _, v := range r.Variants {
		if seen[v.Name] > 1 {
			v.Name = strings.TrimSuffix(shardRe.ReplaceAllString(path.Base(v.FirstPath()), ""), ".gguf")
		}
	}

	// Safetensors checkpoints: one variant per directory.
	for dir, fs := range stGroups {
		// Mistral repos ship consolidated.safetensors next to model-*.safetensors.
		var hasModel bool
		for _, f := range fs {
			if !strings.HasPrefix(path.Base(f.Path), "consolidated") {
				hasModel = true
			}
		}
		var keep []hf.File
		for _, f := range fs {
			if hasModel && strings.HasPrefix(path.Base(f.Path), "consolidated") {
				continue
			}
			keep = append(keep, f)
		}
		sort.Slice(keep, func(i, j int) bool { return keep[i].Path < keep[j].Path })
		name := "safetensors"
		if dir != "." {
			name = "safetensors (" + dir + ")"
		}
		r.Variants = append(r.Variants, newVariant(name, FormatSafetensors, keep))
	}
	if len(stGroups) == 0 && len(bins) > 0 {
		r.Variants = append(r.Variants, newVariant("pytorch .bin", FormatPyTorch, bins))
	}
	sort.SliceStable(r.Variants, func(i, j int) bool {
		a, b := r.Variants[i], r.Variants[j]
		if a.Format != b.Format {
			return a.Format == FormatSafetensors // checkpoint first, then quants by size
		}
		if a.Format == FormatSafetensors {
			// the root checkpoint before sub-directories like original/
			if ra, rb := a.Name == "safetensors", b.Name == "safetensors"; ra != rb {
				return ra
			}
		}
		return a.Bytes < b.Bytes
	})
	sort.Slice(r.Extras, func(i, j int) bool {
		if r.Extras[i].Kind != r.Extras[j].Kind {
			return r.Extras[i].Kind < r.Extras[j].Kind
		}
		return r.Extras[i].Bytes < r.Extras[j].Bytes
	})
}

func newVariant(name string, f Format, files []hf.File) *Variant {
	v := &Variant{Name: name, Format: f, Files: files}
	for _, fl := range files {
		v.Bytes += fl.Bytes()
	}
	return v
}

// labelFor extracts a quant label like "UD-Q4_K_XL" from a file name.
func labelFor(name string) string {
	ms := quantRe.FindAllString(strings.TrimSuffix(strings.TrimSuffix(name, ".gguf_file"), ".gguf"), -1)
	if len(ms) == 0 {
		return strings.TrimSuffix(name, ".gguf")
	}
	return strings.ToUpper(ms[len(ms)-1])
}

// ExtrasOf returns the extras of a kind.
func (r *Repo) ExtrasOf(k ExtraKind) []Extra {
	var out []Extra
	for _, e := range r.Extras {
		if e.Kind == k {
			out = append(out, e)
		}
	}
	return out
}

// FindVariant matches a user-supplied quant name (case-insensitive,
// substring) against the variants.
func (r *Repo) FindVariant(q string) (*Variant, error) {
	q = strings.ToLower(strings.TrimSpace(q))
	var subs []*Variant
	for _, prefix := range []string{"", "ud-"} { // the exact name first
		for _, v := range r.Variants {
			if strings.ToLower(v.Name) == prefix+q {
				return v, nil
			}
		}
	}
	for _, v := range r.Variants {
		if strings.Contains(strings.ToLower(v.Name), q) {
			subs = append(subs, v)
		}
	}
	if len(subs) == 1 {
		return subs[0], nil
	}
	names := make([]string, len(r.Variants))
	for i, v := range r.Variants {
		names[i] = v.Name
	}
	if len(subs) > 1 {
		return nil, fmt.Errorf("quant %q is ambiguous; choose one of: %s", q, strings.Join(names, ", "))
	}
	return nil, fmt.Errorf("quant %q not found; available: %s", q, strings.Join(names, ", "))
}

// PreferredVariant picks the variant matching ref.Path, if any.
func (r *Repo) PreferredVariant() *Variant {
	if r.Ref.Path == "" {
		return nil
	}
	for _, v := range r.Variants {
		for _, f := range v.Files {
			if f.Path == r.Ref.Path || strings.HasPrefix(f.Path, strings.TrimSuffix(r.Ref.Path, "/")+"/") {
				return v
			}
		}
	}
	return nil
}

// DefaultVariant picks a sensible starting quant: Q4_K_M-like if present,
// else the checkpoint, else the middle one.
func (r *Repo) DefaultVariant() *Variant {
	prefs := []string{"Q4_K_M", "Q4_K_XL", "Q4_K_S", "Q4_0", "IQ4_XS", "MXFP4"}
	for _, p := range prefs {
		for _, v := range r.Variants {
			if strings.EqualFold(strings.TrimPrefix(strings.ToUpper(v.Name), "UD-"), p) {
				return v
			}
		}
	}
	for _, v := range r.Variants {
		if v.Format != FormatGGUF {
			return v
		}
	}
	if len(r.Variants) == 0 {
		return nil
	}
	return r.Variants[len(r.Variants)/2]
}

// Load reads the headers of every file in v (concurrently) and fills
// v.Weights (and v.Arch for GGUF). It is safe to call repeatedly.
func (r *Repo) Load(ctx context.Context, v *Variant, prog Progress) error {
	if prog == nil {
		prog = noop
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.loaded {
		return nil
	}
	switch v.Format {
	case FormatGGUF:
		return r.loadGGUF(ctx, v, prog)
	case FormatSafetensors:
		return r.loadSafetensors(ctx, v, prog)
	default:
		// No readable header: attribute everything to dense weights.
		w := &model.Weights{DTypes: map[string]int64{}, Exact: false}
		w.Groups[model.GroupDense].Bytes = v.Bytes
		v.Weights = w
		v.loaded = true
		return nil
	}
}

// LoadAll loads several variants, a few at a time: a repo can have some
// thirty quants, each with a header of several MiB.
func (r *Repo) LoadAll(ctx context.Context, vs []*Variant, prog Progress) error {
	if prog == nil {
		prog = noop
	}
	ctx, cancel := context.WithCancel(ctx) // the first failure stops the others
	defer cancel()
	_, err := parallel(ctx, len(vs), 4, func(i int) (struct{}, error) {
		return struct{}{}, r.Load(ctx, vs[i], nil)
	}, func(done int) { prog("Reading headers", done, len(vs)) })
	return err
}

type result[T any] struct {
	idx int
	val T
	err error
}

func parallel[T any](ctx context.Context, n, workers int, fn func(i int) (T, error), prog func(done int)) ([]T, error) {
	out := make([]T, n)
	jobs := make(chan int)
	res := make(chan result[T])
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	for w := 0; w < workers; w++ {
		go func() {
			for i := range jobs {
				v, err := fn(i)
				select {
				case res <- result[T]{i, v, err}:
				case <-ctx.Done():
					return
				}
			}
		}()
	}
	go func() {
		defer close(jobs)
		for i := 0; i < n; i++ {
			select {
			case jobs <- i:
			case <-ctx.Done():
				return
			}
		}
	}()
	for done := 0; done < n; done++ {
		select {
		case r := <-res:
			if r.err != nil {
				return nil, r.err
			}
			out[r.idx] = r.val
			prog(done + 1)
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return out, nil
}

func (r *Repo) loadSafetensors(ctx context.Context, v *Variant, prog Progress) error {
	layers := 0
	b := model.NewBuilder(0)
	if r.Arch != nil {
		layers = r.Arch.Layers
		b.PackedFP4 = r.Arch.PackedFP4
		b.PackedBits = r.Arch.PackedBits
	}
	b.BackboneLayer = layers
	n := len(v.Files)
	prog("Reading safetensors headers", 0, n)
	headers, err := parallel(ctx, n, 8, func(i int) ([]safetensors.Tensor, error) {
		f := v.Files[i]
		rr := r.client.NewRangeReader(ctx, r.Ref.Repo, r.Ref.Revision, f.Path, f.Bytes())
		ts, _, err := safetensors.ReadHeader(rr)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f.Path, err)
		}
		return ts, nil
	}, func(done int) { prog("Reading safetensors headers", done, n) })
	if err != nil {
		return err
	}
	for _, ts := range headers {
		for _, t := range ts {
			b.Add(t.Name, t.DType, t.Params(), t.Bytes)
		}
	}
	v.Weights = b.W
	v.loaded = true
	return nil
}

func (r *Repo) loadGGUF(ctx context.Context, v *Variant, prog Progress) error {
	n := len(v.Files)
	prog("Reading GGUF headers", 0, n)
	files, err := parallel(ctx, n, 8, func(i int) (*gguf.File, error) {
		f := v.Files[i]
		rr := r.client.NewRangeReader(ctx, r.Ref.Repo, r.Ref.Revision, f.Path, f.Bytes())
		gf, err := gguf.Read(rr, f.Bytes())
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f.Path, err)
		}
		return gf, nil
	}, func(done int) { prog("Reading GGUF headers", done, n) })
	if err != nil {
		return err
	}
	var arch *model.Arch
	for _, gf := range files {
		if gf.String("general.architecture") != "" {
			arch = model.ArchFromGGUF(gf)
			break
		}
	}
	if arch == nil {
		return fmt.Errorf("no GGUF shard of %s carries general.architecture", v.Name)
	}
	// llama.cpp block_count may include nextn layers; tensors at blk >= Layers are draft.
	b := model.NewBuilder(arch.Layers)
	b.LazyLookup = model.LazyLookupArch(arch.ModelType)
	for _, gf := range files {
		for _, t := range gf.Tensors {
			b.Add(t.Name, t.Type.String(), t.Params(), t.Bytes)
		}
	}
	b.W.Unloaded = b.W.Groups[model.GroupDraft].Bytes // MTP layers: skipped unless load_mtp
	v.Arch = arch
	v.Weights = b.W
	v.loaded = true
	return nil
}

// LoadExtra reads the header of an extra GGUF file (mmproj/draft/lookup) and
// returns its weights. Results are not cached.
func (r *Repo) LoadExtra(ctx context.Context, e Extra) (*model.Weights, *model.Arch, error) {
	rr := r.client.NewRangeReader(ctx, r.Ref.Repo, r.Ref.Revision, e.Path, e.Bytes)
	gf, err := gguf.Read(rr, e.Bytes)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", e.Path, err)
	}
	a := model.ArchFromGGUF(gf)
	b := model.NewBuilder(0)
	for _, t := range gf.Tensors {
		b.Add(t.Name, t.Type.String(), t.Params(), t.Bytes)
	}
	return b.W, a, nil
}

// LoadExtraArch reads the header of an add-on GGUF once and remembers its
// architecture, so that a draft model's own KV cache can be sized.
func (r *Repo) LoadExtraArch(ctx context.Context, e Extra) (*model.Arch, error) {
	if a := r.ExtraArch(e.Path); a != nil {
		return a, nil
	}
	_, a, err := r.LoadExtra(ctx, e)
	if err != nil {
		return nil, err
	}
	r.extraMu.Lock()
	defer r.extraMu.Unlock()
	if r.extraArch == nil {
		r.extraArch = map[string]*model.Arch{}
	}
	r.extraArch[e.Path] = a
	return a, nil
}

// ExtraArch returns the architecture LoadExtraArch read for path, or nil.
func (r *Repo) ExtraArch(path string) *model.Arch {
	if r == nil {
		return nil
	}
	r.extraMu.Lock()
	defer r.extraMu.Unlock()
	return r.extraArch[path]
}

// ArchFor returns the best architecture description for a variant.
func (r *Repo) ArchFor(v *Variant) *model.Arch {
	if v != nil && v.Arch != nil {
		if r.Arch != nil && v.Arch.MaxContext == 0 {
			v.Arch.MaxContext = r.Arch.MaxContext
		}
		if v.Arch.YaRN == nil {
			v.Arch.YaRN = r.YaRN
		}
		return v.Arch
	}
	if r.Arch != nil {
		return r.Arch
	}
	return &model.Arch{}
}

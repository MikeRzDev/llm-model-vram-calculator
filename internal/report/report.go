// Package report renders results as plain text.
package report

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"text/tabwriter"

	"vramcalc/internal/calc"
	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
)

// Bytes formats a byte count in GiB/MiB.
func Bytes(b int64) string {
	switch {
	case b >= hw.GB*100:
		return fmt.Sprintf("%.0f GiB", float64(b)/hw.GB)
	case b >= hw.GB:
		return fmt.Sprintf("%.1f GiB", float64(b)/hw.GB)
	case b >= 1<<20:
		return fmt.Sprintf("%.0f MiB", float64(b)/(1<<20))
	case b > 0:
		return fmt.Sprintf("%.0f KiB", float64(b)/(1<<10))
	}
	return "0"
}

// Params formats a parameter count.
func Params(p int64) string {
	switch {
	case p >= 1e12:
		return fmt.Sprintf("%.2fT", float64(p)/1e12)
	case p >= 1e9:
		return fmt.Sprintf("%.1fB", float64(p)/1e9)
	case p >= 1e6:
		return fmt.Sprintf("%.0fM", float64(p)/1e6)
	case p > 0:
		return strconv.FormatInt(p, 10)
	}
	return "-"
}

// Tokens formats a context length (e.g. 32K, 1M).
func Tokens(n int) string {
	switch {
	case n >= 1<<20 && n%(1<<20) == 0:
		return fmt.Sprintf("%dM", n>>20)
	case n >= 1024 && n%1024 == 0:
		return fmt.Sprintf("%dK", n>>10)
	}
	return strconv.Itoa(n)
}

// VerdictIcon returns an icon for the verdict.
func VerdictIcon(v planner.Verdict) string {
	return [...]string{"✅", "⚠️ ", "🖥 ", "❌"}[v]
}

// ArchLine summarizes the architecture.
func ArchLine(a *model.Arch) string {
	if a == nil || a.Layers == 0 {
		return "architecture unknown"
	}
	parts := []string{a.ModelType, fmt.Sprintf("%d layers", a.Layers)}
	if a.Hidden > 0 {
		parts = append(parts, fmt.Sprintf("hidden %d", a.Hidden))
	}
	if a.Heads > 0 {
		parts = append(parts, fmt.Sprintf("%d heads / %d KV × %d", a.Heads, a.KVHeads, a.HeadDimK))
	}
	if a.Experts > 0 {
		parts = append(parts, fmt.Sprintf("MoE %d experts (%d active)", a.Experts, a.ExpertsUsed))
	}
	if a.DraftLayers > 0 {
		parts = append(parts, fmt.Sprintf("%d MTP layers", a.DraftLayers))
	}
	if a.MaxContext > 0 {
		ctx := "max ctx " + Tokens(a.MaxContext)
		if y := a.YaRN; y != nil && y.Context() > a.MaxContext {
			ctx += fmt.Sprintf(" (%s with YaRN %g×)", Tokens(y.Context()), y.Factor)
		}
		parts = append(parts, ctx)
	}
	return strings.Join(parts, " · ")
}

// HardwareLine describes the hardware.
func HardwareLine(h hw.Hardware) string {
	switch {
	case h.Unified:
		return fmt.Sprintf("%s unified memory (GPU working-set limit %s)%s", Bytes(h.RAM), Bytes(h.VRAM), nameSuffix(h))
	case h.VRAM > 0 && h.GPUs > 1:
		return fmt.Sprintf("%d GPUs × %s VRAM (%s in total), %s RAM%s", h.GPUs, Bytes(h.PerGPU()), Bytes(h.VRAM), Bytes(h.RAM), nameSuffix(h))
	case h.VRAM > 0:
		return fmt.Sprintf("1 GPU with %s VRAM, %s RAM%s", Bytes(h.VRAM), Bytes(h.RAM), nameSuffix(h))
	default:
		return fmt.Sprintf("no GPU, %s RAM", Bytes(h.RAM))
	}
}

func nameSuffix(h hw.Hardware) string {
	if h.GPUName == "" {
		return ""
	}
	return " — " + h.GPUName
}

// Detail writes a full breakdown.
func Detail(w io.Writer, r calc.Result) {
	fmt.Fprintf(w, "Model:    %s  [%s, %s]\n", r.Repo, r.Variant, r.Format)
	if r.Quant != "" {
		fmt.Fprintf(w, "What-if:  re-quantized to %s\n", r.Quant)
	}
	fmt.Fprintf(w, "Arch:     %s\n", ArchLine(r.Arch))
	fmt.Fprintf(w, "Settings: context %s × %d seq, KV cache %s\n", Tokens(r.Settings.Context), r.Settings.Parallel, r.Settings.KVType)
	fmt.Fprintf(w, "Hardware: %s\n\n", HardwareLine(r.Settings.Hardware))

	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "Component\tParams\tSize\t")
	for g := model.Group(0); g < model.NumGroups; g++ {
		st := r.Weights.Groups[g]
		if st.Bytes == 0 {
			continue
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t\n", g, Params(st.Params), Bytes(st.Bytes))
	}
	if r.MMProjBytes > 0 {
		fmt.Fprintf(tw, "Vision projector (mmproj)\t\t%s\t\n", Bytes(r.MMProjBytes))
	}
	if r.DraftBytes > 0 {
		fmt.Fprintf(tw, "Draft model\t\t%s\t\n", Bytes(r.DraftBytes))
	}
	fmt.Fprintf(tw, "= Weights\t%s\t%s\t\n", Params(r.Params), Bytes(r.WeightBytes+r.MMProjBytes+r.DraftBytes))
	fmt.Fprintf(tw, "KV cache (%s/token)\t\t%s\t\n", Bytes(int64(r.KV.BytesPerToken)), Bytes(r.KV.TotalBytes))
	if r.DraftContext > 0 {
		fmt.Fprintf(tw, "Draft model KV + compute\t\t%s\t\n", Bytes(r.DraftContext))
	}
	fmt.Fprintf(tw, "Compute buffer (est.)\t\t%s\t\n", Bytes(r.Compute))
	if r.LazyBytes > 0 {
		fmt.Fprintf(tw, "Lookup tables read from disk on demand\t\t-%s\t\n", Bytes(r.LazyBytes))
	}
	if r.UnloadedBytes > 0 {
		fmt.Fprintf(tw, "MTP layers not loaded by default\t\t-%s\t\n", Bytes(r.UnloadedBytes))
	}
	fmt.Fprintf(tw, "= Total in memory\t\t%s\t\n", Bytes(r.Total))
	tw.Flush()
	fmt.Fprintf(w, "\nKV method: %s", r.KV.Method)
	if r.KV.Approx {
		fmt.Fprint(w, " (approximate)")
	}
	fmt.Fprintln(w)
	for _, n := range r.KV.Notes {
		fmt.Fprintf(w, "  · %s\n", n)
	}

	p := r.Plan
	fmt.Fprintln(w, "\nPlacement:")
	tw = tabwriter.NewWriter(w, 2, 4, 2, ' ', tabwriter.AlignRight)
	gpuLabel := "GPU"
	if p.Unified {
		gpuLabel = "GPU (unified)"
	}
	fmt.Fprintf(tw, "\t%s\tRAM\t\n", gpuLabel)
	for _, it := range p.Items {
		if it.GPU == 0 && it.CPU == 0 {
			continue
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t\n", it.Name, dash(it.GPU), dash(it.CPU))
	}
	fmt.Fprintf(tw, "Used / capacity\t%s / %s\t%s / %s\t\n", Bytes(p.VRAMUsed), Bytes(p.VRAMCap), Bytes(p.RAMUsed), Bytes(p.RAMCap))
	tw.Flush()
	fmt.Fprintf(w, "\n%s %s\n", VerdictIcon(p.Verdict), p.Summary)
	for _, h := range p.Hints {
		fmt.Fprintf(w, "   → %s\n", h)
	}
	if r.Arch != nil && r.Arch.Layers > 0 && (r.MaxCtxGPU > 0 || r.MaxCtxAny > 0) { // no KV cache was counted for an unknown architecture
		fmt.Fprintf(w, "   Max context: %s fully on GPU, %s with offload\n", ctxOrNone(r.MaxCtxGPU), ctxOrNone(r.MaxCtxAny))
	}
	if l := MaxParallelLine(r); l != "" {
		fmt.Fprintf(w, "   Max parallel users: %s\n", l)
	}
	if speed, note, ok := YourSpeed(r); ok {
		fmt.Fprintf(w, "   Expected speed: %s\n                   (%s; --speed compares machines)\n", speed, note)
	}
	fmt.Fprintf(w, "\nSuggested:\n  %s\n", r.Command)
	for _, n := range r.Notes {
		fmt.Fprintf(w, "Note: %s\n", n)
	}
}

func ctxOrNone(n int) string {
	if n == 0 {
		return "none"
	}
	return Tokens(n)
}

func dash(b int64) string {
	if b == 0 {
		return "-"
	}
	return Bytes(b)
}

// Summary writes one row per result (for comparing quants).
func Summary(w io.Writer, rs []calc.Result) {
	if len(rs) == 0 {
		return
	}
	r0 := rs[0]
	fmt.Fprintf(w, "Model:    %s\nArch:     %s\nSettings: context %s × %d seq, KV cache %s\nHardware: %s\n\n",
		r0.Repo, ArchLine(r0.Arch), Tokens(r0.Settings.Context), r0.Settings.Parallel, r0.Settings.KVType, HardwareLine(r0.Settings.Hardware))
	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "Variant\tWeights\tof which RAM-only\tKV\tTotal\tVRAM used\tRAM used\tFit\t")
	for _, r := range rs {
		ramOnly := r.Weights.Groups[model.GroupEmbed].Bytes + r.Weights.Groups[model.GroupLookup].Bytes - r.LazyBytes
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t\n", r.Variant, Bytes(r.WeightBytes), dash(ramOnly), Bytes(r.KV.TotalBytes),
			Bytes(r.Total), Bytes(r.Plan.VRAMUsed), Bytes(r.Plan.RAMUsed), VerdictIcon(r.Plan.Verdict)+" "+r.Plan.VerdictS)
	}
	tw.Flush()
	fmt.Fprintln(w, "\nUse --quant <name> for the full breakdown of one variant.")
}

// ceilGiB formats a requirement rounded up to a whole GiB (or 0.5 GiB below 4).
func ceilGiB(b int64) string {
	if b <= 0 {
		return "0"
	}
	g := float64(b) / hw.GB
	if g < 4 {
		return fmt.Sprintf("%.1f GiB", math.Ceil(g*2)/2)
	}
	return fmt.Sprintf("%.0f GiB", math.Ceil(g))
}

// GPUOptionLine lists example GPU setups that run fully on GPU.
func GPUOptionLine(ms calc.MinSpec) string {
	var parts []string
	for _, o := range ms.DisplayOptions() {
		parts = append(parts, fmt.Sprintf("%d× %s", o.Count, o.Card))
	}
	if len(parts) == 0 {
		return fmt.Sprintf("no single node of up to %d common GPUs", calc.MaxGPUs)
	}
	return strings.Join(parts, " · ")
}

// MinSpecLines describes the minimum hardware, one tier per line.
func MinSpecLines(ms calc.MinSpec) [][2]string {
	var out [][2]string
	if ms.FullGPU.VRAM > 0 {
		out = append(out, [2]string{"Full GPU", fmt.Sprintf("≥ %s VRAM + %s RAM", ceilGiB(ms.FullGPU.VRAM), ceilGiB(ms.FullGPU.RAM))})
		out = append(out, [2]string{"", "e.g. " + GPUOptionLine(ms)})
	}
	if t := ms.ExpertOffload; t != nil {
		out = append(out, [2]string{"GPU + RAM (MoE)", fmt.Sprintf("≥ %s VRAM + %s RAM  (experts in RAM, --n-cpu-moe)", ceilGiB(t.VRAM), ceilGiB(t.RAM))})
	}
	if u := ms.Unified; u.RAM > 0 {
		line := fmt.Sprintf("≥ %s unified memory", ceilGiB(u.RAM))
		if u.Mac > 0 {
			line += fmt.Sprintf(" (a %d GB Mac)", u.Mac)
		} else {
			line += " (larger than any Mac)"
		}
		if u.RAMRaisedLimit > 0 && ceilGiB(u.RAMRaisedLimit) != ceilGiB(u.RAM) {
			line += fmt.Sprintf("; %s if you raise iogpu.wired_limit_mb", ceilGiB(u.RAMRaisedLimit))
		}
		out = append(out, [2]string{"Apple Silicon", line})
	}
	out = append(out, [2]string{"CPU only", fmt.Sprintf("≥ %s RAM (slow)", ceilGiB(ms.CPURAM))})
	return out
}

// MinSpecs writes the minimum hardware for one result.
func MinSpecs(w io.Writer, r calc.Result) {
	fmt.Fprintf(w, "Model:    %s  [%s, %s]\n", r.Repo, r.Variant, r.Format)
	if r.Quant != "" {
		fmt.Fprintf(w, "What-if:  re-quantized to %s\n", r.Quant)
	}
	fmt.Fprintf(w, "Arch:     %s\n", ArchLine(r.Arch))
	fmt.Fprintf(w, "Settings: context %s × %d seq, KV cache %s\n", Tokens(r.Settings.Context), r.Settings.Parallel, r.Settings.KVType)
	fmt.Fprintf(w, "Needs:    %s weights + %s KV cache + %s compute = %s\n\n",
		Bytes(r.WeightBytes-r.LazyBytes-r.UnloadedBytes+r.MMProjBytes+r.DraftBytes), Bytes(r.KV.TotalBytes+r.DraftContext), Bytes(r.Compute), Bytes(r.Total))
	fmt.Fprintln(w, "Minimum hardware:")
	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', 0)
	for _, l := range MinSpecLines(r.MinSpec) {
		fmt.Fprintf(tw, "  %s\t%s\n", l[0], l[1])
	}
	tw.Flush()
	fmt.Fprintf(w, "\nRAM figures leave %.0f%% (at least 1 GiB) for the OS. Multi-GPU setups count a compute buffer per card and llama.cpp's allowance for whole layers not filling each card.\n", planner.OSReserve*100)
	for _, n := range r.Notes {
		fmt.Fprintf(w, "Note: %s\n", n)
	}
}

// MinSummary writes one row of minimum hardware per result.
func MinSummary(w io.Writer, rs []calc.Result) {
	if len(rs) == 0 {
		return
	}
	r0 := rs[0]
	fmt.Fprintf(w, "Model:    %s\nArch:     %s\nSettings: context %s × %d seq, KV cache %s\n\n",
		r0.Repo, ArchLine(r0.Arch), Tokens(r0.Settings.Context), r0.Settings.Parallel, r0.Settings.KVType)
	moe := false
	for _, r := range rs {
		moe = moe || r.MinSpec.ExpertOffload != nil
	}
	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', tabwriter.AlignRight)
	head := "Variant\tTotal\tFull GPU: VRAM\t+ RAM\tSmallest GPU setup\t"
	if moe {
		head += "MoE offload: VRAM\t+ RAM\t"
	}
	head += "Mac\tCPU-only RAM\t"
	fmt.Fprintln(tw, head)
	for _, r := range rs {
		ms := r.MinSpec
		setup := "-"
		if opts := ms.DisplayOptions(); len(opts) > 0 {
			setup = fmt.Sprintf("%d× %d GB", opts[0].Count, opts[0].GB)
		}
		row := fmt.Sprintf("%s\t%s\t%s\t%s\t%s\t", r.Variant, Bytes(r.Total), ceilGiB(ms.FullGPU.VRAM), ceilGiB(ms.FullGPU.RAM), setup)
		if moe {
			if t := ms.ExpertOffload; t != nil {
				row += fmt.Sprintf("%s\t%s\t", ceilGiB(t.VRAM), ceilGiB(t.RAM))
			} else {
				row += "-\t-\t"
			}
		}
		mac := "-"
		if ms.Unified.Mac > 0 {
			mac = fmt.Sprintf("%d GB", ms.Unified.Mac)
		}
		row += fmt.Sprintf("%s\t%s\t", mac, ceilGiB(ms.CPURAM))
		fmt.Fprintln(tw, row)
	}
	tw.Flush()
	fmt.Fprintln(w, "\nUse --quant <name> --min-specs for the GPU options of one variant.")
}

// TPS formats a tokens/s figure.
func TPS(v float64) string {
	switch {
	case v <= 0:
		return "-"
	case v < 10:
		return fmt.Sprintf("%.1f", v)
	}
	return fmt.Sprintf("%.0f", v)
}

// SpeedLines are the rows of the speed table: tier, machine, placement,
// generation (empty → full context), prompt.
func SpeedLines(r calc.Result) [][5]string {
	var out [][5]string
	for _, s := range r.Speed {
		gen, pp := "-", "-"
		if s.Fits {
			gen = TPS(s.GenEmpty) + " → " + TPS(s.GenFull)
			pp = TPS(s.Prompt)
		}
		out = append(out, [5]string{s.Tier, s.Machine, s.Placement, gen, pp})
	}
	return out
}

// MaxParallelLine says how many parallel users (sequences) of the current
// context length the hardware holds; "" when that is not known.
func MaxParallelLine(r calc.Result) string {
	if r.MaxParGPU == 0 && r.MaxParAny == 0 {
		if r.Arch == nil || r.Arch.Layers == 0 {
			return ""
		}
		return "none at " + Tokens(r.Settings.Context) + " context each"
	}
	n := func(v int, tps float64) string {
		s := strconv.Itoa(v)
		switch {
		case v == 0:
			return "none"
		case v >= calc.MaxParallel:
			s += "+"
		}
		if tps > 0 {
			s += " (" + TPS(tps) + " tok/s each)"
		}
		return s
	}
	return fmt.Sprintf("%s fully on GPU · %s with offload, each with a full %s context and all generating at once",
		n(r.MaxParGPU, r.MaxParGPUTPS), n(r.MaxParAny, r.MaxParAnyTPS), Tokens(r.Settings.Context))
}

// YourSpeed is the expected speed on the configured hardware, and a note
// on what the figure assumes. ok is false when the config does not fit.
func YourSpeed(r calc.Result) (speed, note string, ok bool) {
	for _, s := range r.Speed {
		if s.Tier != "yours" || !s.Fits {
			continue
		}
		gen := TPS(s.GenEmpty)
		if full := TPS(s.GenFull); full != gen {
			gen += " → " + full + " tok/s generating (empty → full context)"
		} else {
			gen += " tok/s generating"
		}
		speed = gen + " · " + TPS(s.Prompt) + " tok/s prompt"
		note = "estimate, about ±30%"
		if n := r.Settings.Parallel; n > 1 {
			speed += " · per user"
			note = fmt.Sprintf("with all %d users active at once, each on its own %s context (%s → %s tok/s in total) · modelled, not measured",
				n, Tokens(r.Settings.Context), TPS(s.GenEmpty*float64(n)), TPS(s.GenFull*float64(n)))
		}
		if s.Assumed != "" {
			note += " · assumes " + s.Assumed
		}
		return speed, note, true
	}
	return "", "", false
}

// SpeedNote explains the estimate and any assumptions about this machine.
func SpeedNote(r calc.Result) []string {
	ub := strconv.Itoa(max(r.Settings.UBatch, 1))
	n := []string{
		"tokens/s for one sequence: generation at an empty → full context, prompt processing at -ub " + ub + ".",
		"Estimate from memory bandwidth (generation) and compute + PCIe (prompts), about ±30%; reference machines assume enough RAM.",
	}
	if p := r.Settings.Parallel; p > 1 {
		n[0] = fmt.Sprintf("tokens/s PER USER with all %d users active at once, each on its own %s context: generation with the contexts empty → full, prompt processing at -ub %s shared between them.",
			p, Tokens(r.Settings.Context), ub)
		n = append(n, fmt.Sprintf("The machine's total is %d times the figure. Each decoding step reads the shared weights once, plus the experts and the cache of every user, so a user gets less than when alone. The multi-user figures are modelled from that, not measured.", p))
	}
	for _, s := range r.Speed {
		if s.Tier == "yours" && s.Assumed != "" {
			n = append(n, "Your machine assumes "+s.Assumed+"; set your real bandwidth (--gpu-bw / --ram-bw in GB/s, or the bandwidth rows in the TUI).")
		}
	}
	return n
}

// SpeedTable writes the speed estimate for one result.
func SpeedTable(w io.Writer, r calc.Result) {
	fmt.Fprintf(w, "Model:    %s  [%s, %s]\n", r.Repo, r.Variant, r.Format)
	fmt.Fprintf(w, "Settings: context %s × %d seq, KV cache %s\n\n", Tokens(r.Settings.Context), r.Settings.Parallel, r.Settings.KVType)
	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "  Tier\tMachine\tPlacement\tGenerate tok/s\tPrompt tok/s")
	for _, l := range SpeedLines(r) {
		fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\t%s\n", l[0], l[1], l[2], l[3], l[4])
	}
	tw.Flush()
	fmt.Fprintln(w)
	for _, n := range SpeedNote(r) {
		fmt.Fprintln(w, n)
	}
}

// SpeedSummary writes generation speed per variant and tier.
func SpeedSummary(w io.Writer, rs []calc.Result) {
	if len(rs) == 0 {
		return
	}
	r0 := rs[0]
	fmt.Fprintf(w, "Model:    %s\nSettings: context %s × %d seq, KV cache %s\n\nGeneration tok/s at an empty context (per user, with every parallel user active):\n\n",
		r0.Repo, Tokens(r0.Settings.Context), r0.Settings.Parallel, r0.Settings.KVType)
	tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', tabwriter.AlignRight)
	head := "Variant\tTotal\t"
	for _, s := range r0.Speed {
		head += s.Tier + "\t"
	}
	fmt.Fprintln(tw, head)
	for _, r := range rs {
		row := r.Variant + "\t" + Bytes(r.Total) + "\t"
		for _, s := range r.Speed {
			v := "-"
			if s.Fits {
				v = TPS(s.GenEmpty)
			}
			row += v + "\t"
		}
		fmt.Fprintln(tw, row)
	}
	tw.Flush()
	fmt.Fprintln(w, "\nUse --quant <name> --speed for placements, full-context and prompt speeds.")
}

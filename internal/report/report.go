// Package report renders results as plain text.
package report

import (
	"fmt"
	"io"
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
		parts = append(parts, "max ctx "+Tokens(a.MaxContext))
	}
	return strings.Join(parts, " · ")
}

// HardwareLine describes the hardware.
func HardwareLine(h hw.Hardware) string {
	switch {
	case h.Unified:
		return fmt.Sprintf("%s unified memory (GPU working-set limit %s)%s", Bytes(h.RAM), Bytes(h.VRAM), nameSuffix(h))
	case h.VRAM > 0:
		return fmt.Sprintf("%s VRAM on %d GPU(s), %s RAM%s", Bytes(h.VRAM), max(h.GPUs, 1), Bytes(h.RAM), nameSuffix(h))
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
	fmt.Fprintf(tw, "Compute buffer (est.)\t\t%s\t\n", Bytes(r.Compute))
	fmt.Fprintf(tw, "= Total\t\t%s\t\n", Bytes(r.Total))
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
	if r.MaxCtxGPU > 0 || r.MaxCtxAny > 0 {
		fmt.Fprintf(w, "   Max context: %s fully on GPU, %s with offload\n", ctxOrNone(r.MaxCtxGPU), ctxOrNone(r.MaxCtxAny))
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
		ramOnly := r.Weights.Groups[model.GroupEmbed].Bytes + r.Weights.Groups[model.GroupLookup].Bytes
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t\n", r.Variant, Bytes(r.WeightBytes), dash(ramOnly), Bytes(r.KV.TotalBytes),
			Bytes(r.Total), Bytes(r.Plan.VRAMUsed), Bytes(r.Plan.RAMUsed), VerdictIcon(r.Plan.Verdict)+" "+r.Plan.VerdictS)
	}
	tw.Flush()
	fmt.Fprintln(w, "\nUse --quant <name> for the full breakdown of one variant.")
}

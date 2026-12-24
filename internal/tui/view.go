package tui

import (
	"fmt"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"

	"vramcalc/internal/hw"
	"vramcalc/internal/model"
	"vramcalc/internal/planner"
	"vramcalc/internal/report"
)

var (
	colAccent = lipgloss.AdaptiveColor{Light: "#5A4FCF", Dark: "#A49BFF"}
	colDim    = lipgloss.AdaptiveColor{Light: "#8A8A8A", Dark: "#6C6C6C"}
	colGood   = lipgloss.AdaptiveColor{Light: "#1A7F37", Dark: "#3FB950"}
	colWarn   = lipgloss.AdaptiveColor{Light: "#9A6700", Dark: "#D29922"}
	colBad    = lipgloss.AdaptiveColor{Light: "#CF222E", Dark: "#F85149"}

	segDense   = lipgloss.AdaptiveColor{Light: "#0969DA", Dark: "#58A6FF"}
	segExperts = lipgloss.AdaptiveColor{Light: "#1B7C83", Dark: "#39C5CF"}
	segLookup  = lipgloss.AdaptiveColor{Light: "#8250DF", Dark: "#BC8CFF"}
	segKV      = lipgloss.AdaptiveColor{Light: "#BF8700", Dark: "#E3B341"}
	segOther   = lipgloss.AdaptiveColor{Light: "#6E7781", Dark: "#8B949E"}
	segExtra   = lipgloss.AdaptiveColor{Light: "#1A7F37", Dark: "#56D364"}

	styleAccent = lipgloss.NewStyle().Foreground(colAccent)
	styleTitle  = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#FFFFFF")).Background(colAccent).Padding(0, 1)
	styleDim    = lipgloss.NewStyle().Foreground(colDim)
	styleBold   = lipgloss.NewStyle().Bold(true)
	styleErr    = lipgloss.NewStyle().Foreground(colBad)
	styleBox    = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(colDim).Padding(0, 1)
	styleSel    = lipgloss.NewStyle().Foreground(colAccent).Bold(true)
	styleCmd    = lipgloss.NewStyle().Foreground(colGood)
	styleWarn   = lipgloss.NewStyle().Foreground(colWarn)
)

func (m appModel) View() string {
	if m.picking {
		return m.viewCountryPicker()
	}
	switch m.screen {
	case screenSetup:
		return m.viewSetup()
	case screenInput:
		return m.viewInput()
	case screenLoading:
		return m.viewLoading()
	}
	return m.viewResults()
}

func (m appModel) header() string {
	t := styleTitle.Render("vramcalc")
	sub := styleDim.Render("  LLM RAM / VRAM estimator for Hugging Face models")
	return t + sub
}

func (m appModel) viewInput() string {
	var b strings.Builder
	b.WriteString("\n" + m.header() + "\n\n")
	b.WriteString("  Paste a Hugging Face model URL (safetensors checkpoint or GGUF repo):\n\n")
	b.WriteString(m.input.View() + "\n\n")
	if m.err != "" {
		b.WriteString("  " + styleErr.Render("✗ "+m.err) + "\n\n")
	}
	for _, l := range []string{
		"  Examples:",
		"    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
		"    https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
		"    Qwen/Qwen3-8B",
	} {
		b.WriteString(styleDim.Render(l) + "\n")
	}
	b.WriteString("\n")
	esc := "quit"
	if m.result != nil {
		esc = "back to results"
	}
	b.WriteString(styleDim.Render("  enter load · ctrl+s model setup (quotes) · esc " + esc + " · ctrl+c quit"))
	return b.String()
}

func (m appModel) viewLoading() string {
	var b strings.Builder
	b.WriteString("\n" + m.header() + "\n\n")
	b.WriteString(fmt.Sprintf("  %s %s", m.spin.View(), m.progress.stage))
	if m.progress.total > 0 {
		w := 30
		filled := w * m.progress.done / m.progress.total
		b.WriteString(fmt.Sprintf("\n\n    %s%s %d/%d",
			styleAccent.Render(strings.Repeat("█", filled)),
			styleDim.Render(strings.Repeat("░", w-filled)),
			m.progress.done, m.progress.total))
	}
	b.WriteString("\n\n" + styleDim.Render("  Only file headers are fetched (HTTP range requests) — no weights are downloaded.") +
		"\n" + styleDim.Render("  esc cancel"))
	return b.String()
}

func (m appModel) viewResults() string {
	if m.result == nil || m.repo == nil {
		return m.viewLoading()
	}
	if m.showQuote {
		return m.viewQuote()
	}
	r := m.result
	w := max(m.width, 60)

	head := m.header() + "  " + styleBold.Render(r.Repo) + "\n" + styleDim.Render(report.ArchLine(r.Arch))

	mm := m
	ctls := mm.controls()
	leftW := 50
	twoCol := w >= 104
	if !twoCol {
		leftW = w - 2
	}
	settings := styleBox.Width(leftW - 2).Render(m.viewControls(ctls, leftW-6))
	rightW := w - leftW - 1
	if !twoCol {
		rightW = w - 2
	}
	breakdown := styleBox.Width(rightW - 2).Render(m.viewBreakdown(rightW - 6))

	var top string
	if twoCol {
		top = lipgloss.JoinHorizontal(lipgloss.Top, settings, " ", breakdown)
	} else {
		top = lipgloss.JoinVertical(lipgloss.Left, settings, breakdown)
	}
	bottom := m.viewFit(w - 8)
	switch {
	case m.showMin:
		bottom = m.viewMinSpecs(w - 8)
	case m.showSpeed:
		bottom = m.viewSpeed(w - 8)
	}
	fit := styleBox.Width(w - 4).Render(bottom)

	mKey := "m min specs · t tok/s"
	switch {
	case m.showMin:
		mKey = "m fit · t tok/s"
	case m.showSpeed:
		mKey = "m min specs · t fit"
	}
	back := ""
	if m.showHelp || m.showMin || m.showSpeed {
		back = "esc back · "
	}
	help := styleDim.Render(" " + back + "↑↓ select · ←→ change, hold to go faster · enter type a value · " + mKey + " · p quote · s model setup · b another model · ? help · q quit")
	if m.editing {
		help = styleDim.Render(" enter apply · esc cancel")
	}
	parts := []string{head, top, fit}
	if m.status != "" {
		parts = append(parts, styleErr.Render(" "+m.status))
	}
	if m.showHelp {
		parts = append(parts, m.viewHelp())
	}
	parts = append(parts, help)
	return lipgloss.JoinVertical(lipgloss.Left, parts...)
}

func (m appModel) viewControls(ctls []control, width int) string {
	var b strings.Builder
	b.WriteString(styleBold.Render("Settings") + "\n")
	b.WriteString(m.viewControlList(ctls, width, 18) + "\n")
	hwSrc := m.settings.HW.Source
	if m.settings.HW.GPUName != "" {
		hwSrc += " · " + m.settings.HW.GPUName
	}
	b.WriteString(styleDim.Render(shorten("hardware: "+hwSrc, width)))
	return b.String()
}

// viewControlList renders selectable rows; m.focus is the selected one.
func (m appModel) viewControlList(ctls []control, width, labelW int) string {
	var b strings.Builder
	for i, c := range ctls {
		sel := i == m.focus
		cursor := "  "
		label := fmt.Sprintf("%-*s", labelW, c.label)
		val := c.value
		if c.step != nil {
			val = "‹ " + val + " ›"
		}
		if sel {
			cursor = styleSel.Render("› ")
			label = styleSel.Render(label)
			if m.editing && c.set != nil {
				val = m.edit.View()
			} else {
				val = styleSel.Render(val)
			}
		}
		line := cursor + label + val
		if c.hint != "" && lipgloss.Width(line)+lipgloss.Width(c.hint)+2 <= width {
			line += "  " + styleDim.Render(c.hint)
		}
		b.WriteString(line + "\n")
	}
	return strings.TrimSuffix(b.String(), "\n")
}

func (m appModel) viewBreakdown(width int) string {
	r := m.result
	var b strings.Builder
	title := "Memory needed"
	if r.Quant != "" {
		title += styleDim.Render("  (what-if " + r.Quant + ")")
	}
	b.WriteString(styleBold.Render(title) + "\n")
	row := func(name, params, size string, st lipgloss.Style) {
		nameW := max(10, width-20)
		b.WriteString(st.Render(fmt.Sprintf("%-*s%8s%12s", nameW, shorten(name, nameW), params, size)) + "\n")
	}
	plain := lipgloss.NewStyle()
	for g := model.Group(0); g < model.NumGroups; g++ {
		st := r.Weights.Groups[g]
		if st.Bytes == 0 {
			continue
		}
		row(g.String(), report.Params(st.Params), report.Bytes(st.Bytes), plain)
	}
	if r.MMProjBytes > 0 {
		row("Vision projector (mmproj)", "", report.Bytes(r.MMProjBytes), plain)
	}
	if r.DraftBytes > 0 {
		row("Draft model", "", report.Bytes(r.DraftBytes), plain)
	}
	row("Weights", report.Params(r.Params), report.Bytes(r.WeightBytes+r.MMProjBytes+r.DraftBytes), styleBold)
	kvName := fmt.Sprintf("KV cache · %s/token", report.Bytes(int64(r.KV.BytesPerToken)))
	if r.KV.Approx {
		kvName += " ≈"
	}
	row(kvName, "", report.Bytes(r.KV.TotalBytes), plain)
	if r.DraftContext > 0 {
		row("Draft model KV + compute", "", report.Bytes(r.DraftContext), plain)
	}
	row("Compute buffer (est.)", "", report.Bytes(r.Compute), plain)
	if r.LazyBytes > 0 {
		row("Lookup tables read from disk on demand", "", "-"+report.Bytes(r.LazyBytes), plain)
	}
	if r.UnloadedBytes > 0 {
		row("MTP layers not loaded by default", "", "-"+report.Bytes(r.UnloadedBytes), plain)
	}
	row("Total in memory", "", report.Bytes(r.Total), styleBold.Foreground(colAccent))
	b.WriteString(styleDim.Render(shorten("KV: "+r.KV.Method, width)))
	for _, n := range r.KV.Notes {
		b.WriteString("\n" + styleDim.Render(shorten("  · "+n, width)))
	}
	for _, n := range r.Notes {
		b.WriteString("\n" + styleDim.Render(shorten("note: "+n, width)))
	}
	return b.String()
}

type seg struct {
	bytes int64
	color lipgloss.TerminalColor
}

func itemColor(name string) lipgloss.TerminalColor {
	n := strings.ToLower(name)
	switch {
	case strings.Contains(n, "kv"):
		return segKV
	case strings.Contains(n, "lookup"), strings.Contains(n, "embedding"):
		return segLookup
	case strings.Contains(n, "expert"):
		return segExperts
	case strings.Contains(n, "compute"), strings.Contains(n, "overhead"):
		return segOther
	case strings.Contains(n, "vision"), strings.Contains(n, "draft"):
		return segExtra
	}
	return segDense
}

// bar renders a stacked usage bar against a capacity.
func bar(segs []seg, capacity int64, width int) string {
	var used int64
	for _, s := range segs {
		used += s.bytes
	}
	scale := capacity
	if used > scale {
		scale = used
	}
	if scale <= 0 || width <= 0 {
		return styleDim.Render(strings.Repeat("░", max(width, 0)))
	}
	capCells := int(float64(capacity) / float64(scale) * float64(width))
	var b strings.Builder
	cell := 0
	var acc int64
	for _, s := range segs {
		if s.bytes <= 0 {
			continue
		}
		acc += s.bytes
		end := int(float64(acc)/float64(scale)*float64(width) + 0.5)
		if end <= cell && s.bytes > 0 && cell < width {
			end = cell + 1 // keep tiny but non-zero segments visible
		}
		for ; cell < end && cell < width; cell++ {
			if cell >= capCells {
				b.WriteString(lipgloss.NewStyle().Foreground(colBad).Render("▓"))
			} else {
				b.WriteString(lipgloss.NewStyle().Foreground(s.color).Render("█"))
			}
		}
	}
	for ; cell < width; cell++ {
		if cell < capCells {
			b.WriteString(styleDim.Render("░"))
		} else {
			b.WriteString(" ")
		}
	}
	return b.String()
}

// labeled renders text in the column to the right of a label, wrapped
// inside that column.
func labeled(label string, labelW, width int, st lipgloss.Style, text string) string {
	var b strings.Builder
	for i, ln := range strings.Split(st.Width(max(10, width-labelW)).Render(text), "\n") {
		if i > 0 {
			label = ""
		}
		b.WriteString(fmt.Sprintf("%-*s", labelW, label) + ln + "\n")
	}
	return b.String()
}

func pct(used, capacity int64) string {
	if capacity <= 0 {
		return ""
	}
	return fmt.Sprintf(" (%d%%)", int(float64(used)/float64(capacity)*100+0.5))
}

func (m appModel) viewFit(width int) string {
	r := m.result
	p := r.Plan
	var b strings.Builder
	b.WriteString(styleBold.Render("Fit on your hardware") + styleDim.Render("  "+report.HardwareLine(m.settings.HW)) + "\n")

	labelW := 16
	barW := max(10, width-labelW-30)
	var gpuSegs, ramSegs []seg
	for _, it := range p.Items {
		c := itemColor(it.Name)
		if p.Unified {
			gpuSegs = append(gpuSegs, seg{it.GPU, c})
			ramSegs = append(ramSegs, seg{it.GPU + it.CPU, c})
		} else {
			gpuSegs = append(gpuSegs, seg{it.GPU, c})
			ramSegs = append(ramSegs, seg{it.CPU, c})
		}
	}
	usage := func(used, capacity int64) string {
		return fmt.Sprintf(" %s / %s%s", report.Bytes(used), report.Bytes(capacity), pct(used, capacity))
	}
	if p.VRAMCap > 0 || p.Unified {
		label := "GPU VRAM"
		if p.Unified {
			label = "GPU working set"
		}
		b.WriteString(fmt.Sprintf("%-*s", labelW, label) + bar(gpuSegs, p.VRAMCap, barW) + usage(p.VRAMUsed, p.VRAMCap) + "\n")
	}
	ramLabel := "System RAM"
	if p.Unified {
		ramLabel = "Unified memory"
	}
	b.WriteString(fmt.Sprintf("%-*s", labelW, ramLabel) + bar(ramSegs, p.RAMCap, barW) + usage(p.RAMUsed, p.RAMCap) + "\n")
	legend := []struct {
		c lipgloss.TerminalColor
		n string
	}{{segDense, "dense/attn"}, {segExperts, "experts"}, {segLookup, "embeddings/lookup"}, {segKV, "KV"}, {segOther, "compute/overhead"}, {segExtra, "vision/draft"}}
	present := map[lipgloss.TerminalColor]bool{}
	for _, it := range p.Items {
		if it.GPU+it.CPU > 0 {
			present[itemColor(it.Name)] = true
		}
	}
	line := strings.Repeat(" ", labelW)
	lineW := labelW
	for _, l := range legend {
		if !present[l.c] {
			continue
		}
		entry := lipgloss.NewStyle().Foreground(l.c).Render("█") + " " + styleDim.Render(l.n) + "  "
		ew := lipgloss.Width(entry)
		if lineW+ew > width && lineW > labelW {
			b.WriteString(line + "\n")
			line, lineW = strings.Repeat(" ", labelW), labelW
		}
		line += entry
		lineW += ew
	}
	b.WriteString(line + "\n")
	speed, note, fits := report.YourSpeed(*r)
	if !fits {
		speed, note = "—", "does not fit on this hardware"
	} else {
		if strings.Contains(note, "assumes") {
			note += " (set the bandwidth rows above)"
		}
		note += " · t for other machines"
	}
	b.WriteString(labeled("Expected speed", labelW, width, styleBold, speed))
	b.WriteString(labeled("", labelW, width, styleDim, note) + "\n")

	vs := lipgloss.NewStyle().Bold(true)
	switch p.Verdict {
	case planner.FitsGPU:
		vs = vs.Foreground(colGood)
	case planner.FitsOffload, planner.FitsCPU:
		vs = vs.Foreground(colWarn)
	default:
		vs = vs.Foreground(colBad)
	}
	b.WriteString(vs.Render(report.VerdictIcon(p.Verdict)+" "+p.Summary) + "\n")
	for _, h := range p.Hints {
		b.WriteString(styleDim.Render("   → "+h) + "\n")
	}
	if r.Arch != nil && r.Arch.Layers > 0 && (r.MaxCtxGPU > 0 || r.MaxCtxAny > 0) {
		b.WriteString(styleDim.Render(fmt.Sprintf("   max context: %s fully on GPU · %s with offload", ctxOr(r.MaxCtxGPU), ctxOr(r.MaxCtxAny))) + "\n")
	}
	if l := report.MaxParallelLine(*r); l != "" {
		b.WriteString(styleDim.Render("   max parallel users: "+l) + "\n")
	}
	b.WriteString("\n" + styleCmd.Width(width).Render("$ "+r.Command))
	return b.String()
}

// viewMinSpecs shows the smallest hardware for the current settings,
// independent of the configured machine.
func (m appModel) viewMinSpecs(width int) string {
	r := m.result
	var b strings.Builder
	b.WriteString(styleBold.Render("Minimum hardware") + styleDim.Render(fmt.Sprintf("  for %s · %s ctx × %d · KV %s",
		r.Variant, report.Tokens(r.Settings.Context), r.Settings.Parallel, r.Settings.KVType)) + "\n")
	labelW := 18
	for _, l := range report.MinSpecLines(r.MinSpec) {
		label, text := l[0], l[1]
		st := lipgloss.NewStyle()
		if label == "" {
			st = styleDim
		}
		wrapped := st.Width(max(10, width-labelW)).Render(text)
		lines := strings.Split(wrapped, "\n")
		for i, ln := range lines {
			lab := strings.Repeat(" ", labelW)
			if i == 0 && label != "" {
				lab = styleAccent.Render(fmt.Sprintf("%-*s", labelW, label))
			}
			b.WriteString(lab + ln + "\n")
		}
	}
	b.WriteString("\n" + styleDim.Render(fmt.Sprintf("RAM leaves %.0f%% (at least 1 GiB) for the OS · multi-GPU counts a compute buffer and split allowance per card · m back to fit",
		planner.OSReserve*100)))
	return b.String()
}

// viewSpeed shows the tokens/s estimate for the current settings.
func (m appModel) viewSpeed(width int) string {
	r := m.result
	var b strings.Builder
	who := "one user"
	if n := r.Settings.Parallel; n > 1 {
		who = fmt.Sprintf("per user with all %d active at once", n)
	}
	b.WriteString(styleBold.Render("Speed estimate") + styleDim.Render(fmt.Sprintf("  %s · %s ctx · KV %s · tokens/s, %s",
		r.Variant, report.Tokens(r.Settings.Context), r.Settings.KVType, who)) + "\n")
	lines := report.SpeedLines(*r)
	wTier, wMach, wPlace := 10, 10, 10
	for _, l := range lines {
		wTier, wMach, wPlace = max(wTier, len(l[0])), max(wMach, lipgloss.Width(l[1])), max(wPlace, len(l[2]))
	}
	wMach = min(wMach, max(16, width-wTier-wPlace-34))
	b.WriteString(styleDim.Render(fmt.Sprintf("%-*s  %-*s  %-*s  %15s  %8s", wTier, "", wMach, "machine", wPlace, "placement", "generate", "prompt")) + "\n")
	tierColor := map[string]lipgloss.TerminalColor{"slowest": colBad, "slow": colWarn, "normal": segDense, "fast": colGood, "very fast": segExtra, "yours": colAccent}
	for _, l := range lines {
		st := lipgloss.NewStyle().Foreground(tierColor[l[0]])
		if l[0] == "yours" {
			st = st.Bold(true)
		}
		b.WriteString(st.Render(fmt.Sprintf("%-*s", wTier, l[0])) + "  " +
			fmt.Sprintf("%-*s  %-*s  ", wMach, shorten(l[1], wMach), wPlace, l[2]) +
			styleBold.Render(fmt.Sprintf("%15s", l[3])) + fmt.Sprintf("  %8s", l[4]) + "\n")
	}
	for _, n := range report.SpeedNote(*r) {
		b.WriteString(styleDim.Render(shorten(n, width)) + "\n")
	}
	return strings.TrimSuffix(b.String(), "\n")
}

// clock formats a duration as m:ss.
func clock(d time.Duration) string {
	s := int(d.Seconds())
	return fmt.Sprintf("%d:%02d", s/60, s%60)
}

// quoteProgress is the body of the quote screen while a quote runs: the
// stage, how long it has taken, and the latest things it did (each search,
// each page), so a quote that takes minutes never looks stuck.
func (m appModel) quoteProgress(width, rows int) []string {
	stage := m.quoteStage
	if stage == "" {
		stage = "Asking " + m.quoteWith + " for a quote in " + m.cfg.Quote.Country + "…"
	}
	meta := clock(time.Since(m.quoteStart)) + " elapsed · gives up after " + clock(m.quoteTimeout())
	for _, k := range []struct{ kind, one, many string }{
		{"search", "search", "searches"}, {"page", "page read", "pages read"}, {"price", "price found", "prices found"}} {
		if n := m.quoteCount[k.kind]; n == 1 {
			meta += " · 1 " + k.one
		} else if n > 1 {
			meta += fmt.Sprintf(" · %d %s", n, k.many)
		}
	}
	body := []string{m.spin.View() + " " + shorten(stage, max(10, width-2)), styleDim.Render("  " + meta), ""}
	log := m.quoteLog
	if keep := max(3, rows-len(body)-2); len(log) > keep {
		log = log[len(log)-keep:]
	}
	for _, a := range log {
		verb := a.Verb()
		if verb == "" {
			verb = "·"
		}
		body = append(body, "  "+styleAccent.Render(fmt.Sprintf("%-10s", verb))+shorten(a.Text, max(10, width-14)))
	}
	switch {
	case m.quoteStatus != "":
		body = append(body, styleDim.Render("  "+shorten(m.quoteStatus, max(10, width-4))+"…"))
	case len(log) == 0:
		body = append(body, styleDim.Render("  waiting for the first step: agents search the web and can take a few minutes; a local model depends on your hardware"))
	}
	return body
}

// viewQuote is the full-screen machine quote.
// quoteBody is the text of the quote screen, wrapped to the box, and how
// many of its lines fit. When there are more, two of the lines that fit
// are kept for the "more above / more below" markers.
func (m appModel) quoteBody() (body []string, rows int) {
	w := max(m.width, 60)
	inner := w - 8
	switch {
	case m.offerInstall || m.browserInstalling && m.pendingQuote:
		body = m.offerLines(inner)
	case m.pendingQuote && m.browserBusy:
		body = []string{m.spin.View() + " Checking the live-price browser…"}
	case m.quoting:
		body = m.quoteProgress(inner, max(5, m.height-6))
	case m.quoteErr != "":
		body = []string{styleErr.Render("✗ quote failed"), ""}
		body = append(body, strings.Split(lipgloss.NewStyle().Width(inner).Render(m.quoteErr), "\n")...)
	case m.quoteRes != nil:
		body = strings.Split(lipgloss.NewStyle().Width(inner).Render(strings.TrimRight(m.quoteRes.String(), "\n")), "\n")
	}
	// Header (1 line), box border (2), title (1), help (1).
	rows = max(5, m.height-6)
	if len(body) > rows {
		rows -= 2
	}
	return body, rows
}

// quotePage is how far a page key scrolls the quote.
func (m appModel) quotePage() int {
	_, rows := m.quoteBody()
	return max(1, rows-2)
}

// scrollQuote moves the quote by delta lines, never past either end.
func (m *appModel) scrollQuote(delta int) {
	body, rows := m.quoteBody()
	m.quoteScroll = max(0, min(m.quoteScroll+delta, len(body)-rows))
}

func (m appModel) viewQuote() string {
	w := max(m.width, 60)
	body, rows := m.quoteBody()
	maxScroll := max(0, len(body)-rows)
	scroll := min(m.quoteScroll, maxScroll)
	visible := body[scroll:min(len(body), scroll+rows)]
	if maxScroll > 0 {
		// Say plainly that there is more, and which way.
		above, below := styleDim.Render("  · top of the quote ·"), styleDim.Render("  · end of the quote ·")
		lines := func(n int) string {
			if n == 1 {
				return "1 more line"
			}
			return fmt.Sprintf("%d more lines", n)
		}
		if scroll > 0 {
			above = styleSel.Render("  ▲ "+lines(scroll)+" above") + styleDim.Render("  ↑ / pgup / g")
		}
		if scroll < maxScroll {
			below = styleSel.Render("  ▼ "+lines(maxScroll-scroll)+" below") + styleDim.Render("  ↓ / space / pgdn / G")
		}
		visible = append(append([]string{above}, visible...), below)
	}
	title := styleBold.Render("Machine quote") + styleDim.Render("  "+m.quoteFor)
	box := styleBox.Width(w - 4).Render(title + "\n" + strings.Join(visible, "\n"))

	help := " esc/p back"
	switch {
	case m.offerInstall || m.pendingQuote:
		help = " n model estimates · s setup · esc cancel"
		if m.canInstall() {
			help = " y install ·" + help
		}
		if m.browserInstalling {
			help = " esc hide (the install continues)"
		}
	case m.quoting:
		help = " esc cancel"
	default:
		help += " · r re-run · n other country"
	}
	if maxScroll > 0 {
		help = " ↑↓ scroll · space/pgup page · g/G top/end ·" + help
	}
	help += " · q quit"
	footer := styleDim.Render(help)
	return lipgloss.JoinVertical(lipgloss.Left, m.header(), box, footer)
}

func ctxOr(n int) string {
	if n == 0 {
		return "none"
	}
	return report.Tokens(n)
}

func (m appModel) viewHelp() string {
	lines := []string{
		styleBold.Render("Keys"),
		"↑/↓ k/j tab     move between settings",
		"←/→ h/l + / -   change the selected value; numbers move in 10s, then 50s and 100s while held",
		"enter / e       type a value (context like 32k or 1m, sizes in GiB)",
		"m               toggle minimum hardware / fit on your hardware",
		"t               tokens/s estimate: slowest to very fast reference machines, plus yours",
		"p               price a complete machine in your country with your own model",
		"s               model setup: the endpoint or CLI (claude, codex, grok) used for quotes",
		"b               open another model (the URL page)",
		"esc             one step back: closes this help, a panel (min specs, tok/s), the quote or setup;",
		"                it never leaves for the URL page",
		"q / ctrl+c      quit",
		"",
		styleBold.Render("How it is computed"),
		"Weights: exact tensor sizes from safetensors / GGUF headers (range requests).",
		"KV cache: from layer count, KV heads × head dim (or MLA keys, sliding windows,",
		"  recurrent state, indexer keys, DeepSeek-V4 compressed KV) × context × parallel × cache type,",
		"  laid out as llama.cpp allocates it with -np given.",
		"Compute buffer: heuristic (ubatch × layer width, plus attention masks), fitted to llama-server",
		"  logs; assumes flash attention. Layers split over several GPUs need one per GPU.",
		fmt.Sprintf("Placement mirrors llama.cpp: embeddings/lookup tables in RAM, KV + attention on GPU,\n  then experts (--n-cpu-moe) or whole layers (-ngl, which counts the output head). %.1f GiB/GPU runtime overhead reserved.", float64(planner.Overhead(m.settings.GPUOverhead))/hw.GB),
	}
	return styleBox.Width(max(m.width-4, 40)).Render(strings.Join(lines, "\n"))
}

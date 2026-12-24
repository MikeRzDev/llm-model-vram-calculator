package quote

import (
	"fmt"
	"io"
	"math"
	"regexp"
	"strings"
	"text/tabwriter"
	"unicode"
)

var mdLink = regexp.MustCompile(`\[([^\]]+)\]\((https?://[^)\s]+)\)`)

// plainLinks turns markdown links into "text (url)" for a terminal.
func plainLinks(s string) string {
	return mdLink.ReplaceAllString(strings.TrimSpace(s), "$1 ($2)")
}

var targetTitle = map[string]string{
	"cheapest": "Cheapest build that works",
	"full_gpu": "Full GPU build",
}

var tierTitle = map[string]string{
	"full_gpu":       "everything in VRAM",
	"expert_offload": "GPU + experts in RAM",
	"apple_silicon":  "Apple Silicon",
	"cpu_only":       "CPU only",
}

// Money formats an amount with thousands separators and the currency code.
func Money(v float64, currency string) string {
	neg := v < 0
	v = math.Abs(v)
	whole := int64(v)
	cents := int64(math.Round((v - float64(whole)) * 100))
	if cents == 100 {
		whole, cents = whole+1, 0
	}
	s := fmt.Sprint(whole)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	if cents > 0 {
		s += fmt.Sprintf(".%02d", cents)
	}
	if neg {
		s = "-" + s
	}
	if currency != "" {
		s += " " + currency
	}
	return s
}

// Write renders the quote as plain text. Names, notes and titles come from
// web pages and the model, so control characters are left out.
func (q *Quote) Write(w io.Writer) {
	var b strings.Builder
	q.write(&b)
	io.WriteString(w, strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' {
			return -1
		}
		return r
	}, b.String()))
}

func (q *Quote) write(w io.Writer) {
	fmt.Fprintf(w, "Quote for %s", q.Country)
	if q.Currency != "" {
		fmt.Fprintf(w, " (%s)", q.Currency)
	}
	fmt.Fprintf(w, " · via %s\n", q.Backend)
	if q.PriceBasis != "" {
		fmt.Fprintf(w, "Prices: %s\n", q.PriceBasis)
	}
	livePriced := false
	for _, b := range q.Builds {
		for _, p := range b.Parts {
			livePriced = livePriced || p.Live
		}
	}
	for _, b := range q.Builds {
		title := targetTitle[b.Target]
		if title == "" {
			title = b.Target
		}
		fmt.Fprintf(w, "\n%s — %s", title, b.Title)
		if t := tierTitle[b.Tier]; t != "" {
			fmt.Fprintf(w, " [%s]", t)
		}
		fmt.Fprintln(w)
		tw := tabwriter.NewWriter(w, 2, 4, 2, ' ', 0)
		var sources []string
		for _, p := range b.Parts {
			qty := ""
			if p.Qty != 1 {
				qty = fmt.Sprintf("%g× ", float64(p.Qty))
			}
			ref := ""
			src := plainLinks(p.Source)
			if p.URL != "" {
				src = strings.TrimSpace(src + " " + p.URL)
			}
			if src != "" {
				sources = append(sources, src)
				ref = fmt.Sprintf(" [%d]", len(sources))
			}
			price := Money(float64(p.Qty)*float64(p.UnitPrice), "")
			switch {
			case p.Included:
				price = "incl." // inside another line, or not needed
			case livePriced && !p.Live:
				price = "≈" + price // model estimate among live prices
			}
			fmt.Fprintf(tw, "  %s\t%s\t%s%s%s\n", p.Category, price, qty, p.Item, ref)
		}
		total := Money(float64(b.Total), q.Currency)
		if b.Unpriced > 0 {
			total += fmt.Sprintf("  (without %d unpriced part(s))", b.Unpriced)
		}
		fmt.Fprintf(tw, "  Total\t%s\t\n", total)
		tw.Flush()
		for i, s := range sources {
			fmt.Fprintf(w, "    [%d] %s\n", i+1, s)
		}
		if miss := b.Missing(); len(miss) > 0 {
			fmt.Fprintf(w, "  ! Not listed by the model: %s. The build is incomplete without them; re-run the quote, or price them yourself.\n", strings.Join(miss, ", "))
		}
		if b.Speed != "" {
			fmt.Fprintf(w, "  Expected speed: %s\n", b.Speed)
		}
		if b.Rationale != "" {
			fmt.Fprintf(w, "  Why: %s\n", plainLinks(b.Rationale))
		}
	}
	if len(q.Notes) > 0 {
		fmt.Fprintln(w, "\nNotes:")
		for _, n := range q.Notes {
			fmt.Fprintf(w, "  · %s\n", plainLinks(n))
		}
	}
	if livePriced {
		fmt.Fprintln(w, "\nLive prices are as listed when checked; confirm price, stock, tax and shipping with the retailer before buying. ≈ marks model estimates.")
	} else {
		fmt.Fprintln(w, "\nPrices are model-generated estimates: check them with the retailers before buying.")
	}
}

// String renders the quote as plain text.
func (q *Quote) String() string {
	var b strings.Builder
	q.Write(&b)
	return b.String()
}

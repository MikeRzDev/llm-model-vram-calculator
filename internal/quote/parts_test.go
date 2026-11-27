package quote

import (
	"strings"
	"testing"
)

func TestPartKind(t *testing.T) {
	for cat, want := range map[string]string{
		"GPU": "gpu", "GPUs": "gpu", "Graphics card": "gpu", "Video card": "gpu",
		"CPU": "cpu", "Processor": "cpu",
		"CPU cooler": "cooling", "Cooling": "cooling", "Case fans": "cooling", "AIO": "cooling",
		"Motherboard": "motherboard", "Mainboard": "motherboard",
		"RAM": "ram", "Memory": "ram", "Unified memory": "ram",
		"Storage": "storage", "SSD": "storage", "NVMe drive": "storage", "HDD": "storage",
		"PSU": "psu", "Power supply": "psu",
		"Case": "case", "Chassis": "case", "Open-air frame": "case", // "frame" is not "ram"
		"Machine": "machine", "Complete machine": "machine", "Mac": "machine",
		"Riser cables": "", "GPU riser cables": "", "Tax": "", "Shipping": "", "Program license": "",
	} {
		if got := PartKind(cat); got != want {
			t.Errorf("PartKind(%q) = %q, want %q", cat, got, want)
		}
	}
}

// The quote the user got back: parts in the model's own order, a Mac as
// one line. Everything is named, in a fixed order, with what is missing
// called out.
func TestBuildPartsOrderAndMissing(t *testing.T) {
	q, err := Parse(`{"country":"United States","currency":"USD","quotes":[
	 {"target":"cheapest","tier":"expert_offload","title":"EPYC + 5x Arc","parts":[
	   {"category":"Tax","item":"sales tax","unit_price":100},
	   {"category":"CPU cooler","item":"Noctua NH-U14S TR4-SP3","unit_price":109},
	   {"category":"Riser cables","item":"LINKUP riser","qty":5,"unit_price":55},
	   {"category":"Storage","item":"Samsung 9100 PRO 2 TB","unit_price":395},
	   {"category":"RAM","item":"64 GB DDR4-3200 RDIMM","qty":8,"unit_price":710},
	   {"category":"CPU","item":"AMD EPYC 7543P","unit_price":1950},
	   {"category":"GPU","item":"Intel Arc Pro B60 24 GB","qty":5,"unit_price":660}]},
	 {"target":"full_gpu","tier":"apple_silicon","title":"Mac Studio","parts":[
	   {"category":"Storage","item":"built-in 1 TB SSD","included":true},
	   {"category":"GPU","item":"80-core GPU (M5 Ultra)","included":true},
	   {"category":"CPU","item":"Apple M5 Ultra, 36-core","included":true},
	   {"category":"RAM","item":"512 GB unified memory","included":true},
	   {"category":"Motherboard","item":"built in","included":true},
	   {"category":"PSU","item":"built-in 480 W","included":true},
	   {"category":"Case","item":"Mac Studio enclosure","included":true},
	   {"category":"Cooling","item":"built-in","included":true},
	   {"category":"Machine","item":"Apple Mac Studio M5 Ultra 512 GB","unit_price":22299}]},
	 {"target":"x","tier":"cpu_only","title":"CPU box","parts":[{"category":"CPU","item":"EPYC 9334","unit_price":2000}]}]}`)
	if err != nil {
		t.Fatal(err)
	}
	order := func(b Build) string {
		var c []string
		for _, p := range b.Parts {
			c = append(c, p.Category)
		}
		return strings.Join(c, ", ")
	}
	b := q.Builds[0]
	if got := order(b); got != "GPU, CPU, RAM, Storage, CPU cooler, Riser cables, Tax" {
		t.Errorf("order = %s", got)
	}
	if got := strings.Join(b.Missing(), ", "); got != "Motherboard, PSU, Case" {
		t.Errorf("missing = %s", got)
	}
	mac := q.Builds[1]
	if got := order(mac); got != "Machine, GPU, CPU, Motherboard, RAM, Storage, PSU, Case, Cooling" {
		t.Errorf("mac order = %s", got)
	}
	// Included lines are neither missing nor unpriced, and add nothing.
	if len(mac.Missing()) != 0 || mac.Unpriced != 0 || mac.Total != 22299 {
		t.Errorf("mac: missing %v, unpriced %d, total %v", mac.Missing(), mac.Unpriced, mac.Total)
	}
	// A CPU-only build needs no GPU line.
	if got := strings.Join(q.Builds[2].Missing(), ", "); strings.Contains(got, "GPU") || !strings.Contains(got, "Motherboard") {
		t.Errorf("cpu-only missing = %s", got)
	}

	// Column widths aside, the rows read: category, price, quantity × item.
	out := strings.Join(strings.Fields(q.String()), " ")
	for _, want := range []string{
		"! Not listed by the model: Motherboard, PSU, Case.",
		"GPU 3,300 5× Intel Arc Pro B60 24 GB",
		"CPU 1,950 AMD EPYC 7543P",
		"CPU incl. Apple M5 Ultra, 36-core",
		"Storage incl. built-in 1 TB SSD",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
	// The GPU and CPU lead each build.
	if i, j := strings.Index(out, "Intel Arc Pro B60"), strings.Index(out, "Samsung 9100"); i < 0 || i > j {
		t.Error("the GPU is not above the storage")
	}
}

func TestPromptAsksForEveryPart(t *testing.T) {
	p := Prompt(Request{Country: "Mexico"}, true)
	for _, want := range []string{`"GPU", "CPU", "Motherboard", "RAM", "Storage", "PSU", "Case", "Cooling"`,
		"brand, model number and size", `"included": true`, `category "Machine"`} {
		if !strings.Contains(p, want) {
			t.Errorf("the prompt lacks %q", want)
		}
	}
}

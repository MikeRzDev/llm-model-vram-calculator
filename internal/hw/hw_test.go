package hw

import "testing"

func TestMetalBudget(t *testing.T) {
	// recommendedMaxWorkingSetSize as llama.cpp logs it (decimal MB) on
	// macOS 26 and later, by installed RAM in GB.
	cases := []struct {
		gb int64
		mb float64
	}{
		{8, 5726.63}, {16, 12713.12}, {18, 14302.25}, {24, 19069.67}, {32, 26800.60}, {36, 30150.67}, {48, 40200.90},
		{64, 55662.79}, {96, 83494.17}, {128, 115448.73}, {192, 173173.08}, {256, 239143.78}, {512, 498216.21},
	}
	for _, c := range cases {
		got := float64(MetalBudget(c.gb*GB)) / 1e6
		if d := got - c.mb; d < -0.03 || d > 0.03 { // within two pages
			t.Errorf("%d GB: %.2f MB, macOS reports %.2f", c.gb, got, c.mb)
		}
	}
	// This 36 GB machine, to the byte.
	if got := MetalBudget(36 * GB); got != 30150672384 {
		t.Errorf("36 GB: %d bytes, want 30150672384", got)
	}
	// macOS 15 and earlier.
	old := []struct {
		gb int64
		mb float64
	}{{8, 5726.63}, {16, 11453.25}, {24, 17179.87}, {32, 22906.50}, {36, 28991.03}, {64, 51539.61}, {128, 103079.22}}
	for _, c := range old {
		got := float64(MetalBudgetLegacy(c.gb*GB)) / 1e6
		if d := got - c.mb; d < -0.03 || d > 0.03 {
			t.Errorf("legacy %d GB: %.2f MB, macOS reported %.2f", c.gb, got, c.mb)
		}
	}
	if !IsDefaultMetalBudget(36*GB, 30150672384) || !IsDefaultMetalBudget(36*GB, MetalBudgetLegacy(36*GB)) || IsDefaultMetalBudget(36*GB, 32*GB) {
		t.Error("IsDefaultMetalBudget")
	}
	// The limit never shrinks as RAM grows (the min-spec search relies on it).
	prev := int64(0)
	for ram := int64(4 * GB); ram <= 600*GB; ram += GB / 4 {
		if b := MetalBudget(ram); b < prev {
			t.Fatalf("limit drops at %d bytes of RAM", ram)
		} else {
			prev = b
		}
	}
}

func TestPerGPU(t *testing.T) {
	h := Hardware{RAM: 64 * GB}
	h.SetGPUs(4, 80*GB)
	if h.VRAM != 320*GB || h.GPUs != 4 || h.PerGPU() != 80*GB {
		t.Errorf("4 × 80 GiB: %+v", h)
	}
	// Changing the count keeps each card's size.
	h.SetGPUs(2, h.PerGPU())
	if h.VRAM != 160*GB || h.PerGPU() != 80*GB {
		t.Errorf("2 × 80 GiB: %+v", h)
	}
	// The card keeps its name, with the new count.
	h = Hardware{VRAM: 48 * GB, GPUs: 2, GPUName: "2× NVIDIA GeForce RTX 3090"}
	h.SetGPUs(4, h.PerGPU())
	if h.VRAM != 96*GB || h.GPUName != "4× NVIDIA GeForce RTX 3090" {
		t.Errorf("4 × 3090: %+v", h)
	}
	h.SetGPUs(1, h.PerGPU())
	if h.VRAM != 24*GB || h.GPUName != "NVIDIA GeForce RTX 3090" {
		t.Errorf("1 × 3090: %+v", h)
	}
	h.SetGPUs(0, 24*GB)
	if h.VRAM != 0 || h.GPUs != 0 || h.GPUName != "" || h.PerGPU() != 0 {
		t.Errorf("no GPU: %+v", h)
	}
	// One pool (Apple Silicon, or a single card): per GPU is all of it.
	if got := (Hardware{VRAM: 30 * GB, GPUs: 1, Unified: true}).PerGPU(); got != 30*GB {
		t.Errorf("unified per GPU = %d", got)
	}
}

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

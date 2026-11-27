package tui

import (
	"testing"
	"time"
)

func TestNudge(t *testing.T) {
	m := &appModel{}
	for _, c := range []struct {
		cur, lo, hi float64
		accel, dir  int
		want        float64
	}{
		{36, 1, 4096, 1, +1, 40}, // to the next multiple of 10
		{36, 1, 4096, 1, -1, 30},
		{40, 1, 4096, 1, +1, 50},
		{40, 1, 4096, 1, -1, 30},
		{1, 1, 4096, 1, +1, 10},
		{10, 1, 4096, 1, -1, 1}, // the floor
		{5, 0, 4096, 1, -1, 0},
		{4090, 1, 4096, 1, +1, 4096}, // the ceiling
		{36, 1, 4096, 5, +1, 50},     // held: multiples of 50
		{320, 1, 4096, 5, -1, 300},
		{320, 1, 4096, 10, +1, 400}, // then of 100
		{320, 1, 4096, 10, -1, 300},
		{23.5, 0, 4096, 1, +1, 30},
	} {
		m.accel = c.accel
		if got := m.nudge(c.cur, c.lo, c.hi, c.dir); got != c.want {
			t.Errorf("nudge(%v, accel %d, dir %d) = %v, want %v", c.cur, c.accel, c.dir, got, c.want)
		}
	}
}

func TestHeld(t *testing.T) {
	m := &appModel{}
	// Single presses, far apart: always the plain step.
	for i := 0; i < 30; i++ {
		if got := m.held(+1, 3); got != 1 {
			t.Fatalf("press %d = ×%d", i, got)
		}
		m.stepAt = m.stepAt.Add(-time.Second)
	}
	// A held key repeats quickly: the step grows.
	m = &appModel{}
	var got []int
	for i := 0; i < 20; i++ {
		got = append(got, m.held(+1, 3))
	}
	if got[0] != 1 || got[4] != 1 || got[5] != 5 || got[14] != 5 || got[15] != 10 || got[19] != 10 {
		t.Errorf("multipliers = %v", got)
	}
	// Turning around, or moving to another row, starts over.
	if m.held(-1, 3) != 1 || m.held(-1, 4) != 1 {
		t.Error("a new direction or row kept the speed")
	}
}

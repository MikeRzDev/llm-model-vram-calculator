package tui

import (
	"reflect"
	"testing"
)

func TestCtxStepsWithYaRN(t *testing.T) {
	got := ctxSteps(131072, 40960)
	want := []float64{512, 1024, 2048, 4096, 8192, 16384, 32768, 40960, 65536, 131072}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("ctxSteps(131072, 40960) = %v, want %v", got, want)
	}
	if got := ctxSteps(40960, 40960); got[len(got)-1] != 40960 || got[len(got)-2] != 32768 {
		t.Errorf("without YaRN the bar ends at the trained length: %v", got)
	}
}

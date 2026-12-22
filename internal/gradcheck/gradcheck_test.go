package gradcheck

import (
	"math"
	"testing"
)

func TestCheck(t *testing.T) {
	x := []float64{0.5, -2, 3}
	f := func() float64 { return x[0]*x[0] + x[1]*x[2] }
	if err := Check(f, x, []float64{1, 3, -2}); err > 1e-8 {
		t.Errorf("correct gradient: error %g", err)
	}
	if err := Check(f, x, []float64{1, 3, -2.01}); err < 1e-3 {
		t.Errorf("wrong gradient: error %g", err)
	}
	if err := Check(f, x, []float64{math.NaN(), 3, -2}); !math.IsInf(err, 1) {
		t.Errorf("NaN gradient: error %g", err)
	}
	if x[0] != 0.5 || x[1] != -2 || x[2] != 3 {
		t.Errorf("x was changed: %v", x)
	}
}

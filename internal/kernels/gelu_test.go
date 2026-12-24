package kernels

import (
	"math"
	"testing"
)

func TestGELUTable(t *testing.T) {
	var x []float32
	for v := -12.0; v <= 12; v += 0.00137 {
		x = append(x, float32(v))
	}
	x = append(x, 0, -8, 8, float32(math.Nextafter32(8, 0)), 1e30, -1e30)
	y, g, ones := make([]float32, len(x)), make([]float32, len(x)), make([]float32, len(x))
	for i := range ones {
		ones[i] = 1
	}
	Apply(GELU, y, x)
	ApplyGrad(GELU, g, ones, x, y)
	for i, v := range x {
		v := float64(v)
		p := normal(v)
		if want := v * p; math.Abs(float64(y[i])-want) > 1e-7*max(1, math.Abs(want)) {
			t.Fatalf("GELU(%v) = %v, want %v", v, y[i], want)
		}
		if want := p + v*density(v); math.Abs(float64(g[i])-want) > 2e-7 {
			t.Fatalf("gradient at %v = %v, want %v", v, g[i], want)
		}
	}
	nan := []float32{float32(math.NaN())}
	ng := []float32{0}
	Apply(GELU, nan, nan)
	ApplyGrad(GELU, ng, []float32{1}, nan, nan)
	if nan[0] == nan[0] || ng[0] == ng[0] {
		t.Error("NaN must stay NaN")
	}
}

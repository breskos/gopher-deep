package device

import "testing"

func TestUnknownKernel(t *testing.T) {
	r := &Reference{}
	for _, k := range []Kernel{-1, Kernels} {
		if err := r.Run(Call{Kernel: k}); err == nil {
			t.Errorf("kernel %d", k)
		}
	}
}

func TestSlopes(t *testing.T) {
	if got := slope(Linear, 5, 0, []float32{3, 1}); got != 3 {
		t.Errorf("slope %v of a line", got)
	}
	if got := slope(Leaky, -2, -0.2, []float32{0.1}); got != float64(float32(0.1)) {
		t.Errorf("slope %v below zero", got)
	}
	if got := slope(Leaky, 2, 2, []float32{0.1}); got != 1 {
		t.Errorf("slope %v above zero", got)
	}
}

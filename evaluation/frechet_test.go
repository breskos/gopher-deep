package evaluation

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestFrechet(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	// Rows with known mean, deviation and connection between two values.
	draw := func(n int, mean, deviation, both float64) *tensor.Tensor {
		x, _ := tensor.New(n, 3)
		for i := range n {
			a, b := rng.NormFloat64(), rng.NormFloat64()
			x.Data()[3*i] = float32(mean + deviation*a)
			x.Data()[3*i+1] = float32(deviation * (both*a + math.Sqrt(1-both*both)*b))
			x.Data()[3*i+2] = float32(deviation * rng.NormFloat64())
		}
		return x
	}
	a := draw(40000, 0, 1, 0)
	// With connection c, the eigenvalues of the covariance are 1+c, 1-c and 1.
	linked := 2*3 - 2*(math.Sqrt(1.8)+math.Sqrt(0.2)+1)
	for name, c := range map[string]struct {
		b    *tensor.Tensor
		want float64
	}{
		"same": {a, 0}, "equal": {draw(40000, 0, 1, 0), 0}, "moved": {draw(40000, 2, 1, 0), 4},
		"wider": {draw(40000, 0, 3, 0), 12}, "linked": {draw(40000, 0, 1, 0.8), linked},
	} {
		if got, err := Frechet(a, c.b); err != nil || math.Abs(got-c.want) > 0.03*max(1, c.want) {
			t.Errorf("%s: got %v, %v, want %v", name, got, err, c.want)
		}
	}
	flat, _ := tensor.New(3)
	bad, _ := tensor.New(5, 3)
	bad.Data()[4] = float32(math.NaN())
	for name, b := range map[string]*tensor.Tensor{"nil": nil, "flat": flat, "not finite": bad} {
		if _, err := Frechet(a, b); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// Normalizing over steps must not depend on the length of the sequence, and in
// training every value must have mean 0 and deviation 1 over all steps.
func TestBatchNormOverSteps(t *testing.T) {
	n, err := New(Config{Input: []int{6, 2}, Layers: []Layer{BatchNorm(OverSteps())}})
	if err != nil {
		t.Fatal(err)
	}
	if n.NumParams() != 4 {
		t.Errorf("%d parameters, want 4", n.NumParams())
	}
	rng := rand.New(rand.NewPCG(1, 2))
	x, err := tensor.New(8, 6, 2)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(3 + 5*rng.NormFloat64())
	}
	tape := grad.NewTape(grad.Training(rng))
	y := n.Forward(tape, tape.Const(x))
	if err := tape.Err(); err != nil {
		t.Fatal(err)
	}
	for c := range 2 {
		var sum, squares float64
		for i := c; i < len(y.Data()); i += 2 {
			v := float64(y.Data()[i])
			sum, squares = sum+v/48, squares+v*v/48
		}
		if math.Abs(sum) > 1e-5 || math.Abs(squares-1) > 1e-3 {
			t.Errorf("value %d: mean %v, mean square %v", c, sum, squares)
		}
	}
	s, err := n.NewStepper()
	if err != nil {
		t.Fatal(err)
	}
	row, err := x.Row(0)
	if err != nil {
		t.Fatal(err)
	}
	want, err := n.Predict(row)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 6 {
		got, err := s.Step(row.Data()[2*i : 2*i+2]...)
		if err != nil || math.Abs(float64(got[0]-want[2*i])) > 1e-6 {
			t.Errorf("step %d: %v, want %v, %v", i, got, want[2*i:2*i+2], err)
		}
	}
}

package grad

import (
	"math"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestCTC(t *testing.T) {
	x, err := tensor.New(2, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i*7%5) / 3
	}
	p := &Param{Name: "x", Value: x}
	labels := []int{1, 2, 1, -1}
	tape := NewTape()
	if err := tape.Backward(tape.CTC(tape.Param(p), labels)); err != nil {
		t.Fatal(err)
	}
	value := func() float64 {
		t := NewTape(NoGrad())
		return t.CTC(t.Param(p), labels).Item()
	}
	for i := range x.Data() {
		old := x.Data()[i]
		x.Data()[i] = old + 0.01
		up := value()
		x.Data()[i] = old - 0.01
		down := value()
		x.Data()[i] = old
		if want := (up - down) / 0.02; math.Abs(want-float64(p.Grad.Data()[i])) > 1e-3 {
			t.Errorf("value %d: gradient %v, want %v", i, p.Grad.Data()[i], want)
		}
	}
	for name, bad := range map[string][]int{
		"number of labels": {1, 2, 1}, "label 0": {0, 1}, "large label": {3, 1}, "too long": {1, 1, 1, 1, 1, 1}, "no room for a pause": {1, 1, 1, 2, -1, -1},
	} {
		tape := NewTape()
		if tape.CTC(tape.Const(x), bad); tape.Err() == nil {
			t.Errorf("%s: no error", name)
		}
		if tape.CTC(tape.Const(x), labels); tape.Err() == nil {
			t.Error("the error is gone")
		}
	}
}

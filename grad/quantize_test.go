package grad

import (
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestQuantize(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{-7, -0.06, -0.05, 0.025, 0.075, 0.3, 6.3, 6.4, 7}, 9)
	p := NewParam("x", x)
	tp := NewTape()
	y := tp.Quantize(tp.Param(p), 0.05, 128, 0, 255)
	if err := tp.Backward(tp.Sum(y)); err != nil {
		t.Fatal(err)
	}
	// 0.025/0.05 and 0.075/0.05 lie between two numbers and go to the even one.
	want := []float32{-6.4, -0.05, -0.05, 0, 0.1, 0.3, 6.3, 6.35, 6.35}
	grads := []float32{0, 1, 1, 1, 1, 1, 1, 0, 0}
	for i, v := range y.Data() {
		if math.Abs(float64(v-want[i])) > 1e-6 || p.Grad.Data()[i] != grads[i] {
			t.Errorf("value %d: %v with gradient %v, want %v and %v", i, v, p.Grad.Data()[i], want[i], grads[i])
		}
	}
	for _, c := range []struct {
		scale     float64
		low, high int
	}{{0, 0, 255}, {-1, 0, 255}, {math.Inf(1), 0, 255}, {math.NaN(), 0, 255}, {0.1, 5, 5}} {
		tp := NewTape()
		tp.Quantize(tp.Const(x), c.scale, 0, c.low, c.high)
		if !errors.Is(tp.Err(), ErrValue) {
			t.Errorf("%+v: %v", c, tp.Err())
		}
	}
	tp = NewTape()
	tp.Quantize(tp.Reshape(tp.Const(x), 4), 0.1, 0, 0, 255)
	if tp.Quantize(tp.Const(x), 0.1, 0, 0, 255); tp.Err() == nil {
		t.Error("a failed tape goes on")
	}
}

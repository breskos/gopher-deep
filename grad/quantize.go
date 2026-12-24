package grad

import "math"

// Quantize rounds every value to the nearest one that a whole number q from low
// to high stands for, scale·(q − zero), as files with 8 bits per value do: for
// uint8, low is 0 and high 255; for int8, -128 and 127. Halves are rounded to the
// even number. Values beyond the range get its ends. It computes with float32,
// as QuantizeLinear and DequantizeLinear of ONNX do, so the results are the same
// also where a value lies exactly between two.
//
// The gradient passes through unchanged inside the range and is zero outside, so
// a network can learn with Quantize as it will compute later with 8 bits
// (training aware of quantization).
func (t *Tape) Quantize(x *Var, scale float64, zero, low, high int) *Var {
	if !t.ready("Quantize", x) {
		return t.failed()
	}
	if !(scale > 0) || math.IsInf(scale, 0) || low >= high {
		return t.fail("Quantize", ErrValue, "scale %v and range from %d to %d", scale, low, high)
	}
	y := t.result(x.shape, x)
	s, z, lo, hi := float32(scale), float64(zero), float64(low), float64(high)
	t.run.Do(len(x.data), 4, func(from, to int) {
		for i := from; i < to; i++ {
			q := math.RoundToEven(float64(x.data[i]/s)) + z
			y.data[i] = float32(min(max(q, lo), hi)-z) * s
		}
	})
	if y.grad == nil {
		return y
	}
	// The ends of the range in values, with half a step on either side.
	bottom, top := float32(lo-z-0.5)*s, float32(hi-z+0.5)*s
	return t.record(y, func() {
		for i, g := range y.grad {
			if v := x.data[i]; v >= bottom && v <= top {
				x.grad[i] += g
			}
		}
	})
}

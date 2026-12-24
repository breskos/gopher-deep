package kernels

import "math"

// The functions of this file work with float32 and compute many values at once, 3 to 20
// times as fast as package math. Their relative error is below 3e-7, which is about two
// steps between neighboring float32 numbers. A value does not depend on its position.

// chunk is the number of values that need memory on the stack at once.
const chunk = 256

// exp32 computes e to the power of x like the kernels in assembly.
func exp32(x float32) float32 {
	if x != x {
		return x
	}
	x = max(-104, min(x, 89))
	half := float32(0.5)
	if x < 0 {
		half = -0.5
	}
	n := int32(x*1.44269504088896341 + half)
	r := x - float32(n)*0.693359375
	r += float32(n) * 2.12194440e-4
	p := float32(1.9875691500e-4)
	p = p*r + 1.3981999507e-3
	p = p*r + 8.3334519073e-3
	p = p*r + 4.1665795894e-2
	p = p*r + 1.6666665459e-1
	p = p*r + 5.0000001201e-1
	p = p*r + 1
	p = p*r + 1
	a := n >> 1
	return p * math.Float32frombits(uint32(a+127)<<23) * math.Float32frombits(uint32(n-a+127)<<23)
}

// sigmoid32 computes y = 1 / (1 + exp(-x)). y and x may be the same.
func sigmoid32(y, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		out, e := y[:n], e[:n]
		for i, v := range x[:n] {
			e[i] = -v
		}
		exps(e, e)
		for i, v := range e {
			out[i] = 1 / (1 + v)
		}
		x, y = x[n:], y[n:]
	}
}

// silu32 computes y = x / (1 + exp(-x)).
func silu32(y, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		in, out, e := x[:n], y[:n], e[:n]
		for i, v := range in {
			e[i] = -v
		}
		exps(e, e)
		for i, v := range in {
			out[i] = v / (1 + e[i])
		}
		x, y = x[n:], y[n:]
	}
}

// silu32Grad adds the gradient of silu32 to gx.
func silu32Grad(gx, gy, x, y []float32) {
	var p [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		sigmoid32(p[:n], x[:n])
		to, out := gx[:n], y[:n]
		for i, g := range gy[:n] {
			to[i] += g * (p[i] + out[i]*(1-p[i]))
		}
		gx, gy, x, y = gx[n:], gy[n:], x[n:], y[n:]
	}
}

// tanh32 computes the hyperbolic tangent. y and x may be the same.
func tanh32(y, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		for i, v := range x[:n] {
			e[i] = 2 * v
		}
		exps(e[:n], e[:n])
		out := y[:n]
		for i, v := range x[:n] {
			if v > -0.625 && v < 0.625 { // the difference below would lose digits
				z := v * v
				p := float32(-5.70498872745e-3)
				p = p*z + 2.06390887954e-2
				p = p*z - 5.37397155531e-2
				p = p*z + 1.33314422036e-1
				p = p*z - 3.33332819422e-1
				out[i] = v + v*z*p
				continue
			}
			out[i] = 1 - 2/(1+e[i])
		}
		x, y = x[n:], y[n:]
	}
}

// softmax32 is Softmax for one row.
func softmax32(y, x []float32) {
	// Four numbers at once do not have to wait for each other.
	tops := [4]float32{x[0], x[0], x[0], x[0]}
	rest := x
	for ; len(rest) >= 4; rest = rest[4:] {
		tops[0], tops[1], tops[2], tops[3] = max(tops[0], rest[0]), max(tops[1], rest[1]), max(tops[2], rest[2]), max(tops[3], rest[3])
	}
	for _, v := range rest {
		tops[0] = max(tops[0], v)
	}
	top := max(tops[0], tops[1], tops[2], tops[3])
	y = y[:len(x)]
	for i, v := range x {
		y[i] = v - top
	}
	exps(y, y)
	var a, b, c, d float64
	rest = y
	for ; len(rest) >= 4; rest = rest[4:] {
		a, b, c, d = a+float64(rest[0]), b+float64(rest[1]), c+float64(rest[2]), d+float64(rest[3])
	}
	for _, v := range rest {
		a += float64(v)
	}
	scale := float32(1 / (a + b + c + d))
	for i := range y {
		y[i] *= scale
	}
}

// sumExp32 returns the sum of exp(x - top).
func sumExp32(x []float32, top float32) (sum float64) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		for i, v := range x[:n] {
			e[i] = v - top
		}
		exps(e[:n], e[:n])
		sum += Sum(e[:n])
		x = x[n:]
	}
	return sum
}

// addExp adds scale·exp(x - shift) to y.
func addExp[T Float](y []T, scale float64, x []T, shift float64) {
	y32, ok := any(y).([]float32)
	if !ok {
		for i, v := range x {
			y[i] += T(scale * math.Exp(float64(v)-shift))
		}
		return
	}
	x32, _ := any(x).([]float32)
	var e [chunk]float32
	for len(x32) > 0 {
		n := min(len(x32), chunk)
		for i, v := range x32[:n] {
			e[i] = float32(float64(v) - shift)
		}
		exps(e[:n], e[:n])
		Axpy(float32(scale), e[:n], y32[:n])
		x32, y32 = x32[n:], y32[n:]
	}
}

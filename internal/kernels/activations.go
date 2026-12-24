package kernels

import "math"

// log1p32 computes log(1 + e) for e from 0 to 1. The polynomial approximates
// log(1 + e) / e, so that small results keep their digits.
func log1p32(e float32) float32 {
	p := float32(5.1261021401e-3)
	p = p*e - 2.9074064674e-2
	p = p*e + 7.7516086734e-2
	p = p*e - 1.3602247622e-1
	p = p*e + 1.9076880735e-1
	p = p*e - 2.4835398988e-1
	p = p*e + 3.3318121708e-1
	p = p*e - 4.9999444976e-1
	p = p*e + 9.9999996593e-1
	return e * p
}

// decays computes e = exp(-|x|), which never becomes too large.
func decays(e, x []float32) {
	e = e[:len(x)]
	for i, v := range x {
		e[i] = min(v, -v)
	}
	exps(e, e)
}

// softplus32 computes y = log(1 + exp(x)).
func softplus32(y, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		in, out := x[:n], y[:n]
		decays(e[:n], in)
		for i, v := range in {
			out[i] = max(v, 0) + log1p32(e[i])
		}
		x, y = x[n:], y[n:]
	}
}

// softplus32Grad adds the gradient of softplus32 to gx.
func softplus32Grad(gx, gy, x []float32) {
	var p [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		sigmoid32(p[:n], x[:n])
		to := gx[:n]
		for i, g := range gy[:n] {
			to[i] += g * p[i]
		}
		gx, gy, x = gx[n:], gy[n:], x[n:]
	}
}

// mishParts returns tanh(log(1 + exp(x))) and the sigmoid of x, where e is
// exp(-|x|). Nothing is subtracted, so no digits are lost.
func mishParts[T Float](x, e T) (tanh, sigmoid T) {
	if x > 0 {
		return (1 + 2*e) / (1 + 2*e + 2*e*e), 1 / (1 + e)
	}
	return e * (e + 2) / (e*(e+2) + 2), e / (1 + e)
}

// mish32 computes y = x·tanh(log(1 + exp(x))).
func mish32(y, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		in, out := x[:n], y[:n]
		decays(e[:n], in)
		for i, v := range in {
			t, _ := mishParts(v, e[i])
			out[i] = v * t
		}
		x, y = x[n:], y[n:]
	}
}

// mish32Grad adds the gradient of mish32 to gx.
func mish32Grad(gx, gy, x []float32) {
	var e [chunk]float32
	for len(x) > 0 {
		n := min(len(x), chunk)
		in, to := x[:n], gx[:n]
		decays(e[:n], in)
		for i, g := range gy[:n] {
			t, s := mishParts(in[i], e[i])
			to[i] += g * (t + in[i]*(1-t*t)*s)
		}
		gx, gy, x = gx[n:], gy[n:], x[n:]
	}
}

func softplus[T Float](x T) T {
	v := float64(x)
	return T(max(v, 0) + math.Log1p(math.Exp(-math.Abs(v))))
}

// PReLU computes y = x for positive values and slope·x for others. Every slope
// belongs to size neighboring values, and the slopes repeat.
func PReLU[T Float](y, x, slope []T, size int) {
	for i := 0; i < len(x); i += size {
		LeakyReLU(y[i:i+size], x[i:i+size], slope[i/size%len(slope)])
	}
}

// PReLUGrad adds the gradients of PReLU to gx and gs, either may be nil.
func PReLUGrad[T Float](gx, gs, gy, x, slope []T, size int) {
	for i := 0; i < len(x); i += size {
		k, in, g := i/size%len(slope), x[i:i+size], gy[i:i+size]
		if gx != nil {
			LeakyReLUGrad(gx[i:i+size], g, in, slope[k])
		}
		if gs != nil {
			var sum float64
			for j, v := range in {
				sum += float64(min(v, 0) * g[j])
			}
			gs[k] += T(sum)
		}
	}
}

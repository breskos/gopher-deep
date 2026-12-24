package kernels

import "math"

// The binary functions take a second input that may be shorter: b is repeated
// until it covers a. len(b) must divide len(a). This is how a bias is added to
// every sample of a batch, and how a scalar is applied to all values.

// Add computes y = a + b.
func Add[T Float](y, a, b []T) {
	for o := 0; o < len(a); o += len(b) {
		for i, v := range b {
			y[o+i] = a[o+i] + v
		}
	}
}

// AddGrad adds the gradients of Add; sign is -1 for a - b.
func AddGrad[T Float](ga, gb, gy []T, sign T) {
	if ga != nil {
		Axpy(1, gy, ga)
	}
	if gb != nil {
		for o := 0; o < len(gy); o += len(gb) {
			Axpy(sign, gy[o:o+len(gb)], gb)
		}
	}
}

// Sub computes y = a - b.
func Sub[T Float](y, a, b []T) {
	for o := 0; o < len(a); o += len(b) {
		for i, v := range b {
			y[o+i] = a[o+i] - v
		}
	}
}

// Mul computes y = a · b element by element.
func Mul[T Float](y, a, b []T) {
	for o := 0; o < len(a); o += len(b) {
		for i, v := range b {
			y[o+i] = a[o+i] * v
		}
	}
}

// MulGrad adds the gradients of Mul.
func MulGrad[T Float](ga, gb, gy, a, b []T) {
	for o := 0; o < len(gy); o += len(b) {
		for i, v := range b {
			if ga != nil {
				ga[o+i] += gy[o+i] * v
			}
			if gb != nil {
				gb[i] += gy[o+i] * a[o+i]
			}
		}
	}
}

// Div computes y = a / b element by element.
func Div[T Float](y, a, b []T) {
	for o := 0; o < len(a); o += len(b) {
		for i, v := range b {
			y[o+i] = a[o+i] / v
		}
	}
}

// DivGrad adds the gradients of Div; y is its result.
func DivGrad[T Float](ga, gb, gy, y, b []T) {
	for o := 0; o < len(gy); o += len(b) {
		for i, v := range b {
			g := gy[o+i] / v
			if ga != nil {
				ga[o+i] += g
			}
			if gb != nil {
				gb[i] -= g * y[o+i]
			}
		}
	}
}

// Func is a function that is applied to every value. Its gradient is computed
// from the input x and the output y.
type Func int

// The functions of Apply.
const (
	ReLU Func = iota
	Sigmoid
	Tanh
	Exp
	Log
	Sqrt
	GELU
	SiLU
	Abs
	Erf
	Softplus
	Mish
	HardSwish
)

// Work returns the approximate cost of f in multiply-adds.
func (f Func) Work() int {
	if f == ReLU || f == Sqrt || f == Abs || f == HardSwish {
		return 1
	}
	if f.fast() != nil {
		return 6
	}
	return 30
}

// fast returns the variant for float32, if there is one.
func (f Func) fast() func(y, x []float32) {
	switch f {
	case Exp:
		return exps
	case Sigmoid:
		return sigmoid32
	case Tanh:
		return tanh32
	case SiLU:
		return silu32
	case GELU:
		return gelu32
	case Erf:
		return erf32
	case Softplus:
		return softplus32
	case Mish:
		return mish32
	}
	return nil
}

// Apply computes y = f(x).
func Apply[T Float](f Func, y, x []T) {
	y = y[:len(x)]
	if fast := f.fast(); fast != nil {
		if y, ok := any(y).([]float32); ok {
			fast(y, any(x).([]float32))
			return
		}
	}
	switch f {
	case ReLU:
		for i, v := range x {
			y[i] = max(v, 0)
		}
	case Sigmoid:
		for i, v := range x {
			y[i] = T(1 / (1 + math.Exp(-float64(v))))
		}
	case Tanh:
		for i, v := range x {
			y[i] = T(math.Tanh(float64(v)))
		}
	case Exp:
		for i, v := range x {
			y[i] = T(math.Exp(float64(v)))
		}
	case Log:
		for i, v := range x {
			y[i] = T(math.Log(float64(v)))
		}
	case Sqrt:
		for i, v := range x {
			y[i] = T(math.Sqrt(float64(v)))
		}
	case GELU:
		for i, v := range x {
			y[i] = T(float64(v) * normal(float64(v)))
		}
	case SiLU:
		for i, v := range x {
			y[i] = v * T(1/(1+math.Exp(-float64(v))))
		}
	case Abs:
		for i, v := range x {
			y[i] = max(v, -v)
		}
	case Erf:
		for i, v := range x {
			y[i] = T(math.Erf(float64(v)))
		}
	case Softplus:
		for i, v := range x {
			y[i] = softplus(v)
		}
	case Mish:
		for i, v := range x {
			t, _ := mishParts(v, T(math.Exp(-math.Abs(float64(v)))))
			y[i] = v * t
		}
	case HardSwish:
		for i, v := range x {
			y[i] = v * ((min(max(v, -3), 3) + 3) / 6)
		}
	}
}

// ApplyGrad adds the gradient of Apply to gx.
func ApplyGrad[T Float](f Func, gx, gy, x, y []T) {
	gx, x, y = gx[:len(gy)], x[:len(gy)], y[:len(gy)]
	switch f {
	case ReLU:
		if gx, ok := any(gx).([]float32); ok {
			reluGrad(gx, any(gy).([]float32), any(x).([]float32))
			return
		}
		for i, g := range gy {
			if x[i] > 0 {
				gx[i] += g
			}
		}
	case Sigmoid:
		for i, g := range gy {
			gx[i] += g * y[i] * (1 - y[i])
		}
	case Tanh:
		for i, g := range gy {
			gx[i] += g * (1 - y[i]*y[i])
		}
	case Exp:
		for i, g := range gy {
			gx[i] += g * y[i]
		}
	case Log:
		for i, g := range gy {
			gx[i] += g / x[i]
		}
	case Sqrt:
		for i, g := range gy {
			gx[i] += g / (2 * y[i])
		}
	case GELU:
		if gx, ok := any(gx).([]float32); ok {
			gelu32Grad(gx, any(gy).([]float32), any(x).([]float32))
			return
		}
		for i, g := range gy {
			v := float64(x[i])
			gx[i] += g * T(normal(v)+v*density(v))
		}
	case SiLU:
		if gx, ok := any(gx).([]float32); ok {
			silu32Grad(gx, any(gy).([]float32), any(x).([]float32), any(y).([]float32))
			return
		}
		for i, g := range gy {
			p := 1 / (1 + math.Exp(-float64(x[i])))
			gx[i] += g * T(p+float64(x[i])*p*(1-p))
		}
	case Erf:
		for i, g := range gy {
			gx[i] += g * T(2/math.Sqrt(math.Pi)*math.Exp(-float64(x[i])*float64(x[i])))
		}
	case Abs:
		for i, g := range gy {
			switch {
			case x[i] > 0:
				gx[i] += g
			case x[i] < 0:
				gx[i] -= g
			}
		}
	case Softplus:
		if gx, ok := any(gx).([]float32); ok {
			softplus32Grad(gx, any(gy).([]float32), any(x).([]float32))
			return
		}
		for i, g := range gy {
			gx[i] += g * T(1/(1+math.Exp(-float64(x[i]))))
		}
	case Mish:
		if gx, ok := any(gx).([]float32); ok {
			mish32Grad(gx, any(gy).([]float32), any(x).([]float32))
			return
		}
		for i, g := range gy {
			t, s := mishParts(x[i], T(math.Exp(-math.Abs(float64(x[i])))))
			gx[i] += g * (t + x[i]*(1-t*t)*s)
		}
	case HardSwish:
		for i, g := range gy {
			switch v := x[i]; {
			case v >= 3:
				gx[i] += g
			case v > -3:
				gx[i] += g * (2*v + 3) / 6
			}
		}
	}
}

// LeakyReLU computes y = x for positive values and slope·x for others.
func LeakyReLU[T Float](y, x []T, slope T) {
	for i, v := range x {
		y[i] = max(v, 0) + slope*min(v, 0)
	}
}

// LeakyReLUGrad adds the gradient of LeakyReLU to gx.
func LeakyReLUGrad[T Float](gx, gy, x []T, slope T) {
	for i, g := range gy {
		if x[i] <= 0 {
			g *= slope
		}
		gx[i] += g
	}
}

// normal returns the probability that a normally distributed value is at most
// x.
func normal(x float64) float64 { return 0.5 * math.Erfc(-x/math.Sqrt2) }

// Sum returns the sum of x, accumulated in float64.
func Sum[T Float](x []T) float64 {
	var s float64
	for _, v := range x {
		s += float64(v)
	}
	return s
}

// reluGrad adds the gradients for which x is positive. Signs of x follow no
// pattern, so a processor would often guess a branch wrong; a mask has none.
func reluGrad(gx, gy, x []float32) {
	gx, x = gx[:len(gy)], x[:len(gy)]
	for i, g := range gy {
		b := int32(math.Float32bits(x[i]))
		mask := uint32((-b &^ b) >> 31) // all ones if x is above zero
		gx[i] += math.Float32frombits(math.Float32bits(g) & mask)
	}
}

package kernels

import (
	"math"
	"math/bits"
	"math/cmplx"
	"sync"
)

// fftPlan holds what transforms of one length need: the roots of unity of a power of two,
// and for other lengths the chirp of Bluestein's method, which turns them into a convolution
// of a power of two.
type fftPlan struct {
	n     int
	turns []complex128 // e^(-2πik/m) for k < m/2, m the power of two used
	m     int
	chirp []complex128 // e^(-πik²/n), for k < n, if n is no power of two
	kern  []complex128 // the transform of the conjugated chirp, of length m
}

var fftPlans sync.Map // int → *fftPlan

// planFFT returns the plan for length n.
func planFFT(n int) *fftPlan {
	if p, ok := fftPlans.Load(n); ok {
		return p.(*fftPlan)
	}
	p := &fftPlan{n: n, m: n}
	if n&(n-1) != 0 {
		p.m = 1 << bits.Len(uint(2*n-2))
	}
	p.turns = make([]complex128, max(p.m/2, 1))
	for k := range p.turns {
		p.turns[k] = cmplx.Rect(1, -2*math.Pi*float64(k)/float64(p.m))
	}
	if p.m != n {
		p.chirp = make([]complex128, n)
		for k := range n {
			// k² modulo 2n keeps the angle exact for large k.
			p.chirp[k] = cmplx.Rect(1, -math.Pi*float64(k*k%(2*n))/float64(n))
		}
		p.kern = make([]complex128, p.m)
		p.kern[0] = 1
		for k := 1; k < n; k++ {
			p.kern[k] = cmplx.Conj(p.chirp[k])
			p.kern[p.m-k] = p.kern[k]
		}
		radix2(p.kern, p.turns)
	}
	actual, _ := fftPlans.LoadOrStore(n, p)
	return actual.(*fftPlan)
}

// radix2 computes Σ x_k e^(-2πijk/m) in place for a power of two m.
func radix2(x, turns []complex128) {
	n := len(x)
	if n < 2 {
		return
	}
	shift := 64 - bits.Len(uint(n-1))
	for i := range x {
		if j := int(bits.Reverse64(uint64(i)) >> shift); j > i {
			x[i], x[j] = x[j], x[i]
		}
	}
	for half := 1; half < n; half *= 2 {
		every := n / (2 * half)
		for o := 0; o < n; o += 2 * half {
			a, b := x[o:o+half], x[o+half:o+2*half]
			for k := range a {
				t := b[k] * turns[k*every]
				a[k], b[k] = a[k]+t, a[k]-t
			}
		}
	}
}

// transform computes Σ x_k e^(-2πijk/n) in place; work holds the plan's m values.
func (p *fftPlan) transform(x, work []complex128) {
	if p.chirp == nil {
		radix2(x, p.turns)
		return
	}
	// jk = (j² + k² - (j-k)²)/2 makes the transform a convolution with the chirp.
	clear(work)
	for k, v := range x {
		work[k] = v * p.chirp[k]
	}
	radix2(work, p.turns)
	for i := range work {
		work[i] *= p.kern[i]
	}
	// The inverse transform by conjugation, without the factor 1/m until the end.
	for i := range work {
		work[i] = cmplx.Conj(work[i])
	}
	radix2(work, p.turns)
	scale := 1 / float64(p.m)
	for k := range x {
		x[k] = cmplx.Conj(work[k]) * complex(scale, 0) * p.chirp[k]
	}
}

// FFTScratch returns the number of complex128 values that FFT needs for length n.
func FFTScratch(n int) int { return n + planFFT(n).m }

// FFT computes y_j = scale · Σ_k x_k e^(sign·2πijk/n) for every row of n values, with sign
// -1 (the transform) or +1 (the inverse direction, which is the inverse transform when scale
// is 1/n). re and im hold the parts; im may be nil for real input, and dim may be nil if only
// the real part of the result is needed. The sums run with float64.
func FFT(re, im, dre, dim []float32, n, sign int, scale float64, scratch []complex128) {
	p := planFFT(n)
	x, work := scratch[:n], scratch[n:n+p.m]
	for o := 0; o < len(re); o += n {
		for k := range n {
			v := complex(float64(re[o+k]), 0)
			if im != nil {
				v = complex(real(v), float64(im[o+k]))
			}
			if sign > 0 {
				v = cmplx.Conj(v)
			}
			x[k] = v
		}
		p.transform(x, work)
		for k, v := range x {
			if sign > 0 {
				v = cmplx.Conj(v)
			}
			dre[o+k] = float32(real(v) * scale)
			if dim != nil {
				dim[o+k] = float32(imag(v) * scale)
			}
		}
	}
}

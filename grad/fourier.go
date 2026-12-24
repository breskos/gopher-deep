package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Complex is a complex value on the tape: its real and its imaginary part, two values of the
// same shape. The operations below derive both parts, so a loss may depend on complex values
// like on any other. Re and Im can also be used on their own with all other operations.
type Complex struct{ Re, Im *Var }

// complexOK checks the parts of a complex value.
func (t *Tape) complexOK(op string, xs ...Complex) bool {
	for _, x := range xs {
		if !t.ready(op, x.Re, x.Im) {
			return false
		}
		if !slices.Equal(x.Re.shape, x.Im.shape) {
			t.fail(op, ErrShape, "real part %v and imaginary part %v", x.Re.shape, x.Im.shape)
			return false
		}
	}
	return true
}

// pair records the second result of an operation with two, whose step is that of the first.
// Grad then knows that it cannot derive it.
func (t *Tape) pair(im *Var) {
	if im.grad != nil {
		t.record(im, func() {})
	}
}

// lastAxis returns the length of the last dimension, or fails.
func (t *Tape) lastAxis(op string, x *Var) (int, bool) {
	if len(x.shape) == 0 || x.shape[len(x.shape)-1] == 0 {
		t.fail(op, ErrShape, "%v has no last dimension to transform", x.shape)
		return 0, false
	}
	return x.shape[len(x.shape)-1], true
}

// fft is FFT and IFFT, with the sign of the exponent and the factor of the result.
func (t *Tape) fft(op string, x Complex, sign int, scale float64) Complex {
	if !t.complexOK(op, x) {
		return Complex{t.failed(), t.failed()}
	}
	n, ok := t.lastAxis(op, x.Re)
	if !ok {
		return Complex{t.failed(), t.failed()}
	}
	re, im := t.result(x.Re.shape, x.Re, x.Im), t.result(x.Re.shape, x.Re, x.Im)
	scratch := make([]complex128, kernels.FFTScratch(n))
	kernels.FFT(x.Re.data, x.Im.data, re.data, im.data, n, sign, scale, scratch)
	if re.grad == nil {
		return Complex{re, im}
	}
	t.record(re, func() {
		// The transform is linear: its gradient is its conjugate transpose, the same sum with
		// the other sign.
		gre, gim := make([]float32, len(re.data)), make([]float32, len(re.data))
		kernels.FFT(re.grad, im.grad, gre, gim, n, -sign, scale, scratch)
		if x.Re.grad != nil {
			kernels.Axpy(1, gre, x.Re.grad)
		}
		if x.Im.grad != nil {
			kernels.Axpy(1, gim, x.Im.grad)
		}
	})
	// Recorded after re, so that its gradient is ready when the step of re runs.
	t.pair(im)
	return Complex{re, im}
}

// FFT returns the discrete Fourier transform of x along its last dimension of n values:
// y_j = Σ_k x_k·e^(-2πijk/n). It is fast for every n, fastest for powers of two, and
// computes with float64 inside.
func (t *Tape) FFT(x Complex) Complex { return t.fft("FFT", x, -1, 1) }

// IFFT is the inverse of FFT: x_k = (1/n)·Σ_j y_j·e^(2πijk/n).
func (t *Tape) IFFT(x Complex) Complex {
	if !t.complexOK("IFFT", x) {
		return Complex{t.failed(), t.failed()}
	}
	n, ok := t.lastAxis("IFFT", x.Re)
	if !ok {
		return Complex{t.failed(), t.failed()}
	}
	return t.fft("IFFT", x, 1, 1/float64(n))
}

// RFFT is FFT of a real x, whose transform is symmetric: it returns only the n/2+1 values of
// the frequencies 0 to n/2 along the last dimension. Value k belongs to k periods over the n
// values.
func (t *Tape) RFFT(x *Var) Complex {
	if !t.ready("RFFT", x) {
		return Complex{t.failed(), t.failed()}
	}
	n, ok := t.lastAxis("RFFT", x)
	if !ok {
		return Complex{t.failed(), t.failed()}
	}
	half := n/2 + 1
	shape := slices.Clone(x.shape)
	shape[len(shape)-1] = half
	re, im := t.result(shape, x), t.result(shape, x)
	rows := len(x.data) / n
	scratch := make([]complex128, kernels.FFTScratch(n))
	fre, fim := make([]float32, n), make([]float32, n)
	for r := range rows {
		kernels.FFT(x.data[r*n:(r+1)*n], nil, fre, fim, n, -1, 1, scratch)
		copy(re.data[r*half:(r+1)*half], fre)
		copy(im.data[r*half:(r+1)*half], fim)
	}
	if re.grad == nil {
		return Complex{re, im}
	}
	t.record(re, func() {
		// The kept frequencies, the others zero, summed with the other sign.
		gre, gim := make([]float32, n), make([]float32, n)
		g := make([]float32, n)
		for r := range rows {
			clear(gre)
			clear(gim)
			copy(gre, re.grad[r*half:(r+1)*half])
			copy(gim, im.grad[r*half:(r+1)*half])
			kernels.FFT(gre, gim, g, nil, n, 1, 1, scratch)
			kernels.Axpy(1, g, x.grad[r*n:(r+1)*n])
		}
	})
	// Recorded after re, so that its gradient is ready when the step of re runs.
	t.pair(im)
	return Complex{re, im}
}

// IRFFT is the inverse of RFFT: it returns n real values along the last dimension from the
// n/2+1 values of x. The imaginary parts of frequency 0 and, for an even n, of n/2 are
// ignored, since a real signal has none.
func (t *Tape) IRFFT(x Complex, n int) *Var {
	if !t.complexOK("IRFFT", x) {
		return t.failed()
	}
	half, ok := t.lastAxis("IRFFT", x.Re)
	if !ok {
		return t.failed()
	}
	if n < 1 || half != n/2+1 {
		return t.fail("IRFFT", ErrShape, "%d values do not give %d, which need %d", half, n, n/2+1)
	}
	shape := slices.Clone(x.Re.shape)
	shape[len(shape)-1] = n
	y := t.result(shape, x.Re, x.Im)
	rows := len(x.Re.data) / half
	scratch := make([]complex128, kernels.FFTScratch(n))
	fre, fim := make([]float32, n), make([]float32, n)
	// spectrum fills fre and fim with all n frequencies of row r, the upper ones conjugated.
	spectrum := func(r int) {
		re, im := x.Re.data[r*half:(r+1)*half], x.Im.data[r*half:(r+1)*half]
		for k := range n {
			switch {
			case k < half:
				fre[k], fim[k] = re[k], im[k]
			default:
				fre[k], fim[k] = re[n-k], -im[n-k]
			}
		}
		fim[0] = 0
		if n%2 == 0 {
			fim[n/2] = 0
		}
	}
	for r := range rows {
		spectrum(r)
		kernels.FFT(fre, fim, y.data[r*n:(r+1)*n], nil, n, 1, 1/float64(n), scratch)
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for r := range rows {
			kernels.FFT(y.grad[r*n:(r+1)*n], nil, fre, fim, n, -1, 1/float64(n), scratch)
			for k := range half {
				// Frequencies between 0 and n/2 stand for themselves and their mirror image.
				w := float32(2)
				if k == 0 || 2*k == n {
					w, fim[k] = 1, 0
				}
				if x.Re.grad != nil {
					x.Re.grad[r*half+k] += w * fre[k]
				}
				if x.Im.grad != nil {
					x.Im.grad[r*half+k] += w * fim[k]
				}
			}
		}
	})
}

// CMul returns a·b of complex values, element by element.
func (t *Tape) CMul(a, b Complex) Complex {
	if !t.complexOK("CMul", a, b) {
		return Complex{t.failed(), t.failed()}
	}
	return Complex{
		t.Sub(t.Mul(a.Re, b.Re), t.Mul(a.Im, b.Im)),
		t.Add(t.Mul(a.Re, b.Im), t.Mul(a.Im, b.Re)),
	}
}

// Conj returns the complex conjugate of x: the imaginary part with the other sign.
func (t *Tape) Conj(x Complex) Complex {
	if !t.complexOK("Conj", x) {
		return Complex{t.failed(), t.failed()}
	}
	return Complex{x.Re, t.Scale(x.Im, -1)}
}

// Magnitude returns |x| = sqrt(re² + im²) of every complex value. Its gradient at zero is
// zero.
func (t *Tape) Magnitude(x Complex) *Var {
	if !t.complexOK("Magnitude", x) {
		return t.failed()
	}
	y := t.result(x.Re.shape, x.Re, x.Im)
	for i, re := range x.Re.data {
		y.data[i] = float32(math.Hypot(float64(re), float64(x.Im.data[i])))
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i, g := range y.grad {
			if y.data[i] == 0 {
				continue
			}
			if x.Re.grad != nil {
				x.Re.grad[i] += g * x.Re.data[i] / y.data[i]
			}
			if x.Im.grad != nil {
				x.Im.grad[i] += g * x.Im.data[i] / y.data[i]
			}
		}
	})
}

// Power returns |x|² = re² + im² of every complex value, the power of a frequency.
func (t *Tape) Power(x Complex) *Var {
	if !t.complexOK("Power", x) {
		return t.failed()
	}
	return t.Add(t.Mul(x.Re, x.Re), t.Mul(x.Im, x.Im))
}

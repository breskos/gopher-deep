package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestFourierGradients(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 9))
	p := func(shape ...int) *Param { return param(t, rng, shape...) }
	type vars = []*Var
	// Both parts of a complex result go into one value, with different weights.
	both := func(tp *Tape, c Complex) *Var { return tp.Add(c.Re, tp.Scale(c.Im, 0.7)) }
	for _, n := range []int{4, 5, 8, 6} {
		checkOp(t, "FFT", func(tp *Tape, v vars) *Var { return both(tp, tp.FFT(Complex{v[0], v[1]})) }, p(2, n), p(2, n))
		checkOp(t, "IFFT", func(tp *Tape, v vars) *Var { return both(tp, tp.IFFT(Complex{v[0], v[1]})) }, p(2, n), p(2, n))
		checkOp(t, "RFFT", func(tp *Tape, v vars) *Var { return both(tp, tp.RFFT(v[0])) }, p(3, n))
		checkOp(t, "IRFFT", func(tp *Tape, v vars) *Var { return tp.IRFFT(Complex{v[0], v[1]}, n) }, p(2, n/2+1), p(2, n/2+1))
	}
	checkOp(t, "CMul", func(tp *Tape, v vars) *Var { return both(tp, tp.CMul(Complex{v[0], v[1]}, Complex{v[2], v[3]})) }, p(5), p(5), p(5), p(5))
	checkOp(t, "Conj", func(tp *Tape, v vars) *Var { return both(tp, tp.Conj(Complex{v[0], v[1]})) }, p(5), p(5))
	checkOp(t, "Magnitude", func(tp *Tape, v vars) *Var { return tp.Magnitude(Complex{v[0], v[1]}) }, p(5), p(5))
	checkOp(t, "Power", func(tp *Tape, v vars) *Var { return tp.Power(Complex{v[0], v[1]}) }, p(5), p(5))
	// Only one part needs a gradient.
	checkOp(t, "FFT of a real part", func(tp *Tape, v vars) *Var {
		return both(tp, tp.FFT(Complex{v[0], tp.Const(tensorOf(6))}))
	}, p(6))
	checkOp(t, "IRFFT of a real part", func(tp *Tape, v vars) *Var {
		return tp.IRFFT(Complex{v[0], tp.Const(tensorOf(4))}, 6)
	}, p(4))
}

func TestFourierValues(t *testing.T) {
	const n = 16
	x := tensorOf(2, n)
	for i := range n {
		x.Data()[i] = float32(math.Cos(2 * math.Pi * 3 * float64(i) / n))
		x.Data()[n+i] = float32(i)
	}
	tp := NewTape(NoGrad())
	c := tp.RFFT(tp.Const(x))
	if !slices.Equal(c.Re.Shape(), []int{2, n/2 + 1}) {
		t.Fatalf("shape %v", c.Re.Shape())
	}
	// A cosine of 3 periods has its whole power at frequency 3: n/2 there.
	mag := tp.Magnitude(c).Data()
	for k := range n/2 + 1 {
		want := 0.0
		if k == 3 {
			want = n / 2
		}
		if math.Abs(float64(mag[k])-want) > 1e-4 {
			t.Errorf("frequency %d: %v, want %v", k, mag[k], want)
		}
	}
	// Back again, and FFT then IFFT.
	back := tp.IRFFT(c, n).Data()
	for i, v := range x.Data() {
		if math.Abs(float64(back[i]-v)) > 1e-4 {
			t.Fatalf("value %d: %v, want %v", i, back[i], v)
		}
	}
	z := tp.Const(tensorOf(2, n))
	full := tp.IFFT(tp.FFT(Complex{tp.Const(x), z}))
	for i, v := range x.Data() {
		if math.Abs(float64(full.Re.Data()[i]-v)) > 1e-4 || math.Abs(float64(full.Im.Data()[i])) > 1e-4 {
			t.Fatalf("value %d: %v %v, want %v", i, full.Re.Data()[i], full.Im.Data()[i], v)
		}
	}
	if got := tp.Power(Complex{tp.Const(tensorFrom(3)), tp.Const(tensorFrom(4))}).Item(); got != 25 {
		t.Errorf("Power = %v", got)
	}
	if got := tp.Magnitude(Complex{tp.Const(tensorFrom(3)), tp.Const(tensorFrom(4))}).Item(); got != 5 {
		t.Errorf("Magnitude = %v", got)
	}
	// The gradient of the magnitude at zero is zero.
	q := NewParam("q", tensorFrom(0))
	g := NewTape()
	if err := g.Backward(g.Sum(g.Magnitude(Complex{g.Param(q), g.Const(tensorFrom(0))}))); err != nil || q.Grad.Data()[0] != 0 {
		t.Errorf("gradient at zero %v, %v", q.Grad.Data(), err)
	}
}

func TestFourierErrors(t *testing.T) {
	a, b := tensorOf(2, 4), tensorOf(2, 3)
	for name, f := range map[string]func(tp *Tape) *Var{
		"parts":      func(tp *Tape) *Var { return tp.FFT(Complex{tp.Const(a), tp.Const(b)}).Re },
		"IFFT parts": func(tp *Tape) *Var { return tp.IFFT(Complex{tp.Const(a), tp.Const(b)}).Re },
		"CMul": func(tp *Tape) *Var {
			return tp.CMul(Complex{tp.Const(a), tp.Const(a)}, Complex{tp.Const(a), tp.Const(b)}).Re
		},
		"Conj":          func(tp *Tape) *Var { return tp.Conj(Complex{tp.Const(a), tp.Const(b)}).Re },
		"Magnitude":     func(tp *Tape) *Var { return tp.Magnitude(Complex{tp.Const(a), tp.Const(b)}) },
		"Power":         func(tp *Tape) *Var { return tp.Power(Complex{tp.Const(a), tp.Const(b)}) },
		"IRFFT parts":   func(tp *Tape) *Var { return tp.IRFFT(Complex{tp.Const(a), tp.Const(b)}, 6) },
		"IRFFT length":  func(tp *Tape) *Var { return tp.IRFFT(Complex{tp.Const(a), tp.Const(a)}, 4) },
		"IRFFT zero":    func(tp *Tape) *Var { return tp.IRFFT(Complex{tp.Const(a), tp.Const(a)}, 0) },
		"scalar":        func(tp *Tape) *Var { return tp.RFFT(tp.Const(scalar())).Re },
		"FFT scalar":    func(tp *Tape) *Var { s := tp.Const(scalar()); return tp.FFT(Complex{s, s}).Re },
		"IFFT scalar":   func(tp *Tape) *Var { s := tp.Const(scalar()); return tp.IFFT(Complex{s, s}).Re },
		"IRFFT scalar":  func(tp *Tape) *Var { s := tp.Const(scalar()); return tp.IRFFT(Complex{s, s}, 1) },
		"RFFT nil":      func(tp *Tape) *Var { return tp.RFFT(nil).Re },
		"failed before": func(tp *Tape) *Var { tp.Reshape(tp.Const(a), 5); return tp.RFFT(tp.Const(a)).Re },
	} {
		tp := NewTape()
		f(tp)
		if !errors.Is(tp.Err(), ErrShape) && !errors.Is(tp.Err(), ErrVar) {
			t.Errorf("%s: %v", name, tp.Err())
		}
	}
	// Grad cannot derive through a transform.
	q := NewParam("q", tensorOf(4))
	tp := NewTape()
	c := tp.RFFT(tp.Param(q))
	tp.Grad(tp.Sum(tp.Add(tp.Sum(c.Re), tp.Sum(c.Im))), tp.Param(q))
	if !errors.Is(tp.Err(), ErrValue) {
		t.Errorf("Grad through RFFT: %v", tp.Err())
	}
}

func tensorFrom(v float32) *tensor.Tensor {
	x, _ := tensor.FromSlice([]float32{v}, 1)
	return x
}

func scalar() *tensor.Tensor {
	x, _ := tensor.New()
	return x
}

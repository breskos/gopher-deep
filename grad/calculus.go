package grad

import (
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/tensor"
)

// Along returns how y changes when x moves by dx: the Jacobian matrix of y by x times dx,
// a value of the shape of y, known as a derivative forward or a Jacobian-vector product. dx
// has the shape of x; x must be a parameter or tracked before it was used, as for Grad. It
// is computed with two passes of Grad, so it knows the same operations, and the result can
// be derived again.
func (t *Tape) Along(y, x, dx *Var) *Var {
	if !t.ready("Along", y, x, dx) {
		return t.failed()
	}
	if !slices.Equal(x.shape, dx.shape) {
		return t.fail("Along", ErrShape, "x %v and dx %v", x.shape, dx.shape)
	}
	// u·y is linear in u; its gradient by x is Jᵀu, whose gradient by u along dx is J·dx.
	u := t.Const(t.zeros(y.shape))
	t.Track(u)
	gx := t.Grad(t.Sum(t.Mul(y, u)), x)[0]
	return t.Grad(t.Sum(t.Mul(gx, dx)), u)[0]
}

// zeros returns a tensor of zeros.
func (t *Tape) zeros(shape []int) *tensor.Tensor {
	x, err := tensor.New(shape...)
	if err != nil {
		t.fail("Along", ErrShape, "%v", err)
		x, _ = tensor.New(1)
	}
	return x
}

// Jacobian returns the matrix of the derivatives of f(x) by x at x: row i holds the
// derivatives of value i of the result by every value of x, so its shape is [len(f(x)),
// len(x)]. f may use every operation that Grad knows. It derives row by row or column by
// column, whichever is shorter.
func Jacobian(f func(t *Tape, x *Var) *Var, x *tensor.Tensor) (*tensor.Tensor, error) {
	if f == nil || x == nil {
		return nil, fmt.Errorf("grad: Jacobian: %w: nil function or value", ErrValue)
	}
	t := NewTape()
	xv := t.Const(x)
	t.Track(xv)
	y := f(t, xv)
	if t.err == nil && y == nil {
		t.fail("Jacobian", ErrVar, "f returned nil")
	}
	if t.err != nil {
		return nil, t.err
	}
	m, n := len(y.data), len(xv.data)
	j, err := tensor.New(m, n)
	if err != nil {
		return nil, err
	}
	if y.grad == nil { // y does not depend on x
		return j, nil
	}
	// Every row or column forgets the steps of the one before.
	steps, backs := len(t.steps), len(t.back)
	rewind := func() { t.steps, t.back = t.steps[:steps], t.back[:backs] }
	if m <= n {
		e := t.Const(t.zeros(y.shape))
		for i := range m {
			e.data[i] = 1
			g := t.Grad(t.Sum(t.Mul(y, e)), xv)[0]
			e.data[i] = 0
			if t.err != nil {
				return nil, t.err
			}
			copy(j.Data()[i*n:(i+1)*n], g.data)
			rewind()
		}
		return j, nil
	}
	dx := t.Const(t.zeros(xv.shape))
	for k := range n {
		dx.data[k] = 1
		col := t.Along(y, xv, dx)
		dx.data[k] = 0
		if t.err != nil {
			return nil, t.err
		}
		for i, v := range col.data {
			j.Data()[i*n+k] = v
		}
		rewind()
	}
	return j, nil
}

// Hessian returns the matrix of the second derivatives of f(x), a single value, by x at x:
// [len(x), len(x)], symmetric up to rounding. It tells how the slope changes in every
// direction, for example to find the curvature of a loss.
func Hessian(f func(t *Tape, x *Var) *Var, x *tensor.Tensor) (*tensor.Tensor, error) {
	if f == nil || x == nil {
		return nil, fmt.Errorf("grad: Hessian: %w: nil function or value", ErrValue)
	}
	return Jacobian(func(t *Tape, x *Var) *Var {
		y := f(t, x)
		if t.err == nil && y == nil {
			return t.fail("Hessian", ErrVar, "f returned nil")
		}
		return t.Grad(y, x)[0]
	}, x)
}

// PerSample returns the gradient of the loss of every sample by every parameter: grads[i][j]
// belongs to sample i and parameter j and has its shape. loss computes the loss of sample i,
// a single value, on a tape of its own with the given options, as for Backward, so it may use
// every operation. The gradients that the parameters had before stay as they were.
//
// Per-sample gradients show which samples pull a network where, and they are what private
// training needs, which limits the gradient of every sample before it adds them.
func PerSample(params []*Param, samples int, loss func(t *Tape, i int) *Var, opts ...Option) ([][]*tensor.Tensor, error) {
	if loss == nil || samples < 0 {
		return nil, fmt.Errorf("grad: PerSample: %w: nil loss or %d samples", ErrValue, samples)
	}
	for j, p := range params {
		if p == nil || p.Value == nil {
			return nil, fmt.Errorf("grad: PerSample: %w: parameter %d is nil", ErrValue, j)
		}
	}
	// Keep the gradients that are there, and give them back at the end.
	kept := make([]*tensor.Tensor, len(params))
	for j, p := range params {
		if p.Grad != nil {
			kept[j] = p.Grad.Clone()
		}
	}
	defer func() {
		for j, p := range params {
			if kept[j] != nil {
				copy(p.Grad.Data(), kept[j].Data())
			} else if p.Grad != nil {
				p.ZeroGrad()
			}
		}
	}()
	grads := make([][]*tensor.Tensor, samples)
	for i := range samples {
		for _, p := range params {
			p.ZeroGrad()
		}
		t := NewTape(opts...)
		y := loss(t, i)
		if t.err == nil && y == nil {
			return nil, fmt.Errorf("grad: PerSample: %w: the loss of sample %d is nil", ErrVar, i)
		}
		if err := t.Backward(y); err != nil {
			return nil, fmt.Errorf("sample %d: %w", i, err)
		}
		grads[i] = make([]*tensor.Tensor, len(params))
		for j, p := range params {
			if p.Grad == nil { // frozen, or never on a tape
				grads[i][j], _ = tensor.New(p.Value.Shape()...)
				continue
			}
			grads[i][j] = p.Grad.Clone()
		}
	}
	return grads, nil
}

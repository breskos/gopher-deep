// Package grad computes gradients automatically.
//
// A Tape records operations while they run. Backward walks the record in
// reverse and adds the gradient of every parameter to Param.Grad:
//
//	t := grad.NewTape()
//	y := t.Tanh(t.Linear(t.Const(x), t.Param(w), t.Param(b)))
//	loss := t.MSE(y, t.Const(target))
//	err := t.Backward(loss)
//
// Operations return no errors. The tape keeps the first one, later operations
// do nothing, and Backward and Err return it. Model code stays readable, and
// the error names the operation and the shapes that did not fit.
//
// A tape must not be used by several goroutines at the same time.
package grad

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	// ErrShape is returned when the shapes of an operation do not fit. It matches
	// tensor.ErrShape with errors.Is.
	ErrShape error = shapeError("shape mismatch")
	// ErrVar is returned when an operation gets a Var that is nil, belongs to
	// another tape or was created before the last Reset.
	ErrVar = errors.New("variable does not belong to this tape")
	// ErrValue is returned when an argument is out of range.
	ErrValue = errors.New("invalid value")
	// ErrNoGrad is returned by Backward on a tape created with NoGrad.
	ErrNoGrad = errors.New("tape does not record gradients")
)

// Param is a value that is trained, for example the weights of a layer.
type Param struct {
	// Name identifies the parameter in saved files.
	Name string
	// Value holds the current values. Optimizers change them in place.
	Value *tensor.Tensor
	// Grad collects gradients until ZeroGrad. It is nil before the first use
	// on a recording tape.
	Grad *tensor.Tensor
	// Buffer marks values that are saved with the model but not trained by
	// gradients, such as running averages.
	Buffer bool
	// Frozen excludes the value from training for now. No gradients are
	// computed for it.
	Frozen bool
}

// NewParam returns a parameter with the given start value.
func NewParam(name string, value *tensor.Tensor) *Param {
	return &Param{Name: name, Value: value}
}

// ZeroGrad sets the gradient to zero.
func (p *Param) ZeroGrad() {
	if p.Grad != nil {
		clear(p.Grad.Data())
	}
}

// Var is a value on a tape: an input, a parameter or the result of an
// operation. It is valid until the tape is reset.
type Var struct {
	tape  *Tape
	pass  int
	shape []int
	data  []float32
	grad  []float32 // nil if no gradient is needed
	owned bool      // data and grad come from the tape
	place *place    // not nil if the values are or were on a device
	leaf  bool      // the gradient is collected over several passes
	param *Param    // the source of the data, or nil
}

// size returns the number of values, also if they are on a device.
func (v *Var) size() int { return product(v.shape) }

// Shape returns a copy of the shape. It is nil if the tape has failed.
func (v *Var) Shape() []int { return slices.Clone(v.shape) }

// Dims returns the number of dimensions.
func (v *Var) Dims() int { return len(v.shape) }

// Dim returns the size of dimension i. Negative values count from the end.
// It returns 0 if there is no such dimension, also after a failed operation.
func (v *Var) Dim(i int) int {
	if i < 0 {
		i += len(v.shape)
	}
	if i < 0 || i >= len(v.shape) {
		return 0
	}
	return v.shape[i]
}

// Data returns the values in row-major order. It is not a copy and becomes
// invalid when the tape is reset. It is nil if the tape has failed.
func (v *Var) Data() []float32 {
	if v.place != nil {
		v.tape.fetch(v)
	}
	return v.data
}

// Grad returns the gradient after Backward, or nil if none was recorded.
func (v *Var) Grad() []float32 {
	if v.place != nil {
		v.tape.fetch(v)
		v.tape.fetchGrad(v.place)
	}
	return v.grad
}

// Item returns the first value, typically of a loss. It is NaN if the tape has
// failed.
func (v *Var) Item() float64 {
	x := v.Data()
	if len(x) == 0 {
		return math.NaN()
	}
	return float64(x[0])
}

// Tape records operations for automatic differentiation.
type Tape struct {
	noGrad bool
	fixed  bool       // parameters get no gradient
	rng    *rand.Rand // not nil while training
	drop   *rand.Rand // not nil if Dropout is active
	run    kernels.Workers
	err    error
	back   []func()
	steps  []step // for Grad
	op     string // the name of the last operation, for steps

	watch   func(AttentionWeights)
	padding []bool
	// condition is the value of SetCondition.
	condition *Var
	// links is the value of SetLinks.
	links *Links
	work  int64

	// Vars and buffers are reused after Reset.
	pass int
	vars []*Var
	used int
	free map[int][][]float32

	// See Split.
	splits     []*split
	splitsUsed int
	team       *team // not nil on the tape of a part
	member     int
	own        map[*Param]*ownGrad
	owned      []*Param // the keys of own in this pass

	// See Recompute.
	inner, outer *Tape
	again        bool // values are computed a second time

	on    *onDevice // not nil with the option On
	keep  bool      // see KeepParams
	allOn bool      // see AllOnDevice
}

// Option configures a tape.
type Option func(*Tape)

// Records reports whether the tape records operations, so that gradients are possible.
func (t *Tape) Records() bool { return !t.noGrad }

// NoGrad runs operations without recording them, for predictions.
func NoGrad() Option { return func(t *Tape) { t.noGrad = true } }

// Training enables operations that behave differently during training, such as
// Dropout. They draw from rng. A nil rng uses a randomly seeded source.
func Training(rng *rand.Rand) Option {
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return func(t *Tape) { t.rng, t.drop = rng, rng }
}

// ActiveDropout turns on Dropout, and only that, on a tape for predictions.
// The differences between several passes show how sure a network is. A nil rng
// uses a randomly seeded source.
func ActiveDropout(rng *rand.Rand) Option {
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return func(t *Tape) { t.drop = rng }
}

// FixedParams treats all parameters as constants. Together with Track, Backward
// then computes only the gradients of other values, such as the input.
func FixedParams() Option { return func(t *Tape) { t.fixed = true } }

// Workers lets large operations use up to n goroutines. The results are the
// same, bit for bit, for every n. The default is one, which suits servers that
// answer many requests at the same time.
func Workers(n int) Option { return func(t *Tape) { t.run = kernels.Workers(n) } }

// NewTape returns an empty tape.
func NewTape(opts ...Option) *Tape {
	t := &Tape{free: map[int][][]float32{}}
	for _, o := range opts {
		o(t)
	}
	return t
}

// Training reports whether the tape was created with the Training option.
func (t *Tape) Training() bool { return t.rng != nil }

// Err returns the first error since the last Reset.
func (t *Tape) Err() error { return t.err }

// Fail makes the tape return err from Err and Backward unless it has already
// failed. Layers use it to report problems from their forward pass. The
// result can be returned in place of a value.
func (t *Tape) Fail(err error) *Var {
	if t.err == nil {
		t.err = err
	}
	return &Var{tape: t, pass: t.pass}
}

func (t *Tape) fail(op string, err error, format string, args ...any) *Var {
	return t.Fail(fmt.Errorf("grad: %s: %w: %s", op, err, fmt.Sprintf(format, args...)))
}

// Reset forgets all operations and the error, so the tape can be used for the
// next pass. The memory of all Vars is reused, which makes them invalid.
func (t *Tape) Reset() {
	if t.on != nil {
		t.on.reset(t)
	}
	for _, v := range t.vars[:t.used] {
		if v.owned {
			t.release(v.data)
			t.release(v.grad)
		}
		v.data, v.grad, v.shape = nil, nil, v.shape[:0]
		v.place, v.param, v.leaf = nil, nil, false
	}
	clear(t.back)
	t.back = t.back[:0]
	clear(t.steps)
	t.steps = t.steps[:0]
	t.used, t.err, t.padding, t.condition, t.links, t.work = 0, nil, nil, nil, nil, 0
	t.splitsUsed, t.owned = 0, t.owned[:0]
	t.pass++
}

func (t *Tape) release(b []float32) {
	if len(b) > 0 {
		t.free[len(b)] = append(t.free[len(b)], b)
	}
}

// buffer returns n zeros.
func (t *Tape) buffer(n int) []float32 {
	if l := t.free[n]; len(l) > 0 {
		b := l[len(l)-1]
		t.free[n] = l[:len(l)-1]
		clear(b)
		return b
	}
	return make([]float32, n)
}

func (t *Tape) newVar(shape []int) *Var {
	if t.used == len(t.vars) {
		t.vars = append(t.vars, &Var{tape: t})
	}
	v := t.vars[t.used]
	t.used++
	v.pass, v.owned = t.pass, false
	v.shape = append(v.shape[:0], shape...)
	if t.on != nil {
		t.on.touched = append(t.on.touched, v)
	}
	return v
}

// result returns a Var for the output of an operation. It has a gradient if
// one of the inputs has one.
func (t *Tape) result(shape []int, inputs ...*Var) *Var {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := t.newVar(shape)
	v.data, v.owned = t.buffer(n), true
	for _, in := range inputs {
		if in.grad != nil {
			v.grad = t.buffer(n)
			break
		}
	}
	return v
}

// ready reports whether an operation may run on the CPU: the tape has not failed
// and all inputs are valid. It fetches their values from a device.
func (t *Tape) ready(op string, inputs ...*Var) bool {
	if !t.valid(op, inputs...) {
		return false
	}
	if t.on != nil {
		for _, v := range inputs {
			t.fetch(v)
		}
		t.on.touched = append(t.on.touched, inputs...)
	}
	return t.err == nil
}

// valid is ready without fetching values.
func (t *Tape) valid(op string, inputs ...*Var) bool {
	if t.err != nil {
		return false
	}
	t.op = op
	for i, v := range inputs {
		if v == nil || v.tape != t || v.pass != t.pass || v.data == nil && v.place == nil {
			t.fail(op, ErrVar, "input %d", i)
			return false
		}
	}
	return true
}

// failed is the result of operations on a failed tape.
func (t *Tape) failed() *Var { return &Var{tape: t, pass: t.pass} }

// record adds the gradient step of an operation with the result y. Operations
// return before they create the step if y needs no gradient, so predictions do
// not allocate.
func (t *Tape) record(y *Var, back func()) *Var {
	if t.on != nil {
		back = t.on.host(t, back)
	}
	t.back = append(t.back, back)
	t.steps = append(t.steps, step{y: y, op: t.op})
	return y
}

// Const puts a value on the tape that needs no gradient, for example a batch
// of inputs. The data is shared, not copied.
func (t *Tape) Const(x *tensor.Tensor) *Var {
	if t.err != nil {
		return t.failed()
	}
	if x == nil {
		return t.fail("Const", ErrValue, "nil tensor")
	}
	v := t.newVar(nil)
	for i := range x.Dims() {
		v.shape = append(v.shape, x.Dim(i))
	}
	v.data = x.Data()
	return v
}

// Work returns the number of multiply-adds since the last Reset in matrix
// products, convolutions, recurrent layers and attention, which take most of the
// time. It does not count the way back.
func (t *Tape) Work() int64 { return t.work }

// Track makes the tape compute the gradient of a value that has none so far, for
// example of the input, for Var.Grad after Backward. Call it before the value is
// used.
func (t *Tape) Track(v *Var) {
	if t.ready("Track", v) && !t.noGrad && v.grad == nil {
		v.grad, v.leaf = make([]float32, len(v.data)), true
		if v.place != nil {
			v.place.track(v.grad)
		}
	}
}

// Param puts a parameter on the tape. Backward adds to its Grad.
func (t *Tape) Param(p *Param) *Var {
	if p == nil || p.Value == nil {
		if t.err != nil {
			return t.failed()
		}
		return t.fail("Param", ErrValue, "nil parameter")
	}
	v := t.Const(p.Value)
	v.param, v.leaf = p, true
	if t.err != nil || t.noGrad || t.fixed || p.Buffer || p.Frozen {
		return v
	}
	if t.team != nil {
		t.team.grads.Lock()
		defer t.team.grads.Unlock()
	}
	if err := p.ensureGrad(); err != nil {
		return t.fail("Param", ErrValue, "%v", err)
	}
	root := t
	for root.outer != nil {
		root = root.outer
	}
	if t.member > 0 {
		v.grad = root.ownGrad(p)
	} else {
		v.grad = p.Grad.Data()
	}
	return v
}

// Backward computes the gradients of loss, a single value, and adds them to
// the Grad of every parameter on the tape. If an operation has failed, it
// returns that error and changes no gradient. Call it once per pass.
func (t *Tape) Backward(loss *Var) error {
	if !t.ready("Backward", loss) {
		return t.err
	}
	switch {
	case t.noGrad:
		return fmt.Errorf("grad: Backward: %w", ErrNoGrad)
	case len(loss.data) != 1:
		return fmt.Errorf("grad: Backward: %w: the loss must be a single value, got %v", ErrShape, loss.shape)
	case loss.grad == nil:
		return nil // no parameter involved
	}
	loss.grad[0]++
	if loss.place != nil {
		loss.place.grad.onHost = true
	}
	for i := len(t.back) - 1; i >= 0; i-- {
		t.back[i]()
	}
	if t.on != nil {
		t.on.collect(t)
	}
	return t.err
}

// shapeError is a shape error that matches tensor.ErrShape with errors.Is.
type shapeError string

func (e shapeError) Error() string { return string(e) }

func (shapeError) Is(target error) bool { return target == tensor.ErrShape }

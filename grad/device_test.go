package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/tensor"
)

// compareDevice compares the loss and the gradients of the parameters with those on a
// device: once with everything there and once with only a few operations.
func compareDevice(t *testing.T, name string, loss func(tp *Tape) *Var, params []*Param) {
	t.Helper()
	want := make([][]float32, len(params))
	for i, p := range params {
		want[i] = slices.Clone(p.Grad.Data())
	}
	value := loss(NewTape(NoGrad())).Item()
	for _, least := range []int64{0, 20} {
		tp := NewTape(On(&device.Reference{Least: least}))
		for pass := range 2 { // the second one uses the memory again
			for _, p := range params {
				p.ZeroGrad()
			}
			tp.Reset()
			l := loss(tp)
			if err := tp.Backward(l); err != nil {
				t.Fatalf("%s on a device: %v", name, err)
			}
			if d := math.Abs(l.Item() - value); !(d < 1e-4*max(1, math.Abs(value))) {
				t.Errorf("%s on a device from %d on, pass %d: loss %v, want %v", name, least, pass, l.Item(), value)
			}
			for i, p := range params {
				for k, g := range p.Grad.Data() {
					if d := math.Abs(float64(g - want[i][k])); !(d < 1e-4*max(1, math.Abs(float64(want[i][k])))) {
						t.Errorf("%s on a device from %d on, pass %d: input %d, value %d: gradient %v, want %v", name, least, pass, i, k, g, want[i][k])
						break
					}
				}
			}
		}
	}
	for i, p := range params {
		copy(p.Grad.Data(), want[i])
	}
}

func TestDeviceTraining(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	x, gain, shift := param(t, rng, 3, 2, 4), param(t, rng, 2), param(t, rng, 2)
	run := func(opts ...Option) (loss float64, values [][]float32) {
		mean, variance := param(t, rand.New(rand.NewPCG(1, 1)), 2), param(t, rand.New(rand.NewPCG(2, 2)), 2)
		tp := NewTape(append(opts, Training(rand.New(rand.NewPCG(1, 1))))...)
		for range 2 {
			for _, p := range []*Param{x, gain, shift} {
				p.ZeroGrad()
			}
			tp.Reset()
			y := tp.Dropout(tp.BatchNorm(tp.Param(x), tp.Param(gain), tp.Param(shift), mean, variance, 0.1), 0.3)
			l := tp.Mean(tp.Mul(y, y))
			if err := tp.Backward(l); err != nil {
				t.Fatal(err)
			}
			loss = l.Item()
		}
		for _, p := range []*tensor.Tensor{mean.Value, variance.Value, x.Grad, gain.Grad, shift.Grad} {
			values = append(values, slices.Clone(p.Data()))
		}
		return loss, values
	}
	loss, values := run()
	onLoss, onValues := run(On(&device.Reference{}))
	if math.Abs(loss-onLoss) > 1e-5 {
		t.Errorf("loss %v, want %v", onLoss, loss)
	}
	for i, v := range values {
		for k := range v {
			if math.Abs(float64(v[k]-onValues[i][k])) > 1e-5 {
				t.Errorf("value %d: %v, want %v", i, onValues[i], v)
				break
			}
		}
	}
}

func TestDeviceMemory(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	p, x := param(t, rng, 3, 3), param(t, rng, 2, 3)
	predict := func(tp *Tape) []float32 {
		tp.Reset()
		return slices.Clone(tp.Linear(tp.Const(x.Value), tp.Param(p), nil).Data())
	}
	always, once := NewTape(NoGrad(), On(&device.Reference{})), NewTape(NoGrad(), On(&device.Reference{}), KeepParams())
	before := predict(once)
	if !slices.Equal(before, predict(always)) {
		t.Error("KeepParams changes the result")
	}
	p.Value.Data()[0]++
	if !slices.Equal(before, predict(once)) || slices.Equal(before, predict(always)) {
		t.Error("only KeepParams may use the old weights")
	}
	if tp := NewTape(On(nil)); tp.on != nil {
		t.Error("a nil device must change nothing")
	}

	// The gradient of a value that is no parameter, before and after it moves.
	tp := NewTape(On(&device.Reference{}))
	a := tp.Const(x.Value)
	tp.Track(a)
	b := tp.Tanh(a)
	if err := tp.Backward(tp.Sum(tp.Mul(b, b))); err != nil {
		t.Fatal(err)
	}
	for i, v := range x.Value.Data() {
		y := math.Tanh(float64(v))
		if want := 2 * y * (1 - y*y); math.Abs(want-float64(a.Grad()[i])) > 1e-5 {
			t.Errorf("gradient %v, want %v", a.Grad()[i], want)
		}
	}
	tp.Reset()
	a = tp.Const(x.Value)
	tp.Tanh(a) // now it is on the device
	tp.Track(a)
	if err := tp.Backward(tp.Sum(tp.Exp(a))); err != nil || a.Grad()[0] == 0 {
		t.Errorf("Track after the first use: %v %v", a.Grad(), err)
	}
	if c := tp.Exp(a); c.Grad() == nil || len(c.Data()) != 6 {
		t.Error("a value on the device has no gradient")
	}
}

// broken fails after a number of calls.
type broken struct {
	device.Reference
	left int
}

var errBroken = errors.New("the card is gone")

func (b *broken) fail() error {
	if b.left--; b.left < 0 {
		return errBroken
	}
	return nil
}

func (b *broken) Alloc(n int) (device.Memory, error) {
	if err := b.fail(); err != nil {
		return nil, err
	}
	return b.Reference.Alloc(n)
}

func (b *broken) Write(m device.Memory, x []float32) error {
	if err := b.fail(); err != nil {
		return err
	}
	return b.Reference.Write(m, x)
}

func (b *broken) Read(x [][]float32, m []device.Memory) error {
	if err := b.fail(); err != nil {
		return err
	}
	return b.Reference.Read(x, m)
}

func (b *broken) Run(c device.Call) error {
	if err := b.fail(); err != nil {
		return err
	}
	return b.Reference.Run(c)
}

// TestDeviceErrors lets the device fail at every possible place. The tape must
// report it and never crash.
func TestDeviceErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	image, filters, bias := param(t, rng, 2, 2, 4, 4), param(t, rng, 2, 2, 3, 3), param(t, rng, 2)
	mean, variance := param(t, rng, 2), param(t, rng, 2)
	for i := range variance.Value.Data() {
		variance.Value.Data()[i] = 1
	}
	pass := func(tp *Tape) error {
		tp.Reset()
		x := tp.Conv2D(tp.Param(image), tp.Param(filters), tp.Param(bias), 1, 1)
		x = tp.BatchNorm(x, tp.Param(bias), tp.Param(bias), mean, variance, 0.1)
		x = tp.Modulate(tp.GroupNorm(x, tp.Param(bias), tp.Param(bias), 1), tp.MeanLast(x, 2), tp.MeanLast(x, 2))
		x = tp.MaxPool2D(tp.Upsample2D(tp.Div(x, tp.AddScalar(tp.Mul(x, x), 1)), 2), 2, 2, 0)
		s := tp.Rotary(tp.Transpose(tp.Reshape(x, 2, 2, 16), 1, 2), 1, 0)
		s = tp.LayerNorm(tp.AttentionWith(s, s, s, AttentionConfig{Heads: 1, Causal: true, Ignore: make([]bool, 32)}), tp.Param(bias), tp.Param(bias))
		s = tp.Concat(1, s, tp.Slice(s, 1, 2, 5))
		return tp.Backward(tp.CrossEntropy(tp.Reshape(s, -1, 2), make([]int, s.Dim(0)*s.Dim(1))))
	}
	calls := 0
	for ; ; calls++ {
		err := pass(NewTape(On(&broken{left: calls}), Training(rand.New(rand.NewPCG(1, 1)))))
		if err == nil {
			break
		}
		if !errors.Is(err, errBroken) {
			t.Fatalf("after %d calls: %v", calls, err)
		}
	}
	if calls < 100 {
		t.Errorf("only %d calls", calls)
	}
	if err := pass(NewTape(On(&device.Reference{Limit: 40}), Training(nil))); !errors.Is(err, device.ErrMemory) {
		t.Errorf("too little memory: %v", err)
	}
}

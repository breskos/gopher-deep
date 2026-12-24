package nn

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Optimizer turns gradients into updates of the parameters.
//
// An optimizer keeps state per parameter (e.g. momentum), so use one optimizer
// per network and do not share it between networks.
type Optimizer interface {
	// Step updates params in place from the mean gradients of a batch. key
	// identifies the parameter and is stable across calls.
	Step(key int, params, grads []float32, learningRate float64)
}

// StatefulOptimizer is an Optimizer whose state can be saved, which
// FitConfig.Checkpoint needs. All optimizers of this package implement it.
type StatefulOptimizer interface {
	Optimizer
	// State returns the state under names of its own choice. The slices are not
	// copies.
	State() map[string][]float32
	// SetState replaces the state by one that State has returned.
	SetState(state map[string][]float32) error
}

type sgd struct{}

// SGD returns plain stochastic gradient descent: w -= lr * g.
func SGD() Optimizer { return sgd{} }

func (sgd) Step(_ int, params, grads []float32, lr float64) {
	for i, g := range grads {
		params[i] -= float32(lr) * g
	}
}

func (sgd) State() map[string][]float32 { return nil }

func (sgd) SetState(state map[string][]float32) error {
	if len(state) > 0 {
		return errState
	}
	return nil
}

var errState = fmt.Errorf("nn: the saved state belongs to another optimizer")

// slots holds the state of an optimizer: for every parameter several rows of
// values, each as long as the parameter or a single number.
type slots struct {
	names []string
	rows  map[string]map[int][]float32
	run   kernels.Workers // divides the values of large parameters
}

// use sets the number of goroutines. The results do not depend on it.
func (s *slots) use(run kernels.Workers) { s.run = run }

func newSlots(names ...string) slots {
	s := slots{names: names, rows: map[string]map[int][]float32{}}
	for _, n := range names {
		s.rows[n] = map[int][]float32{}
	}
	return s
}

// get returns a row of n values, zeros at first.
func (s slots) get(name string, key, n int) []float32 {
	row := s.rows[name][key]
	if len(row) != n {
		row = make([]float32, n)
		s.rows[name][key] = row
	}
	return row
}

func (s slots) State() map[string][]float32 {
	out := map[string][]float32{}
	for name, rows := range s.rows {
		for key, row := range rows {
			out[fmt.Sprintf("%s.%d", name, key)] = row
		}
	}
	return out
}

func (s slots) SetState(state map[string][]float32) error {
	fresh := newSlots(s.names...)
	for id, row := range state {
		found := false
		for _, name := range s.names {
			var key int
			if n, err := fmt.Sscanf(id, name+".%d", &key); n == 1 && err == nil && id == fmt.Sprintf("%s.%d", name, key) {
				fresh.rows[name][key], found = append([]float32(nil), row...), true
			}
		}
		if !found {
			return errState
		}
	}
	for name := range s.rows {
		s.rows[name] = fresh.rows[name]
	}
	return nil
}

type momentum struct {
	slots
	beta     float32
	nesterov bool
}

// Momentum returns gradient descent with momentum: the update keeps a share
// beta (typically 0.9) of the previous update, which smooths and speeds up
// training.
func Momentum(beta float64) Optimizer {
	return &momentum{slots: newSlots("velocity"), beta: float32(beta)}
}

// Nesterov returns Momentum that looks ahead: it corrects the step by the
// change that the momentum is about to make, which often converges a little
// faster.
func Nesterov(beta float64) Optimizer {
	return &momentum{slots: newSlots("velocity"), beta: float32(beta), nesterov: true}
}

func (m *momentum) Step(key int, params, grads []float32, lr float64) {
	v := m.get("velocity", key, len(params))
	m.run.Do(len(grads), 2, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			step := float32(lr) * grads[i]
			v[i] = m.beta*v[i] - step
			if m.nesterov {
				params[i] += m.beta*v[i] - step
			} else {
				params[i] += v[i]
			}
		}
	})
}

type adam struct {
	slots
	beta1, beta2, eps float64
}

// Adam returns the Adam optimizer with the given decay rates for the first and
// second moment estimates and a small epsilon for numerical stability.
// DefaultAdam uses the common values. Together with FitConfig.WeightDecay it
// is the optimizer known as AdamW.
func Adam(beta1, beta2, eps float64) Optimizer {
	return &adam{slots: newSlots("mean", "square", "steps"), beta1: beta1, beta2: beta2, eps: eps}
}

// DefaultAdam returns Adam with beta1 = 0.9, beta2 = 0.999 and eps = 1e-8. It
// works well with learning rates around 0.0003 to 0.003.
func DefaultAdam() Optimizer { return Adam(0.9, 0.999, 1e-8) }

func (a *adam) Step(key int, params, grads []float32, lr float64) {
	n := len(params)
	steps := a.get("steps", key, 1)
	steps[0]++
	t := float64(steps[0])
	root := math.Sqrt(1 - math.Pow(a.beta2, t))
	rate := float32(lr * root / (1 - math.Pow(a.beta1, t)))
	eps := float32(a.eps * root)
	b1, b2 := float32(a.beta1), float32(a.beta2)
	mean, square := a.get("mean", key, n), a.get("square", key, n)
	a.run.Do(len(grads), 8, func(lo, hi int) {
		grads := grads[lo:hi]
		m, v, params := mean[lo:hi][:len(grads)], square[lo:hi][:len(grads)], params[lo:hi][:len(grads)]
		for i, g := range grads {
			m[i] = b1*m[i] + (1-b1)*g
			v[i] = b2*v[i] + (1-b2)*g*g
			params[i] -= rate * m[i] / (float32(math.Sqrt(float64(v[i]))) + eps)
		}
	})
}

type rmsprop struct {
	slots
	decay, eps float32
}

// RMSprop returns an optimizer that divides every step by a running average of
// the size of the gradients. decay is typically 0.99, and learning rates
// around 0.001 work well. It is common for recurrent networks; Adam adds
// momentum to the same idea.
func RMSprop(decay float64) Optimizer {
	return &rmsprop{slots: newSlots("square"), decay: float32(decay), eps: 1e-8}
}

func (r *rmsprop) Step(key int, params, grads []float32, lr float64) {
	v := r.get("square", key, len(params))
	r.run.Do(len(grads), 8, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			g := grads[i]
			v[i] = r.decay*v[i] + (1-r.decay)*g*g
			params[i] -= float32(lr) * g / (float32(math.Sqrt(float64(v[i]))) + r.eps)
		}
	})
}

type adagrad struct{ slots }

// Adagrad returns an optimizer whose steps shrink for values that have already
// changed a lot. It suits rare inputs such as the rows of an Embedding.
// Learning rates around 0.01 work well.
func Adagrad() Optimizer { return &adagrad{newSlots("square")} }

func (a *adagrad) Step(key int, params, grads []float32, lr float64) {
	v := a.get("square", key, len(params))
	a.run.Do(len(grads), 8, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			g := grads[i]
			v[i] += g * g
			params[i] -= float32(lr) * g / (float32(math.Sqrt(float64(v[i]))) + 1e-10)
		}
	})
}

type lion struct {
	slots
	beta1, beta2 float32
}

// Lion returns an optimizer that looks only at the direction of the averaged
// gradients, so every value changes by the learning rate. It needs half the
// memory of Adam and learning rates three to ten times smaller, with a larger
// WeightDecay. Common values are 0.9 and 0.99.
func Lion(beta1, beta2 float64) Optimizer {
	return &lion{newSlots("mean"), float32(beta1), float32(beta2)}
}

func (l *lion) Step(key int, params, grads []float32, lr float64) {
	m, rate := l.get("mean", key, len(params)), float32(lr)
	l.run.Do(len(grads), 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			g := grads[i]
			switch s := l.beta1*m[i] + (1-l.beta1)*g; {
			case s > 0:
				params[i] -= rate
			case s < 0:
				params[i] += rate
			}
			m[i] = l.beta2*m[i] + (1-l.beta2)*g
		}
	})
}

type lamb struct {
	slots
	beta1, beta2, eps float64
	step              []float32
}

// LAMB returns a variant of Adam for very large batches: the step of every
// parameter is as large as the learning rate times the size of its weights.
// Learning rates around 0.005 to 0.02 work well.
func LAMB() Optimizer {
	return &lamb{slots: newSlots("mean", "square", "steps"), beta1: 0.9, beta2: 0.999, eps: 1e-6}
}

func (l *lamb) Step(key int, params, grads []float32, lr float64) {
	steps := l.get("steps", key, 1)
	steps[0]++
	c1, c2 := 1/(1-math.Pow(l.beta1, float64(steps[0]))), 1/(1-math.Pow(l.beta2, float64(steps[0])))
	m, v := l.get("mean", key, len(params)), l.get("square", key, len(params))
	b1, b2 := float32(l.beta1), float32(l.beta2)
	l.step = append(l.step[:0], make([]float32, len(params))...)
	var size, change float64
	for i, g := range grads {
		m[i] = b1*m[i] + (1-b1)*g
		v[i] = b2*v[i] + (1-b2)*g*g
		s := float64(m[i]) * c1 / (math.Sqrt(float64(v[i])*c2) + l.eps)
		l.step[i] = float32(s)
		size, change = size+float64(params[i])*float64(params[i]), change+s*s
	}
	rate := lr
	if size > 0 && change > 0 { // new biases are zero and take plain steps
		rate *= math.Sqrt(size / change)
	}
	for i, s := range l.step {
		params[i] -= float32(rate) * s
	}
}

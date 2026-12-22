package nn

import "math"

// Optimizer turns gradients into updates of the parameters.
//
// An optimizer keeps state per parameter (e.g. momentum), so use one optimizer
// per network and do not share it between networks.
type Optimizer interface {
	// Step updates params in place from the mean gradients of a batch. key
	// identifies the parameter and is stable across calls.
	Step(key int, params, grads []float32, learningRate float64)
}

type sgd struct{}

// SGD returns plain stochastic gradient descent: w -= lr * g.
func SGD() Optimizer { return sgd{} }

func (sgd) Step(_ int, params, grads []float32, lr float64) {
	for i, g := range grads {
		params[i] -= float32(lr) * g
	}
}

type momentum struct {
	beta     float32
	velocity map[int][]float32
}

// Momentum returns gradient descent with momentum: the update keeps a share
// beta (typically 0.9) of the previous update, which smooths and speeds up
// training.
func Momentum(beta float64) Optimizer {
	return &momentum{beta: float32(beta), velocity: map[int][]float32{}}
}

func (m *momentum) Step(key int, params, grads []float32, lr float64) {
	v := m.velocity[key]
	if len(v) != len(params) {
		v = make([]float32, len(params))
		m.velocity[key] = v
	}
	for i, g := range grads {
		v[i] = m.beta*v[i] - float32(lr)*g
		params[i] += v[i]
	}
}

type moments struct {
	m, v  []float32
	steps int
}

type adam struct {
	beta1, beta2, eps float64
	state             map[int]*moments
}

// Adam returns the Adam optimizer with the given decay rates for the first and
// second moment estimates and a small epsilon for numerical stability.
// DefaultAdam uses the common values. Together with FitConfig.WeightDecay it
// is the optimizer known as AdamW.
func Adam(beta1, beta2, eps float64) Optimizer {
	return &adam{beta1: beta1, beta2: beta2, eps: eps, state: map[int]*moments{}}
}

// DefaultAdam returns Adam with beta1 = 0.9, beta2 = 0.999 and eps = 1e-8. It
// works well with learning rates around 0.0003 to 0.003.
func DefaultAdam() Optimizer { return Adam(0.9, 0.999, 1e-8) }

func (a *adam) Step(key int, params, grads []float32, lr float64) {
	s := a.state[key]
	if s == nil || len(s.m) != len(params) {
		s = &moments{m: make([]float32, len(params)), v: make([]float32, len(params))}
		a.state[key] = s
	}
	s.steps++
	t := float64(s.steps)
	root := math.Sqrt(1 - math.Pow(a.beta2, t))
	rate := float32(lr * root / (1 - math.Pow(a.beta1, t)))
	eps := float32(a.eps * root)
	b1, b2 := float32(a.beta1), float32(a.beta2)
	m, v := s.m[:len(grads)], s.v[:len(grads)]
	params = params[:len(grads)]
	for i, g := range grads {
		m[i] = b1*m[i] + (1-b1)*g
		v[i] = b2*v[i] + (1-b2)*g*g
		params[i] -= rate * m[i] / (float32(math.Sqrt(float64(v[i]))) + eps)
	}
}

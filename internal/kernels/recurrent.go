package kernels

// Recurrent describes a GRU or LSTM that reads sequences of Steps rows with In
// values and has Hidden values of state. The formulas and the order of the
// weights are those of PyTorch, so its weights can be used unchanged.
type Recurrent struct {
	LSTM              bool
	Steps, In, Hidden int
}

// Gates returns the number of blocks of Hidden rows in the weights: reset,
// update and new value for a GRU; input, forget, new value and output for an
// LSTM.
func (r Recurrent) Gates() int {
	if r.LSTM {
		return 4
	}
	return 3
}

// Weights holds the parameters or their gradients: WX [Gates·Hidden, In] for
// the input, WH [Gates·Hidden, Hidden] for the state, and a bias for each.
type Weights[T Float] struct{ WX, WH, BX, BH []T }

// Cache returns the size of the memory for m sequences that Forward fills and
// Backward needs.
func (r Recurrent) Cache(m int) int {
	n := r.Steps*m*(r.In+2*r.Gates()*r.Hidden) + (r.Steps+1)*m*r.Hidden
	if r.LSTM {
		n += (r.Steps + 1) * m * r.Hidden
	}
	return n
}

// Scratch returns the size of the memory that Backward needs in addition.
func (r Recurrent) Scratch(m int) int {
	g := r.Gates() * r.Hidden
	return 3*r.Steps*m*g + 2*m*r.Hidden + r.Steps*m*r.In
}

// memory is the cache, ordered by step, then by sequence.
type memory[T Float] struct {
	x     []T // inputs
	fromX []T // gates after the activation
	fromH []T // contribution of the state before the activation
	h, c  []T // states, starting with zeros
}

func memoryOf[T Float](r Recurrent, m int, cache []T) memory[T] {
	x, g, h := r.Steps*m*r.In, r.Steps*m*r.Gates()*r.Hidden, (r.Steps+1)*m*r.Hidden
	take := func(n int) []T {
		s := cache[:n:n]
		cache = cache[n:]
		return s
	}
	c := memory[T]{x: take(x), fromX: take(g), fromH: take(g), h: take(h)}
	if r.LSTM {
		c.c = take(h)
	}
	return c
}

// RecurrentForward computes the states y [m, Steps, Hidden] after every step
// for the sequences x [m, Steps, In].
func RecurrentForward[T Float](r Recurrent, y, x []T, w Weights[T], m int, cache []T) {
	c := memoryOf(r, m, cache)
	H, S, G := r.Hidden, r.Steps, r.Gates()*r.Hidden
	for i := range m {
		for t := range S {
			copy(c.x[(t*m+i)*r.In:(t*m+i+1)*r.In], x[(i*S+t)*r.In:])
		}
	}
	linear(c.fromX, c.x, w.WX, w.BX, S*m, r.In, G)
	clear(c.h[:m*H])
	if r.LSTM {
		clear(c.c[:m*H])
	}
	for t := range S {
		prev, next := c.h[t*m*H:(t+1)*m*H], c.h[(t+1)*m*H:(t+2)*m*H]
		linear(c.fromH[t*m*G:(t+1)*m*G], prev, w.WH, w.BH, m, H, G)
		for i := range m {
			g, u := c.fromX[(t*m+i)*G:(t*m+i+1)*G], c.fromH[(t*m+i)*G:(t*m+i+1)*G]
			h0, h1 := prev[i*H:(i+1)*H], next[i*H:(i+1)*H]
			if r.LSTM {
				c0, c1 := c.c[(t*m+i)*H:(t*m+i+1)*H], c.c[((t+1)*m+i)*H:((t+1)*m+i+1)*H]
				Axpy(1, u, g)
				Apply(Sigmoid, g[:2*H], g[:2*H])
				Apply(Tanh, g[2*H:3*H], g[2*H:3*H])
				Apply(Sigmoid, g[3*H:], g[3*H:])
				in, forget, value, out := g[:H], g[H:2*H], g[2*H:3*H], g[3*H:]
				for k := range c1 {
					c1[k] = forget[k]*c0[k] + in[k]*value[k]
				}
				Apply(Tanh, h1, c1)
				for k := range h1 {
					h1[k] *= out[k]
				}
				continue
			}
			Axpy(1, u[:2*H], g[:2*H])
			Apply(Sigmoid, g[:2*H], g[:2*H])
			reset, update, value := g[:H], g[H:2*H], g[2*H:]
			for k, v := range u[2*H:] {
				value[k] += reset[k] * v
			}
			Apply(Tanh, value, value)
			for k := range h1 {
				h1[k] = (1-update[k])*value[k] + update[k]*h0[k]
			}
		}
		for i := range m {
			copy(y[(i*S+t)*H:(i*S+t+1)*H], next[i*H:])
		}
	}
}

// RecurrentBackward adds the gradients of RecurrentForward to gx and g. gx
// and the fields of g may be nil.
func RecurrentBackward[T Float](r Recurrent, gx []T, g Weights[T], gy []T, w Weights[T], m int, cache, scratch []T) {
	c := memoryOf(r, m, cache)
	H, S, G := r.Hidden, r.Steps, r.Gates()*r.Hidden
	take := func(n int) []T {
		s := scratch[:n:n]
		scratch = scratch[n:]
		return s
	}
	// Gradients before the activation, for the part from x and from h.
	dx, dh := take(S*m*G), take(S*m*G)
	gh, gc := take(m*H), take(m*H)
	clear(gh)
	clear(gc)
	for t := S - 1; t >= 0; t-- {
		for i := range m {
			Axpy(1, gy[(i*S+t)*H:(i*S+t+1)*H], gh[i*H:])
			o := t*m + i
			a, u := c.fromX[o*G:(o+1)*G], c.fromH[o*G:(o+1)*G]
			ex, eh := dx[o*G:(o+1)*G], dh[o*G:(o+1)*G]
			hs := gh[i*H : (i+1)*H]
			if r.LSTM {
				cs, c0, c1 := gc[i*H:(i+1)*H], c.c[o*H:(o+1)*H], c.c[(o+m)*H:(o+m+1)*H]
				ths := eh[:H] // free until the end
				Apply(Tanh, ths, c1)
				for k, d := range hs {
					in, forget, value, out := a[k], a[H+k], a[2*H+k], a[3*H+k]
					th := ths[k]
					dc := cs[k] + d*out*(1-th*th)
					ex[k] = dc * value * in * (1 - in)
					ex[H+k] = dc * c0[k] * forget * (1 - forget)
					ex[2*H+k] = dc * in * (1 - value*value)
					ex[3*H+k] = d * th * out * (1 - out)
					cs[k] = dc * forget
					hs[k] = 0
				}
				copy(eh, ex)
				continue
			}
			h0 := c.h[o*H : (o+1)*H]
			for k, d := range hs {
				reset, update, value := a[k], a[H+k], a[2*H+k]
				dv := d * (1 - update) * (1 - value*value)
				ex[2*H+k] = dv
				ex[k] = dv * u[2*H+k] * reset * (1 - reset)
				ex[H+k] = d * (h0[k] - value) * update * (1 - update)
				eh[k], eh[H+k], eh[2*H+k] = ex[k], ex[H+k], dv*reset
				hs[k] = d * update
			}
		}
		MatMul(gh, dh[t*m*G:(t+1)*m*G], w.WH, m, G, H)
	}
	dT := take(S * m * G)
	add := func(gw, gb, d, in []T, size int) {
		if gw != nil {
			Transpose(dT, d, S*m, G)
			MatMul(gw, dT, in, G, S*m, size)
		}
		if gb != nil {
			for i := range S * m {
				Axpy(1, d[i*G:(i+1)*G], gb)
			}
		}
	}
	add(g.WX, g.BX, dx, c.x, r.In)
	add(g.WH, g.BH, dh, c.h[:S*m*H], H)
	if gx != nil {
		all := take(S * m * r.In)
		clear(all)
		MatMul(all, dx, w.WX, S*m, G, r.In)
		for i := range m {
			for t := range S {
				Axpy(1, all[(t*m+i)*r.In:(t*m+i+1)*r.In], gx[(i*S+t)*r.In:])
			}
		}
	}
}

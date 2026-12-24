package grad

import "math/rand/v2"

// Recompute returns f(t, x) without keeping the values in between. Backward
// computes them a second time when it needs them. That saves most of the memory
// of f and costs about a third more time, which helps with deep networks and
// large batches. The result and the gradients are the same as without it,
// except for what Dropout leaves out. On a device, all values are kept.
//
// f gets a tape of its own and must not use other values of t. It is called
// twice and must do the same both times.
func (t *Tape) Recompute(x *Var, f func(t *Tape, x *Var) *Var) *Var {
	if !t.valid("Recompute", x) {
		return t.failed()
	}
	if t.noGrad || t.on != nil {
		return f(t, x)
	}
	if t.inner == nil {
		t.inner = &Tape{free: map[int][][]float32{}, outer: t}
	}
	seeds := &repeatSeeds{from: t.drop}
	padding := t.padding
	run := func(again bool) (in, out *Var) {
		c := t.inner
		c.Reset()
		c.noGrad, c.again, c.fixed, c.run = !again, again || t.again, t.fixed, t.run
		c.team, c.member, c.padding = t.team, t.member, padding
		c.rng, c.drop, c.watch = nil, nil, nil
		if !again {
			c.watch = t.watch
		}
		if t.drop != nil {
			c.drop = rand.New(&repeatSource{seeds: seeds})
			if t.rng != nil {
				c.rng = c.drop
			}
		}
		c.links = t.links
		if on := t.condition; on != nil {
			c.condition = c.newVar(on.shape)
			c.condition.data = on.data
			if again {
				c.condition.grad = on.grad
			}
		}
		in = c.newVar(x.shape)
		in.data = x.data
		if again {
			in.grad = x.grad
		}
		return in, f(c, in)
	}
	_, out := run(false)
	c := t.inner
	if c.err != nil {
		return t.Fail(c.err)
	}
	if !c.ready("Recompute", out) {
		return t.Fail(c.err)
	}
	y := t.newVar(out.shape)
	y.data, y.grad, y.owned = t.buffer(len(out.data)), t.buffer(len(out.data)), true
	copy(y.data, out.data)
	t.work += c.work
	t.padding = c.padding
	c.Reset()
	return t.record(y, func() {
		_, out := run(true)
		if c.err != nil || len(out.data) != len(y.data) {
			t.fail("Recompute", ErrValue, "the function did something else the second time: %v", c.err)
			return
		}
		if out.grad != nil {
			for i, g := range y.grad {
				out.grad[i] += g
			}
			for i := len(c.back) - 1; i >= 0; i-- {
				c.back[i]()
			}
		}
		c.Reset()
	})
}

// repeatSeeds draws seeds only when the first random number is needed, so
// functions without dropout do not touch the source.
type repeatSeeds struct {
	from  *rand.Rand
	drawn bool
	seed  [2]uint64
}

// repeatSource gives the same numbers in both passes.
type repeatSource struct {
	seeds *repeatSeeds
	pcg   *rand.PCG
}

func (r *repeatSource) Uint64() uint64 {
	if r.pcg == nil {
		if s := r.seeds; !s.drawn {
			s.seed, s.drawn = [2]uint64{s.from.Uint64(), s.from.Uint64()}, true
		}
		r.pcg = rand.NewPCG(r.seeds.seed[0], r.seeds.seed[1])
	}
	return r.pcg.Uint64()
}

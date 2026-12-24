package grad

import (
	"errors"
	"math/rand/v2"
	"sync"

	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// Split divides x into parts along the first dimension, the samples, calls f
// for every part and puts the results together, again along the first
// dimension. The parts run at the same time on up to as many goroutines as
// Workers allows. That uses many cores far better than dividing every single
// operation:
//
//	y := t.Split(8, t.Const(batch), net.Forward)
//
// f gets a tape of its own for its part and must not use other values of t.
// Parameters, dropout, padding and errors work as usual, and BatchNorm still
// uses the mean and variance of all samples. The result does not depend on the
// number of Workers, but its last digits, and what Dropout leaves out, depend
// on the number of parts.
//
// f is called by several goroutines at once, so it must not change anything
// outside of its tape. Operations of f must not mix samples, for example with
// Mean over all of them. Every part but the first needs memory for the
// gradients of all parameters.
func (t *Tape) Split(parts int, x *Var, f func(t *Tape, x *Var) *Var) *Var {
	if !t.valid("Split", x) {
		return t.failed()
	}
	n := x.Dim(0)
	parts = min(parts, n)
	if parts <= 1 || t.on != nil || t.team != nil || t.watch != nil {
		return f(t, x) // a device divides the work itself
	}
	if t.splits == nil || t.splitsUsed == len(t.splits) {
		t.splits = append(t.splits, &split{})
	}
	s := t.splits[t.splitsUsed]
	t.splitsUsed++
	s.prepare(t, x, parts)
	s.run(func(i int) { s.outs[i] = f(s.tapes[i], s.inputs[i]) })
	return s.join(t)
}

// split is the state of one call of Split. It is reused after Reset.
type split struct {
	team
	parent *Tape
	tapes  []*Tape
	inputs []*Var
	outs   []*Var
	from   []int // the first sample of every part, and the end

	seeds  sync.Once
	seed   [2]uint64
	merged map[*Param]bool
}

func (s *split) prepare(t *Tape, x *Var, parts int) {
	s.parent = t
	for len(s.tapes) < parts {
		c := &Tape{free: map[int][][]float32{}, own: map[*Param]*ownGrad{}, team: &s.team, member: len(s.tapes)}
		s.tapes = append(s.tapes, c)
	}
	n := x.shape[0]
	size := len(x.data) / n
	// The matrix kernels work on four rows at a time.
	step := (n + parts - 1) / parts
	if n >= 4*parts {
		step = (step + 3) / 4 * 4
	}
	s.from, s.inputs = append(s.from[:0], 0), s.inputs[:0]
	for i := 0; s.from[i] < n; i++ {
		s.from = append(s.from, min(s.from[i]+step, n))
	}
	parts = len(s.from) - 1
	s.outs = append(s.outs[:0], make([]*Var, parts)...)
	s.start(parts, int(t.run))
	s.seeds = sync.Once{}
	for i := range parts {
		c := s.tapes[i]
		c.Reset()
		c.noGrad, c.fixed = t.noGrad, t.fixed
		c.run = max(1, t.run/kernels.Workers(parts))
		c.rng, c.drop = nil, nil
		if t.drop != nil {
			c.drop = rand.New(&splitSource{s: s, part: uint64(i)})
			if t.rng != nil {
				c.rng = c.drop
			}
		}
		lo, hi := s.from[i], s.from[i+1]
		v := c.newVar(x.shape)
		v.shape[0], v.data = hi-lo, x.data[lo*size:hi*size]
		if x.grad != nil {
			v.grad = x.grad[lo*size : hi*size]
		}
		c.links = t.links.part(lo, hi, n)
		if on := t.condition; on != nil && on.shape[0] == n {
			k := len(on.data) / n
			c.condition = c.newVar(on.shape)
			c.condition.shape[0], c.condition.data = hi-lo, on.data[lo*k:hi*k]
			if on.grad != nil {
				c.condition.grad = on.grad[lo*k : hi*k]
			}
		}
		if k := len(t.padding) / n; k > 0 {
			c.padding = t.padding[lo*k : hi*k]
		}
		s.inputs = append(s.inputs, v)
	}
}

// splitSource gives every part random numbers of its own. The seeds are drawn
// from the source of the parent only when the first number is needed, so a
// network without dropout does not touch it. It does not matter which part is
// the first.
type splitSource struct {
	s    *split
	part uint64
	pcg  *rand.PCG
}

func (r *splitSource) Uint64() uint64 {
	if r.pcg == nil {
		r.s.seeds.Do(func() { r.s.seed = [2]uint64{r.s.parent.drop.Uint64(), r.s.parent.drop.Uint64()} })
		r.pcg = rand.NewPCG(r.s.seed[0], r.s.seed[1]+r.part)
	}
	return r.pcg.Uint64()
}

// join puts the results of the parts together.
func (s *split) join(t *Tape) *Var {
	parts := len(s.outs)
	if err := s.err(); err != nil {
		return t.Fail(err)
	}
	n := s.from[parts]
	first := s.outs[0]
	if first == nil || len(first.shape) == 0 {
		return t.fail("Split", ErrShape, "the function must return one result per sample")
	}
	size := len(first.data) / max(first.shape[0], 1)
	needsGrad := false
	for i, y := range s.outs {
		k := s.from[i+1] - s.from[i]
		if y == nil || y.tape != s.tapes[i] || len(y.shape) != len(first.shape) || y.shape[0] != k || len(y.data) != k*size {
			return t.fail("Split", ErrShape, "the function must return one result per sample")
		}
		needsGrad = needsGrad || y.grad != nil
	}
	y := t.newVar(first.shape)
	y.shape[0], y.data, y.owned = n, t.buffer(n*size), true
	for i, part := range s.outs {
		copy(y.data[s.from[i]*size:], part.data)
		t.work += s.tapes[i].work
	}
	if k := len(s.tapes[0].padding); k > 0 {
		t.padding = make([]bool, 0, k*parts)
		for i := range parts {
			t.padding = append(t.padding, s.tapes[i].padding...)
		}
	}
	if !needsGrad {
		return y
	}
	y.grad = t.buffer(n * size)
	return t.record(y, func() {
		s.start(parts, int(t.run))
		s.run(func(i int) {
			if g := s.outs[i].grad; g != nil {
				kernels.Axpy(1, y.grad[s.from[i]*size:s.from[i+1]*size], g)
			}
			c := s.tapes[i]
			for k := len(c.back) - 1; k >= 0; k-- {
				c.back[k]()
			}
		})
		s.merge(t)
	})
}

// err returns the error of the first part that failed by itself.
func (s *split) err() error {
	var err error
	for i := range s.outs {
		if e := s.tapes[i].err; e != nil && (err == nil || errors.Is(err, errAlone)) {
			err = e
		}
	}
	return err
}

// merge adds the gradients of all parts in their order. The first one has
// written to Param.Grad directly.
func (s *split) merge(t *Tape) {
	if s.merged == nil {
		s.merged = map[*Param]bool{}
	}
	clear(s.merged)
	for i := range s.outs {
		for _, p := range s.tapes[i].owned {
			if s.merged[p] {
				continue
			}
			s.merged[p] = true
			sum := p.Grad.Data()
			t.run.Do(len(sum), len(s.outs), func(lo, hi int) {
				for k := range s.outs {
					if g := s.tapes[k].own[p]; g != nil && g.pass == s.tapes[k].pass {
						kernels.Axpy(1, g.data[lo:hi], sum[lo:hi])
					}
				}
			})
		}
	}
}

// ownGrad collects the gradient of a parameter for one part.
type ownGrad struct {
	pass int
	data []float32
}

// ownGrad returns the memory for the gradient of a parameter on the tape of a
// part.
func (t *Tape) ownGrad(p *Param) []float32 {
	g := t.own[p]
	if g == nil || len(g.data) != p.Value.Len() {
		g = &ownGrad{pass: t.pass - 1, data: make([]float32, p.Value.Len())}
		t.own[p] = g
	}
	if g.pass != t.pass {
		clear(g.data)
		g.pass = t.pass
		t.owned = append(t.owned, p)
	}
	return g.data
}

// ensureGrad reserves memory for Param.Grad.
func (p *Param) ensureGrad() error {
	if p.Grad == nil || p.Grad.Len() != p.Value.Len() {
		g, err := tensor.New(p.Value.Shape()...)
		if err != nil {
			return err
		}
		p.Grad = g
	}
	return nil
}

// errAlone is the error of a part that waits for others that have ended.
var errAlone = errors.New("grad: Split: the parts did not run the same operations")

// team lets the parts of a Split run at the same time and meet where an
// operation needs all samples.
type team struct {
	members int
	slots   chan struct{} // one entry per running goroutine; nil if all may run

	mu      sync.Mutex
	wake    *sync.Cond
	ended   int // members that have returned
	waiting int
	round   int
	broken  bool
	values  [][]float64
	panics  any
	grads   sync.Mutex // protects the creation of Param.Grad
}

func (m *team) start(members, workers int) {
	m.members = members
	m.ended, m.waiting, m.broken, m.panics = 0, 0, false, nil
	m.values = append(m.values[:0], make([][]float64, members)...)
	m.wake = sync.NewCond(&m.mu)
	m.slots = nil
	if workers = max(workers, 1); workers < members {
		m.slots = make(chan struct{}, workers)
	}
}

// run calls f for every member and waits. A panic continues on the calling
// goroutine, where it can be recovered.
func (m *team) run(f func(i int)) {
	work := func(i int) {
		m.enter()
		defer func() {
			p := recover()
			m.mu.Lock()
			if p != nil && m.panics == nil {
				m.panics = p
			}
			m.ended++
			if m.waiting > 0 {
				m.broken = true
				m.wake.Broadcast()
			}
			m.mu.Unlock()
			m.leave()
		}()
		f(i)
	}
	var wg sync.WaitGroup
	for i := 1; i < m.members; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); work(i) }()
	}
	work(0)
	wg.Wait()
	if m.panics != nil {
		panic(m.panics)
	}
}

func (m *team) enter() {
	if m.slots != nil {
		m.slots <- struct{}{}
	}
}

func (m *team) leave() {
	if m.slots != nil {
		<-m.slots
	}
}

// meet waits until every member has called it. The last one calls combine with
// the values of all in their order, which can change them for everybody. It
// returns false if a member has ended before.
func (m *team) meet(member int, values []float64, combine func(all [][]float64)) bool {
	m.mu.Lock()
	m.values[member] = values
	m.waiting++
	switch {
	case m.broken || m.ended > 0:
		m.broken = true
		m.wake.Broadcast()
	case m.waiting == m.members:
		combine(m.values)
		m.waiting = 0
		m.round++
		m.wake.Broadcast()
	default:
		m.leave() // somebody else can run while this one waits
		for round := m.round; m.round == round && !m.broken; {
			m.wake.Wait()
		}
		ok := !m.broken
		m.mu.Unlock()
		m.enter()
		return ok
	}
	ok := !m.broken
	m.mu.Unlock()
	return ok
}

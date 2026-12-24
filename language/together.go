package language

import (
	"sync"
	"time"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// together computes the next token of all sessions of a model that write at the same time in
// one pass. Writing is limited by reading the weights from memory, and one pass reads them
// once for all, so several answers take little longer than one. There is no goroutine of its
// own: one of the waiting sessions computes the pass for all, then hands on.
type together struct {
	mu      sync.Mutex
	pending []*waiter
	leading bool          // a session computes a pass
	active  int           // sessions that are writing
	arrive  chan struct{} // a request has come
	last    time.Duration // of the last pass
	passes  int           // for tests: the passes and the tokens in them
	tokens  int
	tape    *grad.Tape
}

type waiter struct {
	s      *Session
	token  int
	done   chan bool // true when the scores are there, false to compute the next pass
	scores []float32
	err    error
}

func newTogether(workers int) *together {
	return &together{arrive: make(chan struct{}, 1), tape: grad.NewTape(grad.NoGrad(), grad.Workers(workers))}
}

// join and leave count the sessions that write.
func (g *together) join() {
	g.mu.Lock()
	g.active++
	g.mu.Unlock()
}

func (g *together) leave() {
	g.mu.Lock()
	g.active--
	g.mu.Unlock()
	g.wake()
}

func (g *together) wake() {
	select {
	case g.arrive <- struct{}{}:
	default:
	}
}

// step reads one more token of a session and returns the scores for the next one.
func (g *together) step(s *Session, token int) ([]float32, error) {
	r := s.request
	if r == nil {
		r = &waiter{s: s, done: make(chan bool, 1)}
		s.request = r
	}
	r.token, r.scores, r.err = token, nil, nil
	g.mu.Lock()
	g.pending = append(g.pending, r)
	if g.leading {
		g.mu.Unlock()
		g.wake()
		if <-r.done {
			return r.scores, r.err
		}
	} else {
		g.leading = true
		g.mu.Unlock()
	}
	g.lead()
	return r.scores, r.err
}

// lead waits a little for the other sessions, computes one pass and hands on.
func (g *together) lead() {
	deadline := time.Now().Add(min(g.last/4, 5*time.Millisecond))
	for {
		g.mu.Lock()
		all := len(g.pending) >= g.active
		g.mu.Unlock()
		wait := time.Until(deadline)
		if all || wait <= 0 {
			break
		}
		select {
		case <-g.arrive:
		case <-time.After(wait):
		}
	}
	g.mu.Lock()
	batch := g.pending
	g.pending = nil
	g.mu.Unlock()
	start := time.Now()
	g.compute(batch)
	g.last = time.Since(start)
	g.passes, g.tokens = g.passes+1, g.tokens+len(batch)
	for _, r := range batch[1:] {
		r.done <- true
	}
	g.mu.Lock()
	if len(g.pending) == 0 {
		g.leading = false
	} else {
		g.pending[0].done <- false
	}
	g.mu.Unlock()
}

// compute reads the tokens of the requests, one per session.
func (g *together) compute(batch []*waiter) {
	m := batch[0].s.m
	x, err := tensor.New(len(batch), 1)
	if err != nil {
		for _, r := range batch {
			r.err = err
		}
		return
	}
	rows := make([]row, len(batch))
	for i, r := range batch {
		x.Data()[i] = float32(r.token)
		r.s.turns.move(len(r.s.tokens), 1)
		rows[i] = row{r.s.turns, r.s.caches}
	}
	t := g.tape
	t.Reset()
	h := m.scores(t, m.forward(t, t.Const(x), rows, m.adapter))
	if err := t.Err(); err != nil {
		for _, r := range batch {
			r.s.cut(len(r.s.tokens))
			r.err = err
		}
		return
	}
	n := len(h.Data()) / len(batch)
	for i, r := range batch {
		r.s.tokens = append(r.s.tokens, r.token)
		r.s.scores = append(r.s.scores[:0], h.Data()[i*n:(i+1)*n]...)
		r.scores = r.s.scores
	}
}

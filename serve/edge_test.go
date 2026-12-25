package serve

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// oddSet is a data set whose batches come from a function.
type oddSet struct {
	n     int
	batch func(indices []int) (data.Batch, error)
}

func (o oddSet) Len() int                                { return o.n }
func (o oddSet) Batch(indices []int) (data.Batch, error) { return o.batch(indices) }

// rowsOf returns a batch of n rows with the given shape after the first dimension.
func rowsOf(n int, shape ...int) data.Batch {
	x, err := tensor.New(append([]int{n}, shape...)...)
	if err != nil {
		panic(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i % 7)
	}
	return data.Batch{X: x}
}

// Data sets that break, give too few rows, change their shape or have samples without a shape.
func TestOddData(t *testing.T) {
	calls := 0
	for name, batch := range map[string]func([]int) (data.Batch, error){
		"error":     func([]int) (data.Batch, error) { return data.Batch{}, errors.New("disk on fire") },
		"few rows":  func([]int) (data.Batch, error) { x, _ := tensor.New(2); return data.Batch{X: x}, nil },
		"scalars":   func(i []int) (data.Batch, error) { x, _ := tensor.New(len(i)); return data.Batch{X: x}, nil },
		"no sample": func([]int) (data.Batch, error) { x, _ := tensor.New(); return data.Batch{X: x}, nil },
		"shapes": func(i []int) (data.Batch, error) {
			if calls++; calls > 1 {
				return rowsOf(len(i), 3), nil
			}
			return rowsOf(len(i), 2), nil
		},
	} {
		calls = 0
		if _, err := NewDrift(oddSet{200, batch}, 100); err == nil {
			t.Errorf("drift, %s: no error", name)
		}
		calls = 0
		if _, err := NewLimits(oddSet{200, batch}, 0); err == nil {
			t.Errorf("limits, %s: no error", name)
		}
	}
	x, _ := tensor.New(200, 2)
	x.Data()[5] = float32(math.NaN())
	set, _ := data.Unlabeled(x)
	if _, err := NewDrift(set, 100); err == nil {
		t.Error("drift with NaN: no error")
	}
}

// The batcher without its goroutine, so that the tests decide what arrives when.
func TestCollect(t *testing.T) {
	n := network(t, []int{2}, nil, nn.Dense(1))
	ctx := context.Background()
	one := func() request {
		return request{ctx: ctx, x: []float32{1, 2}, answer: make(chan answer, 1)}
	}
	for _, wait := range []time.Duration{0, time.Hour} {
		b := &Batcher{n: n, cfg: Config{BatchSize: 4, Wait: wait}, queue: make(chan request, 4)}
		b.queue <- one()
		close(b.queue)
		if got := b.collect(one()); len(got) != 2 {
			t.Errorf("wait %v: %d requests", wait, len(got))
		}
	}
	b := &Batcher{n: n, cfg: Config{BatchSize: 4, Wait: time.Millisecond}, queue: make(chan request, 4)}
	if got := b.collect(one()); len(got) != 1 {
		t.Errorf("late: %d requests", len(got))
	}
	// Nobody waits any more.
	gone, cancel := context.WithCancel(ctx)
	cancel()
	r := one()
	r.ctx = gone
	b.compute(nil, []request{r})
	if len(r.answer) != 0 {
		t.Error("an answer for nobody")
	}
	// A sample of the wrong size.
	r = one()
	r.x = []float32{1}
	b.compute(nil, []request{r})
	if a := <-r.answer; a.err == nil {
		t.Error("a sample of the wrong size")
	}
}

func TestHTTPEdges(t *testing.T) {
	n := constant(t, 1)
	if _, err := NewHandler(n, Config{Queue: -1}); err == nil {
		t.Error("NewHandler with a negative queue")
	}
	if _, err := start(Model{}, Config{}); err == nil {
		t.Error("start without a network")
	}
	w := httptest.NewRecorder()
	reply(w, http.StatusOK, math.NaN())
	if w.Code != http.StatusInternalServerError {
		t.Errorf("NaN: %d", w.Code)
	}
	// The caller has gone before the answer.
	h := handler(t, n, Config{})
	gone, cancel := context.WithCancel(context.Background())
	cancel()
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{"input": [1, 2]}`)).WithContext(gone))
	if w.Code != http.StatusGatewayTimeout {
		t.Errorf("gone: %d", w.Code)
	}
}

func TestObserveEdges(t *testing.T) {
	ctx := context.Background()
	n := network(t, []int{1}, nil, nn.Dense(1))
	for _, p := range n.Params() {
		clear(p.Value.Data())
		if p.Value.Dims() == 2 {
			p.Value.Data()[0] = 3e38
		}
	}
	current := &running{Model: Model{Network: n}}
	x, _ := tensor.FromSlice([]float32{10}, 1)
	// A candidate that is too busy.
	busy := &running{Model: Model{Network: n}, b: &Batcher{n: n, queue: make(chan request)}}
	tr := &trial{model: busy}
	tr.observe(ctx, x, busy, current, []float32{1})
	// A candidate whose answer is not finite.
	b, err := NewBatcher(n, Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	huge := &running{Model: Model{Network: n}, b: b}
	tr2 := &trial{model: huge}
	tr2.observe(ctx, x, huge, current, []float32{1})
	if r1, r2 := tr.report(), tr2.report(); r1.Skipped != 1 || r2.Failures != 1 {
		t.Errorf("skipped %d, failures %d", r1.Skipped, r2.Failures)
	}
}

func TestCorrectionThatCannotBeWritten(t *testing.T) {
	f, err := NewFeedback(2, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.FromSlice([]float32{float32(math.NaN())}, 1)
	id := f.remember(x, result{Output: []float32{1}})
	if err := f.Correct(id, "", []float32{2}); err == nil {
		t.Error("an input that is not a number")
	}
}

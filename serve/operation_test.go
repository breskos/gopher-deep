package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// constant returns a network with two labels that always chooses class.
func constant(t *testing.T, class int) *nn.Network {
	t.Helper()
	n := network(t, []int{2}, []string{"no", "yes"}, nn.Dense(2))
	for _, p := range n.Params() {
		clear(p.Value.Data())
		if p.Value.Dims() == 1 {
			p.Value.Data()[class] = 1
		}
	}
	return n
}

func handler(t *testing.T, n *nn.Network, cfg Config) *Handler {
	t.Helper()
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.DiscardHandler)
	}
	h, err := NewHandler(n, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(h.Close)
	return h
}

func ask(h *Handler, path, body string) (int, map[string]any) {
	w := httptest.NewRecorder()
	method := http.MethodPost
	if body == "" {
		method = http.MethodGet
	}
	h.ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader(body)))
	var out map[string]any
	if json.Unmarshal(w.Body.Bytes(), &out) != nil {
		out = map[string]any{"text": w.Body.String()}
	}
	return w.Code, out
}

// Swapping under load loses no request, and every answer fits its version.
func TestSwapUnderLoad(t *testing.T) {
	h := handler(t, constant(t, 0), Config{Version: "no", Queue: 10000})
	stop := make(chan struct{})
	var wg sync.WaitGroup
	var answers atomic.Int64
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				status, got := ask(h, "/predict", `{"inputs": [[1, 2], [3, 4]]}`)
				if status != 200 {
					t.Errorf("%d %v", status, got)
					return
				}
				for _, r := range got["results"].([]any) {
					if r := r.(map[string]any); r["label"] != r["version"] {
						t.Errorf("the answer %v", r)
						return
					}
				}
				answers.Add(1)
			}
		}()
	}
	for i := range 60 {
		name := []string{"yes", "no"}[i%2]
		if err := h.Swap(Model{Network: constant(t, 1-i%2), Version: name}); err != nil {
			t.Error(err)
		}
		switch i % 3 {
		case 0:
			if err := h.Rollback(); err != nil {
				t.Error(err)
			}
		case 1:
			if err := h.Try(Model{Network: constant(t, 1), Version: "yes"}, 0.5); err != nil {
				t.Error(err)
			}
			time.Sleep(time.Millisecond)
			if err := h.Promote(); err != nil {
				t.Error(err)
			}
		}
	}
	close(stop)
	wg.Wait()
	h.Close()
	if answers.Load() == 0 {
		t.Error("no answers")
	}
	if status, _ := ask(h, "/predict", `{"input": [1, 2]}`); status != 503 {
		t.Errorf("after Close: %d", status)
	}
}

func TestSwapAndRollback(t *testing.T) {
	var log bytes.Buffer
	h := handler(t, constant(t, 0), Config{Version: "v1", Logger: slog.New(slog.NewTextHandler(&log, nil))})
	if err := h.Rollback(); !errors.Is(err, ErrNoModel) {
		t.Errorf("rollback without a swap: %v", err)
	}
	if err := h.Promote(); !errors.Is(err, ErrNoModel) {
		t.Errorf("promote without a candidate: %v", err)
	}
	broken := constant(t, 0)
	broken.Params()[0].Value.Data()[0] = float32(math.NaN())
	for name, n := range map[string]*nn.Network{
		"none": nil, "NaN": broken, "other input": network(t, []int{3}, nil, nn.Dense(2)), "other output": network(t, []int{2}, nil, nn.Dense(3)),
	} {
		if err := h.Swap(Model{Network: n}); err == nil {
			t.Errorf("%s: Swap gives no error", name)
		}
		if err := h.Try(Model{Network: n}, 0); err == nil {
			t.Errorf("%s: Try gives no error", name)
		}
	}
	if h.Version() != "v1" {
		t.Errorf("a refused model is in use: %s", h.Version())
	}
	if err := h.Swap(Model{Network: constant(t, 1), Version: "v2"}); err != nil {
		t.Fatal(err)
	}
	if _, got := ask(h, "/predict", `{"input": [1, 2]}`); got["label"] != "yes" || got["version"] != "v2" {
		t.Errorf("after Swap: %v", got)
	}
	if err := h.Rollback(); err != nil {
		t.Fatal(err)
	}
	if _, got := ask(h, "/predict", `{"input": [1, 2]}`); got["label"] != "no" || got["version"] != "v1" {
		t.Errorf("after Rollback: %v", got)
	}
	if _, got := ask(h, "/info", ""); got["version"] != "v1" {
		t.Errorf("info: %v", got)
	}
	for _, s := range []string{"model refused", "model swapped", "model rolled back"} {
		if !strings.Contains(log.String(), s) {
			t.Errorf("%q is not in the log:\n%s", s, &log)
		}
	}
	h.Close()
	for name, err := range map[string]error{
		"Swap": h.Swap(Model{Network: constant(t, 1)}), "Try": h.Try(Model{Network: constant(t, 1)}, 0), "Promote": h.Promote(), "Rollback": h.Rollback(),
	} {
		if !errors.Is(err, ErrClosed) {
			t.Errorf("%s after Close: %v", name, err)
		}
	}
}

func TestSwapIfBetter(t *testing.T) {
	x, _ := tensor.New(50, 2)
	classes := make([]int, 50)
	for i := range 40 {
		classes[i] = 1
	}
	held, _ := data.Classification(x, classes)
	h := handler(t, constant(t, 0), Config{Version: "v1"})
	ctx := context.Background()
	if c, ok, err := h.SwapIfBetter(ctx, Model{Network: constant(t, 1), Version: "v2"}, held); err != nil || !ok || c.Candidate != 0.8 || h.Version() != "v2" {
		t.Errorf("%+v %v %v, now %s", c, ok, err, h.Version())
	}
	if c, ok, err := h.SwapIfBetter(ctx, Model{Network: constant(t, 0), Version: "v3"}, held); err != nil || ok || c == nil || h.Version() != "v2" {
		t.Errorf("a worse one: %+v %v %v, now %s", c, ok, err, h.Version())
	}
	if _, ok, err := h.SwapIfBetter(ctx, Model{}, held); err == nil || ok {
		t.Error("no error without a network")
	}
}

// wait repeats until f is true.
func wait(t *testing.T, f func() bool) {
	t.Helper()
	for range 2000 {
		if f() {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("it never happened")
}

func TestTrial(t *testing.T) {
	h := handler(t, constant(t, 0), Config{Version: "v1"})
	if _, ok := h.Trial(); ok {
		t.Error("a trial without a candidate")
	}
	for _, share := range []float64{-1, 1.1, math.NaN()} {
		if err := h.Try(Model{Network: constant(t, 1)}, share); err == nil {
			t.Errorf("share %g: no error", share)
		}
	}
	report := func(samples int) (r Trial) {
		wait(t, func() bool { r, _ = h.Trial(); return r.Samples == samples })
		return r
	}
	if err := h.Try(Model{Network: constant(t, 1), Version: "v2"}, 0); err != nil {
		t.Fatal(err)
	}
	for i := range 25 {
		if _, got := ask(h, "/predict", fmt.Sprintf(`{"input": [%d, 2]}`, i)); got["version"] != "v1" {
			t.Fatalf("the candidate answers: %v", got)
		}
		report(i + 1)
	}
	r := report(25)
	if r.Version != "v2" || r.Agreement != 0 || r.Difference != 1 || len(r.Examples) != examples || r.Failures+r.Skipped != 0 {
		t.Errorf("%+v", r)
	}
	if e := r.Examples[examples-1]; e.Current != "no" || e.Candidate != "yes" || e.Input[0] != 24 {
		t.Errorf("last example: %+v", e)
	}
	if _, got := ask(h, "/metrics", ""); !strings.Contains(got["text"].(string), "gopherdeep_candidate_agreement 0\n") {
		t.Error(got["text"])
	}

	// The candidate answers everything, and the current model is compared.
	if err := h.Try(Model{Network: constant(t, 1), Version: "v2"}, 1); err != nil {
		t.Fatal(err)
	}
	if _, got := ask(h, "/predict", `{"input": [1, 2]}`); got["version"] != "v2" {
		t.Errorf("the candidate does not answer: %v", got)
	}
	if e := report(1).Examples[0]; e.Current != "no" || e.Candidate != "yes" {
		t.Errorf("example: %+v", e)
	}
	if err := h.Promote(); err != nil || h.Version() != "v2" {
		t.Errorf("promoted %s, %v", h.Version(), err)
	}
	if err := h.Rollback(); err != nil || h.Version() != "v1" {
		t.Errorf("rolled back to %s, %v", h.Version(), err)
	}

	// Without labels there is no agreement.
	values := handler(t, network(t, []int{2}, nil, nn.Dense(1)), Config{})
	if err := values.Try(Model{Network: network(t, []int{2}, nil, nn.Dense(1))}, 0); err != nil {
		t.Fatal(err)
	}
	ask(values, "/predict", `{"input": [1, 2]}`)
	wait(t, func() bool { r, _ = values.Trial(); return r.Samples == 1 })
	if !math.IsNaN(r.Agreement) || r.Difference != 0 {
		t.Errorf("values: %+v", r)
	}
	values.StopTrial()
	values.StopTrial()
	if _, ok := values.Trial(); ok {
		t.Error("the trial goes on")
	}
}

// sometimes panics for inputs above zero.
type sometimes struct{ panics bool }

func (*sometimes) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }
func (s *sometimes) Forward(_ *grad.Tape, x *grad.Var) *grad.Var {
	if s.panics && x.Data()[0] > 0 {
		panic("oops")
	}
	return x
}

// A candidate that fails is never noticed by the caller.
func TestFailingCandidate(t *testing.T) {
	for _, share := range []float64{0, 1} {
		h := handler(t, network(t, []int{2}, nil, &sometimes{}), Config{Version: "v1"})
		if err := h.Try(Model{Network: network(t, []int{2}, nil, &sometimes{panics: true}), Version: "v2"}, share); err != nil {
			t.Fatal(err)
		}
		if status, got := ask(h, "/predict", `{"input": [1, 2]}`); status != 200 || got["version"] != "v1" {
			t.Errorf("share %g: %d %v", share, status, got)
		}
		wait(t, func() bool { r, _ := h.Trial(); return r.Failures == 1 && r.Samples == 0 })
	}
}

func TestLimits(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{0, 5, 10, 5}, 2, 2)
	set, _ := data.Classification(x, []int{0, 1})
	l, err := NewLimits(set, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	row := func(v ...float32) *tensor.Tensor { r, _ := tensor.FromSlice(v, len(v)); return r }
	for _, ok := range []*tensor.Tensor{row(0, 5), row(-5, 5), row(15, 5)} {
		if err := l.Check(ok); err != nil {
			t.Error(err)
		}
	}
	for _, bad := range []*tensor.Tensor{row(-5.1, 5), row(16, 5), row(1, 6), row(float32(math.NaN()), 5), row(1), nil} {
		if err := l.Check(bad); !errors.Is(err, ErrStrange) {
			t.Errorf("%v: %v", bad, err)
		}
	}
	h := handler(t, constant(t, 0), Config{Limits: l})
	if status, got := ask(h, "/predict", `{"input": [99, 5]}`); status != 422 || !strings.Contains(got["error"].(string), "column 0 is 99, allowed is -5 to 15") {
		t.Errorf("%d %v", status, got)
	}
	if _, got := ask(h, "/metrics", ""); !strings.Contains(got["text"].(string), "gopherdeep_strange_total 1\n") {
		t.Error(got["text"])
	}

	// Images have one pair of limits per channel.
	images, _ := data.Classification(rows(t, rand.New(rand.NewPCG(1, 1)), 10, 0, 2, 3, 3), make([]int, 10))
	if l, err = NewLimits(images, 0); err != nil || len(l.low) != 2 {
		t.Fatalf("%+v %v", l, err)
	}
	image, _ := tensor.New(2, 3, 3)
	if err := l.Check(image); err != nil {
		t.Error(err)
	}
	image.Data()[17] = 100
	if err := l.Check(image); !errors.Is(err, ErrStrange) || !strings.Contains(err.Error(), "column 1") {
		t.Error(err)
	}
	x.Data()[0] = float32(math.NaN())
	for name, f := range map[string]func() error{
		"no data": func() error { _, err := NewLimits(nil, 0); return err }, "margin": func() error { _, err := NewLimits(images, -1); return err },
		"NaN": func() error { _, err := NewLimits(set, 0); return err },
	} {
		if f() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestFeedback(t *testing.T) {
	var file bytes.Buffer
	f, err := NewFeedback(3, &file)
	if err != nil {
		t.Fatal(err)
	}
	h := handler(t, constant(t, 0), Config{Version: "v1", Feedback: f})
	id := func() string { _, got := ask(h, "/predict", `{"input": [1, 2]}`); return got["id"].(string) }
	old, a, b, c := id(), id(), id(), id()
	correct := func(id, rest string, want int) {
		t.Helper()
		if status, got := ask(h, "/feedback", fmt.Sprintf(`{"id": %q%s}`, id, rest)); status != want {
			t.Errorf("%s: %d %v, want %d", rest, status, got, want)
		}
	}
	correct(old, `, "label": "yes"`, 404) // only the last three are kept
	correct(a, `, "label": "maybe"`, 400)
	correct(a, ``, 400)
	correct(a, `, "target": [1, 2]`, 400)
	correct(a, `, "x": 1`, 400)
	correct(a, `, "label": "yes"`, 204)
	correct(a, `, "label": "yes"`, 404) // only once
	correct(b, `, "label": "no"`, 204)
	if share, n := f.Accuracy("v1"); share != 0.5 || n != 2 {
		t.Errorf("accuracy %g of %d", share, n)
	}
	if share, n := f.Accuracy("v2"); !math.IsNaN(share) || n != 0 {
		t.Errorf("another version: %g of %d", share, n)
	}
	if _, got := ask(h, "/metrics", ""); !strings.Contains(got["text"].(string), "gopherdeep_live_accuracy 0.5\n") {
		t.Error(got["text"])
	}
	f.w = failing{}
	correct(c, `, "label": "no"`, 500)
	f.w = nil
	correct(c, `, "label": "no"`, 204) // it can be sent again

	list, err := ReadCorrections(&file)
	if err != nil || len(list) != 2 || list[0].Label != "yes" || list[0].Predicted != "no" || list[0].Version != "v1" || list[0].Input[1] != 2 || list[0].Time.IsZero() {
		t.Fatalf("%+v %v", list, err)
	}
	set, err := CorrectionSet(list, []int{2}, []string{"no", "yes"})
	if err != nil {
		t.Fatal(err)
	}
	if batch, err := set.Batch([]int{0, 1}); err != nil || batch.Classes[0] != 1 || batch.Classes[1] != 0 {
		t.Errorf("%+v %v", batch, err)
	}
	for name, g := range map[string]func() error{
		"keep":   func() error { _, err := NewFeedback(0, nil); return err },
		"none":   func() error { _, err := CorrectionSet(nil, []int{2}, nil); return err },
		"label":  func() error { _, err := CorrectionSet(list, []int{2}, []string{"no"}); return err },
		"target": func() error { _, err := CorrectionSet(list, []int{2}, nil); return err },
		"shape":  func() error { _, err := CorrectionSet(list, []int{3}, []string{"no", "yes"}); return err },
		"lines":  func() error { _, err := ReadCorrections(strings.NewReader("{} nonsense")); return err },
	} {
		if g() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestFeedbackWithTargets(t *testing.T) {
	var file bytes.Buffer
	f, _ := NewFeedback(3, &file)
	h := handler(t, network(t, []int{2}, nil, nn.Dense(1)), Config{Feedback: f})
	_, got := ask(h, "/predict", `{"input": [1, 2]}`)
	id := got["id"].(string)
	if f.Correct(id, "yes", nil) == nil || f.Correct(id, "", []float32{1, 2}) == nil || f.Correct(id, "", []float32{float32(math.NaN())}) == nil {
		t.Error("no error for a wrong correction")
	}
	if err := f.Correct(id, "", []float32{7}); err != nil {
		t.Fatal(err)
	}
	list, err := ReadCorrections(&file)
	if err != nil {
		t.Fatal(err)
	}
	set, err := CorrectionSet(list, []int{2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := set.Batch([]int{0}); err != nil || b.Y.Data()[0] != 7 {
		t.Errorf("%+v %v", b, err)
	}
}

type failing struct{}

func (failing) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestHistogram(t *testing.T) {
	h := handler(t, constant(t, 0), Config{Version: "a\"b\\"})
	for range 3 {
		ask(h, "/predict", `{"input": [1, 2]}`)
	}
	_, got := ask(h, "/metrics", "")
	for _, s := range []string{
		"gopherdeep_request_duration_seconds_bucket{le=\"10\"} 3\n", "gopherdeep_request_duration_seconds_bucket{le=\"+Inf\"} 3\n",
		"gopherdeep_request_duration_seconds_count 3\n", `gopherdeep_model{version="a\"b\\"} 1`,
	} {
		if !strings.Contains(got["text"].(string), s) {
			t.Errorf("%q is missing in\n%s", s, got["text"])
		}
	}
}

func TestListenAndServe(t *testing.T) {
	s := &slow{}
	n := network(t, []int{1}, nil, s)
	h := handler(t, n, Config{})
	s.started, s.free = make(chan struct{}, 10), make(chan struct{})
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := l.Addr().String()
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	if err := ListenAndServe(ctx, address, h); err == nil {
		t.Error("no error for an address in use")
	}
	_ = l.Close()
	ended := make(chan error, 1)
	go func() { ended <- ListenAndServe(ctx, address, h) }()
	get := func() int {
		r, err := http.Get("http://" + address + "/ready")
		if err != nil {
			return 0
		}
		defer func() { _ = r.Body.Close() }()
		_, _ = io.Copy(io.Discard, r.Body)
		return r.StatusCode
	}
	wait(t, func() bool { return get() == 200 })
	// A request that has begun gets its answer although the server stops.
	status := make(chan int, 1)
	go func() {
		r, err := http.Post("http://"+address+"/predict", "application/json", strings.NewReader(`{"input": [1]}`))
		if err != nil {
			t.Error(err)
			status <- 0
			return
		}
		_ = r.Body.Close()
		status <- r.StatusCode
	}()
	<-s.started
	stop()
	wait(t, h.draining.Load)
	if code, _ := ask(h, "/ready", ""); code != 503 {
		t.Errorf("ready while stopping: %d", code)
	}
	if code, _ := ask(h, "/health", ""); code != 200 {
		t.Errorf("health while stopping: %d", code)
	}
	close(s.free)
	if got := <-status; got != 200 {
		t.Errorf("open request: %d", got)
	}
	if err := <-ended; err != nil {
		t.Error(err)
	}
}

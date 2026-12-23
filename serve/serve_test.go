package serve

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func network(t *testing.T, input []int, labels []string, layers ...nn.Layer) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Labels: labels, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// slow waits in Forward and remembers the batch sizes.
type slow struct {
	mu      sync.Mutex
	started chan struct{}
	free    chan struct{}
	sizes   []int
	panics  bool
}

func (*slow) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }
func (s *slow) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if s.started == nil {
		return x // the trial run of nn.New
	}
	s.mu.Lock()
	s.sizes = append(s.sizes, x.Dim(0))
	s.mu.Unlock()
	s.started <- struct{}{}
	<-s.free
	if s.panics {
		panic("oops")
	}
	return x
}

func TestBatcherGivesTheSameAnswers(t *testing.T) {
	n := network(t, []int{3}, nil, nn.Dense(16), nn.Tanh(), nn.Dense(2))
	b, err := NewBatcher(n, Config{BatchSize: 8, Wait: time.Millisecond, Workers: 2})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			x, _ := tensor.FromSlice([]float32{float32(i), 1, -float32(i) / 7}, 3)
			want, _ := n.Predict(x)
			if got, err := b.Predict(context.Background(), x); err != nil || !slices.Equal(got, want) {
				t.Errorf("%d: %v %v, want %v", i, got, err, want)
			}
		}()
	}
	wg.Wait()
	b.Close()
	b.Close()
	x, _ := tensor.New(3)
	if _, err := b.Predict(context.Background(), x); !errors.Is(err, ErrClosed) {
		t.Errorf("after Close: %v", err)
	}
	if _, err := b.Predict(context.Background(), nil); !errors.Is(err, nn.ErrShape) {
		t.Errorf("nil: %v", err)
	}
	if _, err := NewBatcher(nil, Config{}); err == nil {
		t.Error("no error without a network")
	}
	if _, err := NewBatcher(n, Config{Queue: -1}); err == nil {
		t.Error("no error for a negative queue")
	}
}

func TestBatcherCollectsAndLimits(t *testing.T) {
	s := &slow{}
	n := network(t, []int{1}, nil, s)
	s.started, s.free = make(chan struct{}, 10), make(chan struct{})
	b, err := NewBatcher(n, Config{BatchSize: 3, Queue: 5})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.New(1)
	var wg sync.WaitGroup
	ask := func(ctx context.Context, want error) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := b.Predict(ctx, x); !errors.Is(err, want) {
				t.Errorf("got %v, want %v", err, want)
			}
		}()
	}
	ask(context.Background(), nil)
	<-s.started // computes, so the following ones wait
	ctx, cancel := context.WithCancel(context.Background())
	ask(ctx, context.Canceled)
	for range 4 {
		ask(context.Background(), nil)
	}
	for len(b.queue) < 5 {
		time.Sleep(time.Millisecond)
	}
	if _, err := b.Predict(context.Background(), x); !errors.Is(err, ErrBusy) {
		t.Errorf("full queue: %v", err)
	}
	cancel()
	close(s.free)
	wg.Wait()
	b.Close()
	// The canceled one is left out.
	total := 0
	for _, k := range s.sizes {
		total += k
	}
	if total != 5 || slices.Max(s.sizes) < 2 {
		t.Errorf("batches of %v", s.sizes)
	}
}

func post(t *testing.T, url, body string) (int, map[string]any) {
	t.Helper()
	r, err := http.Post(url+"/predict", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Body.Close() }()
	var out map[string]any
	if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return r.StatusCode, out
}

func TestHandler(t *testing.T) {
	n := network(t, []int{2}, []string{"no", "yes"}, nn.Dense(2))
	if err := n.SetTemperature(2); err != nil {
		t.Fatal(err)
	}
	h, err := NewHandler(n, Config{BatchSize: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	server := httptest.NewServer(h)
	defer server.Close()

	x, _ := tensor.FromSlice([]float32{1, -2}, 2)
	want, _ := n.Scores(x)
	label, _ := n.Classify(x)
	status, got := post(t, server.URL, `{"input": [1, -2]}`)
	if status != 200 || got["label"] != label || math.Abs(got["scores"].(map[string]any)["yes"].(float64)-float64(want["yes"])) > 1e-6 {
		t.Errorf("%d %v, want %s %v", status, got, label, want)
	}
	if status, got = post(t, server.URL, `{"inputs": [[1, -2], [0, 0]]}`); status != 200 || len(got["results"].([]any)) != 2 {
		t.Errorf("%d %v", status, got)
	}
	for body, want := range map[string]int{
		`{"input": [1]}`: 400, `{"inputs": []}`: 400, `{}`: 400, `{"x": 1}`: 400, `nonsense`: 400, `{"input": [1, 1e99]}`: 400,
		`{"inputs": [[1,2],[1,2],[1,2],[1,2],[1,2]]}`:      400,
		`{"input": [` + strings.Repeat("1,", 5000) + `1]}`: 413,
	} {
		if status, got := post(t, server.URL, body); status != want || got["error"] == "" {
			t.Errorf("%.40s: %d %v, want %d", body, status, got, want)
		}
	}
	get := func(path string) string {
		r, err := http.Get(server.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = r.Body.Close() }()
		b, err := io.ReadAll(r.Body)
		if err != nil || r.StatusCode != 200 {
			t.Errorf("%s: %d %v", path, r.StatusCode, err)
		}
		return string(b)
	}
	if s := get("/metrics"); !strings.Contains(s, "gopherdeep_requests_total 10\n") || !strings.Contains(s, "gopherdeep_failures_total 8\n") || !strings.Contains(s, "gopherdeep_samples_total 3\n") {
		t.Error(s)
	}
	if s := get("/info"); !strings.Contains(s, `"labels":["no","yes"]`) {
		t.Error(s)
	}
	get("/health")
	if r, err := http.Get(server.URL + "/predict"); err != nil || r.StatusCode != 405 {
		t.Errorf("GET /predict: %v %v", r, err)
	} else {
		_ = r.Body.Close()
	}
}

// Bad samples and broken layers do not disturb other requests or the server.
func TestFailuresAreIsolated(t *testing.T) {
	n := network(t, []int{2}, nil, nn.Embedding(5, 3), nn.Flatten())
	h, err := NewHandler(n, Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	good, _ := tensor.FromSlice([]float32{1, 2}, 2)
	bad, _ := tensor.FromSlice([]float32{1, 9}, 2)
	tape := grad.NewTape(grad.NoGrad())
	batch := []request{
		{context.Background(), good.Data(), make(chan answer, 1)}, {context.Background(), bad.Data(), make(chan answer, 1)},
	}
	h.current.b.compute(tape, batch)
	if a := <-batch[0].answer; a.err != nil || len(a.y) != 6 {
		t.Errorf("good sample: %v", a)
	}
	if a := <-batch[1].answer; a.err == nil {
		t.Error("no error for the bad sample")
	}

	s := &slow{panics: true}
	broken := network(t, []int{1}, nil, s)
	s.started, s.free = make(chan struct{}, 10), make(chan struct{})
	close(s.free)
	h2, err := NewHandler(broken, Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer h2.Close()
	server := httptest.NewServer(h2)
	defer server.Close()
	for range 2 {
		if status, got := post(t, server.URL, `{"input": [1]}`); status != 500 {
			t.Errorf("panic: %d %v", status, got)
		}
	}
	nan := network(t, []int{1}, nil, nn.Dense(1))
	nan.Params()[0].Value.Data()[0] = float32(math.NaN())
	h3, err := NewHandler(nan, Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer h3.Close()
	w := httptest.NewRecorder()
	h3.ServeHTTP(w, httptest.NewRequest("POST", "/predict", strings.NewReader(`{"input": [1]}`)))
	if w.Code != 500 || !strings.Contains(w.Body.String(), "not finite") {
		t.Errorf("NaN: %d %s", w.Code, w.Body)
	}
}

func rows(t *testing.T, rng *rand.Rand, n int, shift float64, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(append([]int{n}, shape...)...)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
		if i%shape[len(shape)-1] == 1 {
			x.Data()[i] += float32(shift)
		}
	}
	return x
}

func TestDrift(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	set, _ := data.Classification(rows(t, rng, 3000, 0, 3), make([]int, 3000))
	d, err := NewDrift(set, 500)
	if err != nil {
		t.Fatal(err)
	}
	if c := d.Worst(); !math.IsNaN(c.Change) {
		t.Errorf("without samples: %+v", c)
	}
	observe := func(shift float64) {
		x := rows(t, rng, 1500, shift, 3)
		for i := range 1500 {
			row, _ := x.Row(i)
			d.Observe(row)
		}
	}
	observe(0)
	if c := d.Worst(); !(c.Change < 0.1) {
		t.Errorf("the same data changes by %+v", c)
	}
	observe(1)
	if c := d.Changes(); c[0].Column != 1 || !(c[0].Change > 0.25) || !(c[1].Change < 0.1) {
		t.Errorf("shifted data: %+v", c)
	}
	observe(0)
	if c := d.Worst(); !(c.Change < 0.15) {
		t.Errorf("back to normal: %+v", c)
	}
	wrong, _ := tensor.New(2)
	d.Observe(wrong)
	d.Observe(nil)

	// Images are compared by the mean of their channels; constants are fine.
	images, _ := data.Classification(rows(t, rng, 200, 0, 2, 4, 4), make([]int, 200))
	if d, err = NewDrift(images, 100); err != nil || len(d.Changes()) != 2 {
		t.Errorf("images: %v", err)
	}
	zeros, _ := tensor.New(200, 2)
	constant, _ := data.Classification(zeros, make([]int, 200))
	if d, err = NewDrift(constant, 100); err != nil {
		t.Fatal(err)
	}
	for range 200 {
		d.Observe(wrong)
	}
	if c := d.Worst(); !(c.Change < 0.01) {
		t.Errorf("constant: %+v", c)
	}
	if _, err := NewDrift(nil, 500); err == nil {
		t.Error("no error without data")
	}

	h, err := NewHandler(network(t, []int{2}, nil, nn.Dense(1)), Config{Drift: d})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("POST", "/predict", strings.NewReader(`{"input": [0, 0]}`)))
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
	if d.count != 201 || !strings.Contains(w.Body.String(), "gopherdeep_drift ") {
		t.Errorf("%d samples, %s", d.count, w.Body)
	}
}

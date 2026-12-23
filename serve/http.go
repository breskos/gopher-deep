package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Handler answers predictions over HTTP:
//
//	POST /predict  {"input": [5.1, 3.5, 1.4, 0.2]}
//	               {"output": [...], "label": "iris", "scores": {"iris": 0.98, ...}}
//	GET  /info     input, output and labels of the network
//	GET  /health   200 while the server works
//	GET  /metrics  counters in the format of Prometheus
//
// Instead of "input", "inputs" holds several samples; the answer then is
// {"results": [...]}. The values of a sample are one list, whatever the shape of
// the input. label and scores exist only for networks with one label per sample.
//
// It has no login and no encryption. Put it behind a server that has, before you
// open it to the internet.
type Handler struct {
	b     *Batcher
	mux   *http.ServeMux
	size  int
	drift *Drift

	requests, failures, samples, nanoseconds atomic.Int64
}

// NewHandler returns a Handler for a network. Close it to release its goroutine.
func NewHandler(n *nn.Network, cfg Config) (*Handler, error) {
	b, err := NewBatcher(n, cfg)
	if err != nil {
		return nil, err
	}
	size, err := tensor.Size(n.Input())
	if err != nil {
		return nil, err
	}
	h := &Handler{b: b, mux: http.NewServeMux(), size: size, drift: cfg.Drift}
	if h.b.cfg.MaxBody == 0 {
		h.b.cfg.MaxBody = 1024 + 32*int64(size)*int64(b.cfg.BatchSize)
	}
	h.mux.HandleFunc("POST /predict", h.predict)
	h.mux.HandleFunc("GET /info", h.info)
	h.mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, "ok\n") })
	h.mux.HandleFunc("GET /metrics", h.metrics)
	return h, nil
}

// Close ends the Batcher. Shut down the HTTP server first.
func (h *Handler) Close() { h.b.Close() }

// ServeHTTP answers a request.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) { h.mux.ServeHTTP(w, r) }

type input struct {
	Input  []float32   `json:"input"`
	Inputs [][]float32 `json:"inputs"`
}

type result struct {
	Output []float32          `json:"output"`
	Label  string             `json:"label,omitempty"`
	Scores map[string]float64 `json:"scores,omitempty"`
}

func reply(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil { // NaN in the outputs
		status, b = http.StatusInternalServerError, []byte(`{"error":"the network returned values that are not finite"}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(append(b, '\n'))
}

func (h *Handler) fail(w http.ResponseWriter, status int, err error) {
	h.failures.Add(1)
	reply(w, status, map[string]string{"error": err.Error()})
}

func (h *Handler) predict(w http.ResponseWriter, r *http.Request) {
	h.requests.Add(1)
	start := time.Now()
	defer func() { h.nanoseconds.Add(int64(time.Since(start))) }()
	var in input
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, h.b.cfg.MaxBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		status := http.StatusBadRequest
		if tooLarge := new(http.MaxBytesError); errors.As(err, &tooLarge) {
			status = http.StatusRequestEntityTooLarge
		}
		h.fail(w, status, fmt.Errorf("invalid request: %w", err))
		return
	}
	single := in.Inputs == nil
	if single {
		in.Inputs = [][]float32{in.Input}
	}
	if len(in.Inputs) == 0 || len(in.Inputs) > h.b.cfg.BatchSize {
		h.fail(w, http.StatusBadRequest, fmt.Errorf("a request needs 1 to %d samples, got %d", h.b.cfg.BatchSize, len(in.Inputs)))
		return
	}
	for i, x := range in.Inputs {
		if len(x) != h.size {
			h.fail(w, http.StatusBadRequest, fmt.Errorf("sample %d has %d values, the network expects %d", i, len(x), h.size))
			return
		}
	}
	results, err := h.all(r.Context(), in.Inputs)
	if err != nil {
		status := http.StatusBadRequest // for example a token that does not exist
		switch {
		case errors.Is(err, ErrBusy), errors.Is(err, ErrClosed):
			status = http.StatusServiceUnavailable
			w.Header().Set("Retry-After", "1")
		case errors.Is(err, errPanic):
			status = http.StatusInternalServerError
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			status = http.StatusGatewayTimeout
		}
		h.fail(w, status, err)
		return
	}
	h.samples.Add(int64(len(results)))
	if single {
		reply(w, http.StatusOK, results[0])
		return
	}
	reply(w, http.StatusOK, map[string][]result{"results": results})
}

// all predicts several samples, which the Batcher computes together.
func (h *Handler) all(ctx context.Context, inputs [][]float32) ([]result, error) {
	results, errs := make([]result, len(inputs)), make([]error, len(inputs))
	var wg sync.WaitGroup
	for i, values := range inputs {
		x, err := tensor.FromSlice(values, h.b.n.Input()...)
		if err != nil {
			return nil, err
		}
		if h.drift != nil {
			h.drift.Observe(x)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			y, err := h.b.Predict(ctx, x)
			results[i], errs[i] = h.describe(y), err
		}()
	}
	wg.Wait()
	return results, errors.Join(errs...)
}

// describe adds label and scores to the outputs.
func (h *Handler) describe(y []float32) result {
	r := result{Output: y}
	labels := h.b.n.Labels()
	if len(labels) == 0 || len(labels) != len(y) {
		return r
	}
	best := nn.ArgMax(y)
	r.Label, r.Scores = labels[best], make(map[string]float64, len(y))
	var sum float64
	t := h.b.n.Temperature()
	for i, v := range y {
		p := math.Exp((float64(v) - float64(y[best])) / t)
		r.Scores[labels[i]] = p
		sum += p
	}
	for l := range r.Scores {
		r.Scores[l] /= sum
	}
	return r
}

func (h *Handler) info(w http.ResponseWriter, _ *http.Request) {
	n := h.b.n
	reply(w, http.StatusOK, map[string]any{"input": n.Input(), "output": n.Output(), "labels": n.Labels(), "parameters": n.NumParams()})
}

func (h *Handler) metrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	for _, m := range []struct {
		name, kind, help string
		value            float64
	}{
		{"requests_total", "counter", "Requests for predictions.", float64(h.requests.Load())},
		{"failures_total", "counter", "Requests without a prediction.", float64(h.failures.Load())},
		{"samples_total", "counter", "Predicted samples.", float64(h.samples.Load())},
		{"seconds_total", "counter", "Time for all requests.", float64(h.nanoseconds.Load()) / 1e9},
	} {
		_, _ = fmt.Fprintf(w, "# HELP gopherdeep_%s %s\n# TYPE gopherdeep_%s %s\ngopherdeep_%s %g\n", m.name, m.help, m.name, m.kind, m.name, m.value)
	}
	if h.drift != nil {
		if worst := h.drift.Worst(); !math.IsNaN(worst.Change) {
			_, _ = fmt.Fprintf(w, "# HELP gopherdeep_drift Largest change of an input column, above 0.25 is a warning.\n# TYPE gopherdeep_drift gauge\ngopherdeep_drift %g\n", worst.Change)
		}
	}
}

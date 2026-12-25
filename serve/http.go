package serve

import (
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
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Handler answers predictions over HTTP:
//
//	POST /predict   {"input": [5.1, 3.5, 1.4, 0.2]}
//	                {"output": [...], "label": "iris", "scores": {"iris": 0.98, ...}}
//	POST /feedback  {"id": "...", "label": "rose"}, only with Config.Feedback
//	GET  /info      input, output, labels and version of the network
//	GET  /health    200 while the program works
//	GET  /ready     200 while new requests are welcome, 503 after Drain
//	GET  /metrics   counters in the format of Prometheus
//
// Instead of "input", "inputs" holds several samples; the answer then is
// {"results": [...]}. The values of a sample are one list, whatever the shape of
// the input. label and scores exist only for networks with one label per sample,
// version and id only if there are any.
//
// It has no login and no encryption. Put it behind a server that has, before you
// open it to the internet.
type Handler struct {
	cfg Config
	mux *http.ServeMux
	log *slog.Logger

	mu                sync.RWMutex // protects the fields below
	current, previous *running
	trial             *trial
	closed            bool

	ending   sync.WaitGroup // models that end
	draining atomic.Bool

	requests, failures, strange, samples, nanoseconds atomic.Int64
	slower                                            [len(latencies)]atomic.Int64 // requests per range of latencies
}

// latencies are the upper limits of the histogram in seconds.
var latencies = [...]float64{0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10}

// NewHandler returns a Handler for a network. Close it to release its goroutine.
func NewHandler(n *nn.Network, cfg Config) (*Handler, error) {
	b, err := NewBatcher(n, cfg)
	if err != nil {
		return nil, err
	}
	// Size cannot fail: nn.New has checked the shape.
	size, _ := tensor.Size(n.Input())
	cfg = b.cfg // with defaults
	if cfg.MaxBody == 0 {
		cfg.MaxBody = 1024 + 32*int64(size)*int64(cfg.BatchSize)
	}
	h := &Handler{cfg: cfg, mux: http.NewServeMux(), log: cfg.Logger}
	if h.log == nil {
		h.log = slog.Default()
	}
	h.current = &running{Model: Model{Network: n, Version: cfg.Version, Drift: cfg.Drift, Limits: cfg.Limits}, b: b, size: size}
	h.mux.HandleFunc("POST /predict", h.predict)
	if cfg.Feedback != nil {
		h.mux.HandleFunc("POST /feedback", h.feedback)
	}
	h.mux.HandleFunc("GET /info", h.info)
	h.mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, "ok\n") })
	h.mux.HandleFunc("GET /ready", h.ready)
	h.mux.HandleFunc("GET /metrics", h.metrics)
	return h, nil
}

// Close ends all models after the requests that have begun. Shut down the HTTP
// server first.
func (h *Handler) Close() {
	h.mu.Lock()
	if !h.closed {
		h.closed = true
		h.stopTrial()
		h.end(h.previous)
		h.end(h.current)
	}
	h.mu.Unlock()
	h.ending.Wait()
}

// Drain makes /ready answer 503, so that load balancers send no new requests.
// Predictions still work.
func (h *Handler) Drain() { h.draining.Store(true) }

func (h *Handler) ready(w http.ResponseWriter, _ *http.Request) {
	if h.draining.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, "draining\n")
		return
	}
	_, _ = io.WriteString(w, "ready\n")
}

// ServeHTTP answers a request.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) { h.mux.ServeHTTP(w, r) }

// ListenAndServe answers requests at an address until ctx ends, with a Handler or another
// one such as that of package language. Then it calls the Drain method of h if it has one,
// answers the open requests for up to ten seconds and returns nil. It does not close h.
//
// Answers of a Handler may take up to a minute; others have no limit, because language models
// stream their answers.
func ListenAndServe(ctx context.Context, address string, h http.Handler) error {
	l, err := new(net.ListenConfig).Listen(ctx, "tcp", address)
	if err != nil {
		return err
	}
	server := &http.Server{Handler: h, ReadTimeout: 30 * time.Second, IdleTimeout: 2 * time.Minute}
	log, attrs := slog.Default(), []any{"address", l.Addr().String()}
	if s, ok := h.(*Handler); ok {
		server.WriteTimeout, log, attrs = 60*time.Second, s.log, append(attrs, "version", s.Version())
	}
	failed := make(chan error, 1)
	go func() { failed <- server.Serve(l) }()
	log.Info("server started", attrs...)
	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	if d, ok := h.(interface{ Drain() }); ok {
		d.Drain()
	}
	log.Info("server stops")
	wait, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	return server.Shutdown(wait)
}

type input struct {
	Input  []float32   `json:"input"`
	Inputs [][]float32 `json:"inputs"`
}

type result struct {
	Output []float32          `json:"output"`
	Label  string             `json:"label,omitempty"`
	Scores map[string]float64 `json:"scores,omitempty"`

	Version string `json:"version,omitempty"`
	ID      string `json:"id,omitempty"`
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
	if status >= 500 {
		h.log.Error("prediction failed", "status", status, "error", err)
	}
	reply(w, status, map[string]string{"error": err.Error()})
}

// read decodes a request and answers errors itself.
func (h *Handler) read(w http.ResponseWriter, r *http.Request, v any) bool {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, h.cfg.MaxBody))
	dec.DisallowUnknownFields()
	err := dec.Decode(v)
	if err == nil {
		return true
	}
	status := http.StatusBadRequest
	if tooLarge := new(http.MaxBytesError); errors.As(err, &tooLarge) {
		status = http.StatusRequestEntityTooLarge
	}
	h.fail(w, status, fmt.Errorf("invalid request: %w", err))
	return false
}

// count adds a request to the metrics.
func (h *Handler) count(start time.Time) {
	d := time.Since(start)
	h.requests.Add(1)
	h.nanoseconds.Add(int64(d))
	for i, limit := range latencies {
		if d.Seconds() <= limit {
			h.slower[i].Add(1)
			break
		}
	}
}

func (h *Handler) predict(w http.ResponseWriter, r *http.Request) {
	defer h.count(time.Now())
	var in input
	if !h.read(w, r, &in) {
		return
	}
	single := in.Inputs == nil
	if single {
		in.Inputs = [][]float32{in.Input}
	}
	if len(in.Inputs) == 0 || len(in.Inputs) > h.cfg.BatchSize {
		h.fail(w, http.StatusBadRequest, fmt.Errorf("a request needs 1 to %d samples, got %d", h.cfg.BatchSize, len(in.Inputs)))
		return
	}
	results, err := h.all(r.Context(), in.Inputs)
	if err != nil {
		status := http.StatusBadRequest // for example a token that does not exist
		switch {
		case errors.Is(err, ErrStrange):
			status = http.StatusUnprocessableEntity
			h.strange.Add(1)
		case errors.Is(err, ErrBusy), errors.Is(err, ErrClosed):
			status = http.StatusServiceUnavailable
			w.Header().Set("Retry-After", "1")
		case errors.Is(err, errPanic), errors.Is(err, errNotFinite):
			status = http.StatusInternalServerError
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			status = http.StatusGatewayTimeout
		}
		h.fail(w, status, err)
		return
	}
	h.samples.Add(int64(len(results)))
	h.log.Debug("predicted", "samples", len(results), "version", results[0].Version)
	if single {
		reply(w, http.StatusOK, results[0])
		return
	}
	reply(w, http.StatusOK, map[string][]result{"results": results})
}

var errNotFinite = errors.New("the network returned values that are not finite")

// all predicts several samples, which the Batcher computes together. All of them
// use the same model.
func (h *Handler) all(ctx context.Context, inputs [][]float32) ([]result, error) {
	current, trial, err := h.use()
	if err != nil {
		return nil, err
	}
	defer current.uses.Done()
	if trial != nil {
		defer trial.model.uses.Done()
	}
	samples := make([]*tensor.Tensor, len(inputs))
	for i, values := range inputs {
		if len(values) != current.size {
			return nil, fmt.Errorf("sample %d has %d values, the network expects %d", i, len(values), current.size)
		}
		x, _ := tensor.FromSlice(values, current.Network.Input()...) // cannot fail: the length is checked above
		if current.Limits != nil {
			if err := current.Limits.Check(x); err != nil {
				return nil, fmt.Errorf("sample %d: %w", i, err)
			}
		}
		samples[i] = x
	}
	model, other := current, (*running)(nil)
	if trial != nil {
		other = trial.model
		if trial.share > 0 && rand.Float64() < trial.share {
			model, other = other, model
		}
	}
	outputs, err := h.compute(ctx, model, samples)
	if err != nil && model != current && ctx.Err() == nil {
		h.log.Warn("candidate failed", "version", model.Version, "error", err)
		trial.fail(len(samples))
		model, other = current, nil
		outputs, err = h.compute(ctx, model, samples)
	}
	if err != nil {
		return nil, err
	}
	results := make([]result, len(samples))
	for i, x := range samples {
		if current.Drift != nil {
			current.Drift.Observe(x)
		}
		results[i] = describe(model, outputs[i])
		if h.cfg.Feedback != nil {
			results[i].ID = h.cfg.Feedback.remember(x, results[i])
		}
		if other != nil {
			other.uses.Add(1) // its use by this request has not ended yet
			go func() {
				defer other.uses.Done()
				trial.observe(context.WithoutCancel(ctx), x, other, current, outputs[i])
			}()
		}
	}
	return results, nil
}

func (h *Handler) compute(ctx context.Context, model *running, samples []*tensor.Tensor) ([][]float32, error) {
	outputs, errs := make([][]float32, len(samples)), make([]error, len(samples))
	var wg sync.WaitGroup
	for i, x := range samples {
		wg.Add(1)
		go func() {
			defer wg.Done()
			outputs[i], errs[i] = model.b.Predict(ctx, x)
			if errs[i] == nil && !finite(outputs[i]) {
				errs[i] = errNotFinite
			}
		}()
	}
	wg.Wait()
	return outputs, errors.Join(errs...)
}

func finite(x []float32) bool {
	return !slices.ContainsFunc(x, func(v float32) bool { return math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) })
}

// describe adds label and scores to the outputs.
func describe(m *running, y []float32) result {
	r := result{Output: y, Version: m.Version}
	if !classes(m.Network) {
		return r
	}
	labels := m.Network.Labels()
	best := nn.ArgMax(y)
	r.Label, r.Scores = labels[best], make(map[string]float64, len(y))
	var sum float64
	t := m.Network.Temperature()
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
	h.mu.RLock()
	m := h.current.Model
	h.mu.RUnlock()
	n := m.Network
	reply(w, http.StatusOK, map[string]any{"input": n.Input(), "output": n.Output(), "labels": n.Labels(), "parameters": n.NumParams(), "version": m.Version})
}

func (h *Handler) metrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	h.mu.RLock()
	m, trial := h.current.Model, h.trial
	h.mu.RUnlock()
	metric := func(name, kind, help string, value float64) {
		if !math.IsNaN(value) {
			_, _ = fmt.Fprintf(w, "# HELP gopherdeep_%s %s\n# TYPE gopherdeep_%s %s\ngopherdeep_%s %g\n", name, help, name, kind, name, value)
		}
	}
	metric("requests_total", "counter", "Requests for predictions.", float64(h.requests.Load()))
	metric("failures_total", "counter", "Requests without a prediction.", float64(h.failures.Load()))
	metric("strange_total", "counter", "Requests with inputs outside of the limits.", float64(h.strange.Load()))
	metric("samples_total", "counter", "Predicted samples.", float64(h.samples.Load()))
	metric("seconds_total", "counter", "Time for all requests.", float64(h.nanoseconds.Load())/1e9)

	const name = "gopherdeep_request_duration_seconds"
	_, _ = fmt.Fprintf(w, "# HELP %s Time for a request.\n# TYPE %s histogram\n", name, name)
	total, all := int64(0), h.requests.Load()
	for i, limit := range latencies {
		total += h.slower[i].Load()
		_, _ = fmt.Fprintf(w, "%s_bucket{le=\"%g\"} %d\n", name, limit, total)
	}
	all = max(all, total) // requests can end in between
	_, _ = fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %g\n%s_count %d\n", name, all, name, float64(h.nanoseconds.Load())/1e9, name, all)

	escape := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	_, _ = fmt.Fprintf(w, "# HELP gopherdeep_model Version of the current model.\n# TYPE gopherdeep_model gauge\ngopherdeep_model{version=\"%s\"} 1\n", escape.Replace(m.Version))
	if m.Drift != nil {
		metric("drift", "gauge", "Largest change of an input column, above 0.25 is a warning.", m.Drift.Worst().Change)
	}
	if trial != nil {
		r := trial.report()
		metric("candidate_samples", "gauge", "Samples computed by both models.", float64(r.Samples))
		metric("candidate_failures", "gauge", "Samples for which the candidate failed.", float64(r.Failures))
		metric("candidate_agreement", "gauge", "Share of samples with the same class.", r.Agreement)
		metric("candidate_difference", "gauge", "Mean difference between the outputs.", r.Difference)
	}
	if h.cfg.Feedback != nil {
		right, n := h.cfg.Feedback.Accuracy(m.Version)
		metric("corrected_samples", "gauge", "Samples of the current model with a known answer.", float64(n))
		metric("live_accuracy", "gauge", "Share of them that was right.", right)
	}
}

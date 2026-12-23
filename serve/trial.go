package serve

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// examples is the number of different answers that a Trial keeps.
const examples = 20

// Trial reports how a candidate compares with the current model.
type Trial struct {
	Version string
	// Samples were computed by both models. Skipped ones were not, because the
	// candidate was too slow. For Failures, the candidate returned an error.
	Samples, Skipped, Failures int
	// Agreement is the share of samples for which both models chose the same
	// class. It is NaN for networks without labels.
	Agreement float64
	// Difference is the mean absolute difference between the outputs.
	Difference float64
	// Examples are the last samples with different classes, at most 20.
	Examples []Disagreement
}

// Disagreement is a sample for which two models chose different classes.
type Disagreement struct {
	Input              []float32
	Current, Candidate string
}

// trial is a candidate that computes the same requests.
type trial struct {
	model *running
	share float64

	mu         sync.Mutex
	samples    int
	skipped    int
	failures   int
	same       int
	difference float64
	examples   []Disagreement
}

// Try starts a candidate next to the current model. It computes every request
// too, after the answer was sent. share is the part of the requests that the
// candidate answers itself: with 0, nobody notices it. If it fails, the current
// model answers. Trial returns the report; Promote or StopTrial ends it.
//
// The candidate needs as much computing time as the current model. If it cannot
// keep up, samples are skipped.
func (h *Handler) Try(m Model, share float64) error {
	if !(share >= 0 && share <= 1) {
		return fmt.Errorf("serve: share %g is not between 0 and 1", share)
	}
	next, err := h.prepare(m)
	if err != nil {
		h.log.Error("candidate refused", "version", m.Version, "error", err)
		return err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		next.b.Close()
		return ErrClosed
	}
	h.stopTrial()
	h.trial = &trial{model: next, share: share}
	h.log.Info("candidate started", "version", m.Version, "share", share)
	return nil
}

// Trial returns the report about the candidate. ok is false if there is none.
func (h *Handler) Trial() (report Trial, ok bool) {
	h.mu.RLock()
	t := h.trial
	h.mu.RUnlock()
	if t == nil {
		return Trial{}, false
	}
	return t.report(), true
}

// Promote makes the candidate the current model. Rollback goes back.
func (h *Handler) Promote() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return ErrClosed
	}
	if h.trial == nil {
		return fmt.Errorf("%w: there is no candidate", ErrNoModel)
	}
	next := h.trial.model
	h.trial = nil
	h.replace(next, "candidate promoted")
	return nil
}

// StopTrial ends the candidate. Without one, it does nothing.
func (h *Handler) StopTrial() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.stopTrial()
}

func (h *Handler) stopTrial() {
	if h.trial != nil {
		h.log.Info("candidate stopped", "version", h.trial.model.Version)
		h.end(h.trial.model)
		h.trial = nil
	}
}

func (t *trial) report() Trial {
	t.mu.Lock()
	defer t.mu.Unlock()
	r := Trial{
		Version: t.model.Version, Samples: t.samples, Skipped: t.skipped, Failures: t.failures,
		Agreement: math.NaN(), Difference: t.difference / float64(t.samples), Examples: slices.Clone(t.examples),
	}
	if classes(t.model.Network) {
		r.Agreement = float64(t.same) / float64(t.samples)
	}
	return r
}

// classes reports whether every output has a label.
func classes(n *nn.Network) bool {
	out := n.Output()
	return len(n.Labels()) > 0 && len(out) == 1 && out[0] == len(n.Labels())
}

func (t *trial) fail(n int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.failures += n
}

// observe computes a sample with the second model and compares.
func (t *trial) observe(ctx context.Context, x *tensor.Tensor, other, current *running, y []float32) {
	z, err := other.b.Predict(ctx, x)
	if err == nil && !finite(z) {
		err = errNotFinite
	}
	if other != t.model { // the candidate has answered, the current model follows
		y, z = z, y
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	switch {
	case errors.Is(err, ErrBusy):
		t.skipped++
		return
	case err != nil:
		if other == t.model {
			t.failures++
		}
		return
	}
	t.samples++
	sum := 0.0
	for i, v := range y {
		sum += math.Abs(float64(v) - float64(z[i]))
	}
	t.difference += sum / float64(len(y))
	if !classes(t.model.Network) || !classes(current.Network) {
		return
	}
	a, b := current.Network.Labels()[nn.ArgMax(y)], t.model.Network.Labels()[nn.ArgMax(z)]
	if a == b {
		t.same++
		return
	}
	if len(t.examples) == examples {
		t.examples = slices.Delete(t.examples, 0, 1)
	}
	t.examples = append(t.examples, Disagreement{slices.Clone(x.Data()), a, b})
}

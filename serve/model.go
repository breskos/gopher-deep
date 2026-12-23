package serve

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrNoModel is returned if there is no model to go back to and no candidate.
var ErrNoModel = errors.New("serve: no such model")

// Model is a network with everything that belongs to it in a Handler, so that
// all of it changes together.
type Model struct {
	Network *nn.Network
	// Version names the model in answers, metrics and the log.
	Version string
	// Drift observes all inputs, or is nil.
	Drift *Drift
	// Limits reject strange inputs, or are nil.
	Limits *Limits
}

// running is a model with its Batcher. Requests that use it are counted, so
// that it ends only after the last one.
type running struct {
	Model
	b    *Batcher
	size int
	uses sync.WaitGroup
}

// start checks a model with one prediction.
func start(m Model, cfg Config) (*running, error) {
	b, err := NewBatcher(m.Network, cfg)
	if err != nil {
		return nil, err
	}
	zeros, err := tensor.New(m.Network.Input()...)
	if err == nil {
		var y []float32
		y, err = b.Predict(context.Background(), zeros)
		if err == nil && !finite(y) {
			err = errNotFinite
		}
	}
	if err != nil {
		b.Close()
		return nil, fmt.Errorf("serve: model %q does not work: %w", m.Version, err)
	}
	return &running{Model: m, b: b, size: zeros.Len()}, nil
}

// end closes the Batcher after the last request, without waiting for it.
func (h *Handler) end(r *running) {
	if r == nil {
		return
	}
	h.ending.Add(1)
	go func() {
		defer h.ending.Done()
		r.uses.Wait()
		r.b.Close()
	}()
}

// use returns the current model and the trial, which may be nil. Call done for
// both.
func (h *Handler) use() (*running, *trial, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, nil, ErrClosed
	}
	h.current.uses.Add(1)
	if h.trial != nil {
		h.trial.model.uses.Add(1)
	}
	return h.current, h.trial, nil
}

// prepare starts a model that can take the place of the current one.
func (h *Handler) prepare(m Model) (*running, error) {
	if m.Network == nil {
		return nil, errors.New("serve: no network")
	}
	h.mu.RLock()
	now := h.current.Network
	h.mu.RUnlock()
	if !slices.Equal(m.Network.Input(), now.Input()) || !slices.Equal(m.Network.Output(), now.Output()) {
		return nil, fmt.Errorf("%w: model %q turns %v into %v, the current one %v into %v", nn.ErrShape,
			m.Version, m.Network.Input(), m.Network.Output(), now.Input(), now.Output())
	}
	return start(m, h.cfg)
}

// Version returns the version of the current model.
func (h *Handler) Version() string {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.current.Version
}

// Swap replaces the model while the server runs. No request is lost: those that
// have begun get their answer from the old model. The new network must have the
// same input and output shapes and must compute finite values; otherwise Swap
// returns an error and nothing changes. The old model stays in memory for
// Rollback. A candidate of Try ends.
func (h *Handler) Swap(m Model) error {
	next, err := h.prepare(m)
	if err != nil {
		h.log.Error("model refused", "version", m.Version, "error", err)
		return err
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		next.b.Close()
		return ErrClosed
	}
	h.stopTrial()
	h.replace(next, "model swapped")
	return nil
}

// replace needs the lock.
func (h *Handler) replace(next *running, message string) {
	h.end(h.previous)
	h.previous, h.current = h.current, next
	h.log.Info(message, "version", next.Version, "before", h.previous.Version)
}

// Rollback goes back to the model before the last Swap or Promote. A second
// call returns to the newer one.
func (h *Handler) Rollback() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return ErrClosed
	}
	if h.previous == nil {
		return fmt.Errorf("%w: there was no Swap", ErrNoModel)
	}
	h.stopTrial()
	h.previous, h.current = h.current, h.previous
	h.log.Warn("model rolled back", "version", h.current.Version, "before", h.previous.Version)
	return nil
}

// SwapIfBetter compares a model with the current one on data that neither of
// them has seen in training, and swaps only if it is better by more than chance.
// It returns the comparison in both cases.
func (h *Handler) SwapIfBetter(ctx context.Context, m Model, held data.Dataset) (*evaluation.Comparison, bool, error) {
	h.mu.RLock()
	now := h.current
	h.mu.RUnlock()
	c, err := evaluation.Compare(ctx, now.Network, m.Network, held)
	if err != nil {
		return nil, false, err
	}
	if !c.Better() {
		h.log.Info("model not better", "version", m.Version, "gain", c.Gain, "error", c.Error, "samples", c.Samples)
		return c, false, nil
	}
	return c, true, h.Swap(m)
}

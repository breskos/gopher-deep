package serve

import (
	"bufio"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"sync"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrUnknown is returned for corrections of predictions that do not exist, are
// too old or were corrected before.
var ErrUnknown = errors.New("serve: unknown prediction")

// Correction is a prediction together with the right answer, which came later.
type Correction struct {
	Time    time.Time `json:"time"`
	Version string    `json:"version,omitempty"`
	Input   []float32 `json:"input"`
	Output  []float32 `json:"output"`
	// Predicted and Label are the classes of the network and the right one.
	Predicted string `json:"predicted,omitempty"`
	Label     string `json:"label,omitempty"`
	// Target holds the right values for networks without labels.
	Target []float32 `json:"target,omitempty"`
}

// prediction waits for its right answer.
type prediction struct {
	Correction
	scores map[string]float64 // has all labels
}

// Feedback remembers predictions until their right answers arrive. It measures
// how good a model is in use, and collects samples for the next training. It is
// safe for concurrent use.
type Feedback struct {
	mu    sync.Mutex
	open  map[string]prediction
	order []string // IDs in a ring, the oldest at next
	next  int
	w     io.Writer
	done  map[string][2]int // right and all corrections per version
}

// NewFeedback remembers the last keep predictions in memory. Corrected ones are
// written to w as one line of JSON each, or nowhere if w is nil. The lines
// contain the inputs, so treat the file like the data of your users.
func NewFeedback(keep int, w io.Writer) (*Feedback, error) {
	if keep < 1 {
		return nil, fmt.Errorf("serve: NewFeedback needs to keep at least 1 prediction, got %d", keep)
	}
	return &Feedback{open: map[string]prediction{}, order: make([]string, keep), w: w, done: map[string][2]int{}}, nil
}

// remember returns the ID of a prediction. Nobody can guess it.
func (f *Feedback) remember(x *tensor.Tensor, r result) string {
	id := rand.Text()
	c := Correction{Version: r.Version, Input: slices.Clone(x.Data()), Output: slices.Clone(r.Output), Predicted: r.Label}
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.open, f.order[f.next])
	f.order[f.next], f.open[id] = id, prediction{c, r.Scores}
	f.next = (f.next + 1) % len(f.order)
	return id
}

// Correct adds the right answer for a prediction: the label for networks with
// labels, otherwise the target values. Send it for right predictions too;
// otherwise Accuracy knows only the mistakes.
func (f *Feedback) Correct(id, label string, target []float32) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	p, ok := f.open[id]
	c := p.Correction
	switch {
	case !ok:
		return ErrUnknown
	case c.Predicted != "" && (label == "" || target != nil):
		return errors.New("serve: the correction needs a label and no target")
	case c.Predicted == "" && (label != "" || len(target) != len(c.Output)):
		return fmt.Errorf("serve: the correction needs a target of %d values and no label", len(c.Output))
	}
	if _, ok := p.scores[label]; label != "" && !ok {
		return fmt.Errorf("serve: the network has no label %q", label)
	}
	if !finite(target) {
		return errors.New("serve: the target is not finite")
	}
	c.Time, c.Label, c.Target = time.Now().UTC(), label, slices.Clone(target)
	if f.w != nil {
		line, err := json.Marshal(c)
		if err != nil {
			return err
		}
		if _, err := f.w.Write(append(line, '\n')); err != nil {
			return fmt.Errorf("%w: %w", errStore, err)
		}
	}
	delete(f.open, id)
	if label != "" {
		n := f.done[c.Version]
		if n[1]++; label == c.Predicted {
			n[0]++
		}
		f.done[c.Version] = n
	}
	return nil
}

var errStore = errors.New("serve: the correction was not stored")

// Accuracy returns the share of right classes among the corrected predictions
// of a version, and their number. It is NaN without any.
func (f *Feedback) Accuracy(version string) (share float64, n int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	c := f.done[version]
	if c[1] == 0 {
		return math.NaN(), 0
	}
	return float64(c[0]) / float64(c[1]), c[1]
}

func (h *Handler) feedback(w http.ResponseWriter, r *http.Request) {
	var in struct {
		ID     string    `json:"id"`
		Label  string    `json:"label"`
		Target []float32 `json:"target"`
	}
	if !h.read(w, r, &in) {
		return
	}
	switch err := h.cfg.Feedback.Correct(in.ID, in.Label, in.Target); {
	case err == nil:
		w.WriteHeader(http.StatusNoContent)
	case errors.Is(err, ErrUnknown):
		reply(w, http.StatusNotFound, map[string]string{"error": err.Error()})
	case errors.Is(err, errStore):
		h.log.Error("correction not stored", "error", err)
		reply(w, http.StatusInternalServerError, map[string]string{"error": errStore.Error()})
	default:
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
	}
}

// ReadCorrections reads the lines that a Feedback has written.
func ReadCorrections(r io.Reader) ([]Correction, error) {
	var out []Correction
	dec := json.NewDecoder(bufio.NewReader(r))
	for {
		var c Correction
		switch err := dec.Decode(&c); {
		case errors.Is(err, io.EOF):
			return out, nil
		case err != nil:
			return out, fmt.Errorf("serve: correction %d: %w", len(out), err)
		}
		out = append(out, c)
	}
}

// CorrectionSet turns corrections into data for training. shape is the input of
// the network. labels are its labels, or empty for corrections with targets.
func CorrectionSet(corrections []Correction, shape []int, labels []string) (data.Dataset, error) {
	if len(corrections) == 0 {
		return nil, errors.New("serve: no corrections")
	}
	var x, y []float32
	var known []int
	for i, c := range corrections {
		if len(labels) > 0 {
			class := slices.Index(labels, c.Label)
			if class < 0 {
				return nil, fmt.Errorf("serve: correction %d has the unknown label %q", i, c.Label)
			}
			known = append(known, class)
		} else if len(c.Target) == 0 || len(c.Target) != len(corrections[0].Target) {
			return nil, fmt.Errorf("serve: correction %d has %d target values", i, len(c.Target))
		}
		x, y = append(x, c.Input...), append(y, c.Target...)
	}
	inputs, err := tensor.FromSlice(x, append([]int{len(corrections)}, shape...)...)
	if err != nil {
		return nil, err
	}
	if len(labels) > 0 {
		return data.Classification(inputs, known)
	}
	targets, _ := tensor.FromSlice(y, len(corrections), len(y)/len(corrections)) // cannot fail: all targets have the same length
	return data.Regression(inputs, targets)
}

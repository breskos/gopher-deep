package nn

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/grad"
)

// Checkpoint keeps the state of a training run, so that Fit can continue it
// after a crash or a restart. persist.Checkpoint stores it in a file;
// implement it to use other storage.
type Checkpoint interface {
	// Load returns the last saved state, or nil if there is none.
	Load() (*TrainingState, error)
	// Save replaces the saved state.
	Save(state *TrainingState) error
}

// TrainingState is the content of a Checkpoint: everything that Fit needs to
// continue as if it had not been interrupted.
type TrainingState struct {
	// Values holds the weights, the best weights so far and the state of the
	// optimizer under their names.
	Values map[string][]float32
	// Info is a JSON object with the history and the position in the training.
	Info []byte
}

type stateInfo struct {
	History   *History  `json:"history"`
	Epoch     int       `json:"epoch"` // the next one
	Steps     int       `json:"steps"`
	Best      *float64  `json:"best,omitempty"`
	SinceBest int       `json:"since_best"`
	Seed      [2]uint64 `json:"seed"`
	// Skipped lists the epochs whose TrainLoss is NaN because every step was
	// skipped. JSON knows no NaN.
	Skipped []int `json:"skipped_epochs,omitempty"`
}

// Prefixes of the names in TrainingState.Values.
const (
	prefixWeights   = "weights."
	prefixBest      = "best."
	prefixAverage   = "average."
	prefixOptimizer = "optimizer."
)

// run is the state of Fit between two epochs.
type run struct {
	stateInfo
	source *rand.PCG // not nil with a checkpoint
	best   [][]float32
}

// seed makes the random choices of an epoch depend only on its number, so that
// a resumed run makes the same ones.
func (r *run) seed(epoch int) {
	if r.source != nil {
		r.source.Seed(r.Seed[0], r.Seed[1]+uint64(epoch))
	}
}

func (r *run) save(c Checkpoint, tr *trainer) error {
	s := &TrainingState{Values: map[string][]float32{}}
	for i, p := range tr.n.params {
		s.Values[prefixWeights+p.Name] = p.Value.Data()
		if r.best != nil {
			s.Values[prefixBest+p.Name] = r.best[i]
		}
		if tr.average != nil {
			s.Values[prefixAverage+p.Name] = tr.average[i]
		}
	}
	for name, v := range tr.cfg.Optimizer.(StatefulOptimizer).State() {
		s.Values[prefixOptimizer+name] = v
	}
	r.Steps = tr.steps
	info := r.stateInfo
	h := *info.History
	h.Epochs, info.History, info.Skipped = slices.Clone(h.Epochs), &h, nil
	for i, e := range h.Epochs {
		if math.IsNaN(e.TrainLoss) {
			h.Epochs[i].TrainLoss, info.Skipped = 0, append(info.Skipped, i)
		}
	}
	var err error
	if s.Info, err = json.Marshal(info); err != nil {
		return fmt.Errorf("nn: checkpoint: %w", err)
	}
	if err := c.Save(s); err != nil {
		return fmt.Errorf("nn: checkpoint: %w", err)
	}
	return nil
}

var errCheckpoint = errors.New("nn: the checkpoint belongs to another network or configuration")

// load continues from a checkpoint. Without a saved state it changes nothing.
func (r *run) load(c Checkpoint, tr *trainer) error {
	s, err := c.Load()
	if err != nil {
		return fmt.Errorf("nn: checkpoint: %w", err)
	}
	if s == nil {
		return nil
	}
	var info stateInfo
	if err := json.Unmarshal(s.Info, &info); err != nil || info.History == nil || info.Epoch < 0 {
		return errCheckpoint
	}
	for _, i := range info.Skipped {
		if i < 0 || i >= len(info.History.Epochs) {
			return errCheckpoint
		}
		info.History.Epochs[i].TrainLoss = math.NaN()
	}
	group := func(prefix string) ([][]float32, error) {
		var out [][]float32
		for _, p := range tr.n.params {
			v, ok := s.Values[prefix+p.Name]
			if !ok && out == nil && prefix != prefixWeights {
				return nil, nil
			}
			if len(v) != p.Value.Len() {
				return nil, errCheckpoint
			}
			out = append(out, slices.Clone(v))
		}
		return out, nil
	}
	weights, err1 := group(prefixWeights)
	best, err2 := group(prefixBest)
	average, err3 := group(prefixAverage)
	if err := errors.Join(err1, err2, err3); err != nil || (average == nil) != (tr.average == nil) {
		return errCheckpoint
	}
	optimizer := map[string][]float32{}
	for name, v := range s.Values {
		if name, ok := strings.CutPrefix(name, prefixOptimizer); ok {
			optimizer[name] = v
		}
	}
	if err := tr.cfg.Optimizer.(StatefulOptimizer).SetState(optimizer); err != nil {
		return err
	}
	restore(tr.n.params, weights)
	r.stateInfo, r.best = info, best
	tr.steps, tr.average = info.Steps, average
	return nil
}

func restore(params []*grad.Param, values [][]float32) {
	for i, w := range values {
		copy(params[i].Value.Data(), w)
	}
}

package nn

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/breskos/gopher-deep/tensor"
)

// Team connects the computers that train a network together, see package cluster. All of them
// call the same methods in the same order.
type Team interface {
	// Rank is the number of this computer, from 0 to Size()-1. The one with 0 leads.
	Rank() int
	// Size is the number of computers.
	Size() int
	// Part tells which of n samples this computer computes: those from lo to hi-1.
	Part(n int) (lo, hi int)
	// Sum replaces both slices by the sums over all computers. All get the same results, bit
	// for bit. values may be a little less precise.
	Sum(ctx context.Context, values []float32, exact []float64) error
	// Share returns on every computer what the one that leads has passed.
	Share(ctx context.Context, b []byte) ([]byte, error)
	// Close ends the connections, so that no other computer waits for this one.
	Close() error
}

var errTeam = errors.New("nn: the computers of the team need the same network, the same data and the same configuration")

// meet checks that all computers are about to do the same, and gives all the same weights.
func meet(ctx context.Context, n *Network, cfg FitConfig, train, val int) error {
	var plan strings.Builder
	for _, v := range []struct {
		name  string
		value any
	}{
		{"number of training samples", train}, {"number of validation samples", val},
		{"FitConfig.Epochs", cfg.Epochs}, {"FitConfig.BatchSize", cfg.BatchSize}, {"FitConfig.Accumulate", cfg.Accumulate},
		{"FitConfig.LearningRate", cfg.LearningRate}, {"FitConfig.WarmupSteps", cfg.WarmupSteps}, {"FitConfig.WeightDecay", cfg.WeightDecay},
		{"FitConfig.Average", cfg.Average}, {"FitConfig.ClipNorm", cfg.ClipNorm}, {"FitConfig.Patience", cfg.Patience},
		{"FitConfig.MinDelta", cfg.MinDelta}, {"FitConfig.Monitor", cfg.Monitor}, {"number of FitConfig.Metrics", len(cfg.Metrics)},
		{"FitConfig.CacheFrozen", cfg.CacheFrozen}, {"FitConfig.KeepZeros", cfg.KeepZeros}, {"number of weights", count(n.params)},
	} {
		fmt.Fprintf(&plan, "%s: %v\n", v.name, v.value)
	}
	for _, p := range n.params {
		fmt.Fprintf(&plan, "shape of %s: %v, frozen: %v\n", p.Name, p.Value.Shape(), p.Frozen)
	}
	b, err := cfg.Team.Share(ctx, []byte(plan.String()))
	if err != nil {
		return err
	}
	lines := strings.Split(string(b), "\n")
	difference := ""
	for i, line := range strings.Split(plan.String(), "\n") {
		if i >= len(lines) || line != lines[i] {
			difference = fmt.Sprintf("; here %s", line)
			if i < len(lines) {
				difference += fmt.Sprintf(", on the computer that leads %s", lines[i])
			}
			break
		}
	}
	same, err := agree(ctx, cfg.Team, string(b) == plan.String())
	if err != nil {
		return err
	}
	if !same {
		return fmt.Errorf("%w%s", errTeam, difference)
	}
	return shareWeights(ctx, cfg.Team, n)
}

// agree reports whether ok is true on all computers.
func agree(ctx context.Context, team Team, ok bool) (bool, error) {
	no := []float64{0}
	if !ok {
		no[0] = 1
	}
	err := team.Sum(ctx, nil, no)
	return no[0] == 0, err
}

// shareWeights gives all computers the weights of the one that leads.
func shareWeights(ctx context.Context, team Team, n *Network) error {
	var b []byte
	size := 4 * count(n.params)
	for _, p := range n.params {
		if p.Buffer {
			size += 4 * p.Value.Len()
		}
	}
	if team.Rank() == 0 {
		b = make([]byte, 0, size)
		for _, p := range n.params {
			for _, w := range p.Value.Data() {
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(w))
			}
		}
	}
	b, err := team.Share(ctx, b)
	if err != nil || team.Rank() == 0 {
		return err
	}
	for _, p := range n.params {
		w := p.Value.Data()
		if len(b) < 4*len(w) {
			return errTeam
		}
		for i := range w {
			w[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		b = b[4*len(w):]
	}
	return nil
}

// received is a checkpoint that came from the computer that leads.
type received struct{ state *TrainingState }

func (r received) Load() (*TrainingState, error) { return r.state, nil }
func (r received) Save(*TrainingState) error     { return nil }

// shareStart gives all computers the same seed and the same checkpoint.
func (r *run) shareStart(ctx context.Context, cfg *FitConfig) error {
	type start struct {
		Seed  [2]uint64
		State *TrainingState
	}
	s := start{Seed: r.Seed}
	var b bytes.Buffer
	if cfg.Team.Rank() == 0 {
		if cfg.Checkpoint != nil {
			var err error
			if s.State, err = cfg.Checkpoint.Load(); err != nil {
				return fmt.Errorf("nn: checkpoint: %w", err)
			}
		}
		if err := gob.NewEncoder(&b).Encode(s); err != nil {
			return fmt.Errorf("nn: checkpoint: %w", err)
		}
	}
	all, err := cfg.Team.Share(ctx, b.Bytes())
	if err != nil || cfg.Team.Rank() == 0 {
		return err
	}
	s = start{}
	if err := gob.NewDecoder(bytes.NewReader(all)).Decode(&s); err != nil {
		return fmt.Errorf("nn: checkpoint: %w", err)
	}
	r.Seed, cfg.Checkpoint = s.Seed, nil
	if s.State != nil {
		if _, ok := cfg.Optimizer.(StatefulOptimizer); !ok {
			return errTeam
		}
		cfg.Checkpoint = received{s.State}
	}
	return nil
}

// reduce adds up the gradients and the loss of all computers.
func (tr *trainer) reduce(ctx context.Context, s *StepStats) error {
	exact := make([]float64, 2, 2+len(tr.n.params))
	exact[0] = s.Loss
	if tr.stop {
		exact[1] = 1
	}
	tr.flat = tr.flat[:0]
	for _, p := range tr.n.params {
		used := 0.0
		switch {
		case p.Buffer || p.Frozen:
		case p.Grad == nil: // this computer had no samples, or nobody uses the weights
			tr.flat = append(tr.flat, make([]float32, p.Value.Len())...)
		default:
			tr.flat = append(tr.flat, p.Grad.Data()...)
			used = 1
		}
		exact = append(exact, used)
	}
	if err := tr.cfg.Team.Sum(ctx, tr.flat, exact); err != nil {
		return err
	}
	s.Loss, tr.stop = exact[0], exact[1] > 0
	at := 0
	for i, p := range tr.n.params {
		if p.Buffer || p.Frozen {
			continue
		}
		if p.Grad == nil && exact[2+i] > 0 {
			g, err := tensor.New(p.Value.Shape()...)
			if err != nil {
				return err
			}
			p.Grad = g
		}
		if p.Grad != nil {
			copy(p.Grad.Data(), tr.flat[at:])
		}
		at += p.Value.Len()
	}
	return nil
}

// meanBuffers gives all computers the mean of values such as those of BatchNorm, which each
// one has measured on its own samples.
func (tr *trainer) meanBuffers(ctx context.Context) error {
	var all []float64
	for _, p := range tr.n.params {
		if p.Buffer {
			for _, v := range p.Value.Data() {
				all = append(all, float64(v))
			}
		}
	}
	if len(all) == 0 {
		return nil
	}
	if err := tr.cfg.Team.Sum(ctx, nil, all); err != nil {
		return err
	}
	for i, p := range tr.n.params {
		if !p.Buffer {
			continue
		}
		v := p.Value.Data()
		for k := range v {
			v[k] = float32(all[k] / float64(tr.cfg.Team.Size()))
		}
		all = all[len(v):]
		if tr.average != nil {
			copy(tr.average[i], v)
		}
	}
	return nil
}

// align makes sure that all computers have the same weights after an epoch. Different kinds of
// processors round differently, so theirs can drift apart by the last digits.
func (tr *trainer) align(ctx context.Context) error {
	if err := tr.meanBuffers(ctx); err != nil {
		return err
	}
	hash := uint64(14695981039346656037)
	for _, p := range tr.n.params {
		for _, w := range p.Value.Data() {
			hash = (hash ^ uint64(math.Float32bits(w))) * 1099511628211
		}
	}
	mine := binary.LittleEndian.AppendUint64(nil, hash)
	first, err := tr.cfg.Team.Share(ctx, mine)
	if err != nil {
		return err
	}
	same, err := agree(ctx, tr.cfg.Team, bytes.Equal(first, mine))
	if err != nil || same {
		return err
	}
	return shareWeights(ctx, tr.cfg.Team, tr.n)
}

// share gives all computers the results of the one that leads, so that all decide the same.
func (s *EpochStats) share(ctx context.Context, cfg FitConfig) error {
	values := []*float64{&s.TrainLoss, &s.ValLoss, &s.ValAccuracy}
	bits := make([]uint64, 0, len(values))
	for _, v := range values {
		bits = append(bits, math.Float64bits(*v)) // JSON knows no NaN
	}
	b, err := json.Marshal(struct {
		Bits    []uint64
		Metrics map[string]float64
	}{bits, s.Metrics})
	if err != nil {
		return err
	}
	if b, err = cfg.Team.Share(ctx, b); err != nil {
		return err
	}
	var first struct {
		Bits    []uint64
		Metrics map[string]float64
	}
	if err := json.Unmarshal(b, &first); err != nil || len(first.Bits) != len(values) {
		return errTeam
	}
	for i, v := range values {
		*v = math.Float64frombits(first.Bits[i])
	}
	s.Metrics = first.Metrics
	return nil
}

// addUp combines the parts of an evaluation.
func addUp(ctx context.Context, team Team, loss *float64, right, classes *int, all *outputs) error {
	exact := []float64{*loss, float64(*right), float64(*classes)}
	if all != nil {
		for _, v := range all.out {
			exact = append(exact, float64(v))
		}
	}
	if err := team.Sum(ctx, nil, exact); err != nil {
		return err
	}
	*loss, *right, *classes = exact[0], int(exact[1]), int(exact[2])
	if all != nil {
		for i, v := range exact[3:] {
			all.out[i] = float32(v)
		}
	}
	return nil
}

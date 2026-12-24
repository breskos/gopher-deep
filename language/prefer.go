package language

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Preference is an answer that is better than another one to the same conversation.
type Preference struct {
	// Messages is the conversation before the answers.
	Messages []Message
	// Chosen is the better answer, Rejected the worse.
	Chosen, Rejected string
}

// preferences is a data set of pairs of answers. Every sample becomes two rows of a batch:
// the chosen answer, then the rejected one.
type preferences struct {
	steps   int
	padding int
	x       [][]int
	classes [][]int
	// before is the log-probability of every answer according to the model before the
	// training.
	before []float32
}

// Preferences returns a data set for Adaptation.Prefer. The model computes how likely it
// finds every answer now; the training changes these chances. steps is that of
// AdaptConfig; what does not fit is left out.
func (m *Model) Preferences(ctx context.Context, examples []Preference, steps int) (data.Dataset, error) {
	if steps < 1 || len(examples) == 0 {
		return nil, fmt.Errorf("language: %d preferences with %d steps", len(examples), steps)
	}
	set := &preferences{steps: steps, padding: m.words.Padding()}
	for i, e := range examples {
		if e.Chosen == e.Rejected {
			return nil, fmt.Errorf("language: preference %d has the same answer twice", i)
		}
		for _, answer := range []string{e.Chosen, e.Rejected} {
			tokens, classes, err := m.answered(append(slices.Clone(e.Messages), Message{Role: "assistant", Text: answer}), steps)
			if err != nil {
				return nil, fmt.Errorf("preference %d: %w", i, err)
			}
			set.x, set.classes = append(set.x, tokens), append(set.classes, classes)
		}
	}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(m.cfg.Workers))
	turns := m.newTurns(0, steps)
	for i := range set.x {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		b, err := set.rows(i, i+1)
		if err != nil {
			return nil, err
		}
		t.Reset()
		out := m.scores(t, m.forward(t, t.Const(b.X), []row{{turns: turns}}, m.adapter))
		if err := t.Err(); err != nil {
			return nil, fmt.Errorf("language: %w", err)
		}
		set.before = append(set.before, float32(likelihood(out.Data(), b.Classes)))
	}
	return set, nil
}

// likelihood returns the sum of the log-probabilities of the classes of scores, one row of
// scores per class.
func likelihood(scores []float32, classes []int) float64 {
	n, sum := len(scores)/len(classes), 0.0
	for r, c := range classes {
		if c >= 0 {
			row := scores[r*n : (r+1)*n]
			top := slices.Max(row)
			e := 0.0
			for _, v := range row {
				e += math.Exp(float64(v - top))
			}
			sum += float64(row[c]-top) - math.Log(e)
		}
	}
	return sum
}

func (p *preferences) Len() int { return len(p.x) / 2 }

func (p *preferences) Batch(indices []int) (data.Batch, error) {
	var out data.Batch
	var x []float32
	var before []float32
	for _, i := range indices {
		if i < 0 || i >= p.Len() {
			return data.Batch{}, fmt.Errorf("%w: no preference %d of %d", data.ErrData, i, p.Len())
		}
		b, err := p.rows(2*i, 2*i+2)
		if err != nil {
			return data.Batch{}, err
		}
		x, out.Classes = append(x, b.X.Data()...), append(out.Classes, b.Classes...)
		before = append(before, p.before[2*i:2*i+2]...)
	}
	var err error
	if out.X, err = tensor.FromSlice(x, 2*len(indices), p.steps); err == nil {
		out.Y, err = tensor.FromSlice(before, 2*len(indices))
	}
	if err != nil {
		return data.Batch{}, fmt.Errorf("language: %w", err)
	}
	return out, nil
}

// rows returns the rows from to to of the answers, without Y.
func (p *preferences) rows(from, to int) (data.Batch, error) {
	x, err := tensor.New(to-from, p.steps)
	if err != nil {
		return data.Batch{}, fmt.Errorf("language: %w", err)
	}
	var b data.Batch
	b.X = x
	for k := from; k < to; k++ {
		row := x.Data()[(k-from)*p.steps : (k-from+1)*p.steps]
		for j := range row {
			row[j] = float32(p.padding)
		}
		for j, token := range p.x[k] {
			row[j] = float32(token)
		}
		b.Classes = append(b.Classes, p.classes[k]...)
	}
	return b, nil
}

// Prefer trains the corrections so that the model prefers the chosen answers of a data set by
// Model.Preferences, with direct preference optimization (DPO): the model learns to find
// chosen answers more likely and rejected ones less likely than before, without moving far
// from what it was. beta controls how far: larger values keep it closer. Default 0.1. The
// other defaults are those of Fit, with a learning rate of 0.00005.
func (a *Adaptation) Prefer(ctx context.Context, train, val data.Dataset, beta float64, cfg nn.FitConfig) (*nn.History, error) {
	if beta == 0 {
		beta = 0.1
	}
	if !(beta > 0) || math.IsInf(beta, 0) {
		return nil, fmt.Errorf("language: beta %v is not possible", beta)
	}
	if cfg.LearningRate == 0 {
		cfg.LearningRate = 5e-5
	}
	cfg.Loss = preferLoss(beta)
	return a.Fit(ctx, train, val, cfg)
}

// preferLoss is the loss of DPO: -log σ(β·(Δ chosen - Δ rejected)), where Δ is how much more
// likely the model finds an answer than before.
func preferLoss(beta float64) nn.Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		rows, steps := out.Dim(0), out.Dim(1)
		if t.Err() != nil {
			return out
		}
		if b.Y == nil || rows%2 != 0 || b.Y.Len() != rows || len(b.Classes) != rows*steps {
			return t.Fail(fmt.Errorf("language: Prefer needs a data set of Model.Preferences"))
		}
		gain := make([]*grad.Var, rows)
		for r := range rows {
			classes := b.Classes[r*steps : (r+1)*steps]
			count := 0
			for _, c := range classes {
				if c >= 0 {
					count++
				}
			}
			// The log-probability of the answer now, minus that before.
			now := t.Scale(t.CrossEntropy(t.Slice(out, 0, r, r+1), classes), -float64(count))
			gain[r] = t.AddScalar(now, -float64(b.Y.Data()[r]))
		}
		var sum *grad.Var
		for i := 0; i < rows; i += 2 {
			l := t.Softplus(t.Scale(t.Sub(gain[i], gain[i+1]), -beta))
			if sum == nil {
				sum = l
			} else {
				sum = t.Add(sum, l)
			}
		}
		return t.Scale(sum, 2/float64(rows))
	}
}

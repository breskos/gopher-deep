package tune

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Fold is one of the parts of Folds.
type Fold struct {
	// Train is for training, Test for measuring.
	Train, Test data.Dataset
	// Indices holds the numbers of the samples of Test in the whole data set.
	Indices []int
}

// Folds divides a data set k times into training and test data, so that every
// sample is in exactly one of the test sets. With one class per sample, all parts
// get about the same share of every class. k is usually 5 or 10. A nil rng uses a
// randomly seeded source.
func Folds(set data.Dataset, k int, rng *rand.Rand) ([]Fold, error) {
	if set == nil || k < 2 || set.Len() < k {
		return nil, errors.New("tune: Folds needs k >= 2 and at least k samples")
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	order := rng.Perm(set.Len())
	if classes, err := data.SampleClasses(set); err == nil {
		slices.SortStableFunc(order, func(a, b int) int { return classes[a] - classes[b] })
	} else if !errors.Is(err, data.ErrData) {
		return nil, err
	}
	folds := make([]Fold, k)
	for f := range folds {
		var train, test []int
		for i, sample := range order {
			if i%k == f {
				test = append(test, sample)
			} else {
				train = append(train, sample)
			}
		}
		slices.Sort(train)
		slices.Sort(test)
		var err error
		if folds[f].Train, err = data.Subset(set, train); err != nil {
			return nil, err
		}
		if folds[f].Test, err = data.Subset(set, test); err != nil {
			return nil, err
		}
		folds[f].Indices = test
	}
	return folds, nil
}

// Score is the result of CrossValidate.
type Score struct {
	// Values holds the result of every fold.
	Values []float64
	// Mean and Deviation describe them. A difference between two networks that is
	// smaller than the deviation means little.
	Mean, Deviation float64
}

// CrossValidate trains and measures k times on different parts of the data. This
// is more reliable than a single test set, above all for less than a few thousand
// samples. run trains a new network on Train and returns its result on Test.
func CrossValidate(ctx context.Context, set data.Dataset, k int, rng *rand.Rand, run func(ctx context.Context, fold int, f Fold) (float64, error)) (Score, error) {
	folds, err := Folds(set, k, rng)
	if err != nil {
		return Score{}, err
	}
	var s Score
	for i, f := range folds {
		if err := ctx.Err(); err != nil {
			return s, err
		}
		v, err := run(ctx, i, f)
		if err != nil {
			return s, fmt.Errorf("tune: fold %d: %w", i, err)
		}
		s.Values = append(s.Values, v)
		s.Mean += v / float64(k)
	}
	for _, v := range s.Values {
		s.Deviation += (v - s.Mean) * (v - s.Mean) / float64(k-1)
	}
	s.Deviation = math.Sqrt(s.Deviation)
	return s, nil
}

// CrossPredict predicts every sample of a classification with a network that was
// not trained on it, by training k networks. evaluation.Classification.Suspects
// then finds wrong labels in the whole data set.
func CrossPredict(ctx context.Context, set data.Dataset, k int, rng *rand.Rand, train func(ctx context.Context, set data.Dataset) (*nn.Network, error)) (*evaluation.Classification, error) {
	folds, err := Folds(set, k, rng)
	if err != nil {
		return nil, err
	}
	var all *tensor.Tensor
	var labels []string
	classes := make([]int, set.Len())
	for i, f := range folds {
		n, err := train(ctx, f.Train)
		if err != nil {
			return nil, fmt.Errorf("tune: fold %d: %w", i, err)
		}
		out, want, err := nn.Outputs(ctx, n, f.Test)
		if err != nil {
			return nil, fmt.Errorf("tune: fold %d: %w", i, err)
		}
		if out.Dims() != 2 || len(want.Classes) != out.Dim(0) {
			return nil, fmt.Errorf("tune: CrossPredict needs one class per sample, got outputs %v", out)
		}
		width := out.Dim(1)
		if all == nil {
			labels = n.Labels()
			if all, err = tensor.New(set.Len(), width); err != nil {
				return nil, err
			}
		}
		if width != all.Dim(1) {
			return nil, errors.New("tune: the networks have different numbers of outputs")
		}
		for r, sample := range f.Indices {
			copy(all.Data()[sample*width:(sample+1)*width], out.Data()[r*width:(r+1)*width])
			classes[sample] = want.Classes[r]
		}
	}
	return evaluation.NewClassification(labels, all, classes)
}

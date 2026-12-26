// Package data provides samples for training: data sets that return
// mini-batches, images, CSV files, time series, texts and tokenizers, splits,
// augmentation and helpers for labels.
package data

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/tensor"
)

// ErrData is returned when samples and targets do not fit together.
var ErrData = errors.New("data: invalid data set")

// Dataset is a collection of samples. Training asks for mini-batches by index,
// so a data set can hold its samples in memory or read them on demand.
type Dataset interface {
	// Len returns the number of samples.
	Len() int
	// Batch returns the samples with the given indices, in this order. The
	// caller must not change the batch.
	Batch(indices []int) (Batch, error)
}

// Batch holds several samples and their targets: Classes for classification or
// Y for regression.
type Batch struct {
	// X has the samples as its first dimension.
	X *tensor.Tensor
	// Classes holds the class index of every sample. Negative values are
	// ignored by the loss.
	Classes []int
	// Y holds the target values, with the samples as first dimension.
	Y *tensor.Tensor
}

type memory struct {
	x, y    *tensor.Tensor
	classes []int
	perRow  int // classes per sample
}

// Classification returns a data set in memory. The first dimension of x are
// the samples; classes holds one class index per sample. If the network
// predicts several classes per sample, for example one per position of a
// sequence, classes holds them all, sample after sample.
func Classification(x *tensor.Tensor, classes []int) (Dataset, error) {
	if x == nil || x.Dims() < 2 {
		return nil, fmt.Errorf("%w: x needs a first dimension for the samples and at least one more", ErrData)
	}
	n := x.Dim(0)
	if len(classes) == 0 || len(classes)%n != 0 {
		return nil, fmt.Errorf("%w: %d samples and %d classes", ErrData, n, len(classes))
	}
	return &memory{x: x, classes: classes, perRow: len(classes) / n}, nil
}

// Regression returns a data set in memory. The first dimension of x and y are
// the samples.
func Regression(x, y *tensor.Tensor) (Dataset, error) {
	if x == nil || y == nil || x.Dims() < 2 || y.Dims() < 1 {
		return nil, fmt.Errorf("%w: x and y need a first dimension for the samples", ErrData)
	}
	if x.Dim(0) != y.Dim(0) {
		return nil, fmt.Errorf("%w: %d samples and %d targets", ErrData, x.Dim(0), y.Dim(0))
	}
	return &memory{x: x, y: y}, nil
}

// Unlabeled returns a data set in memory whose samples have no targets, for
// example for Views or to predict all of them with nn.Outputs.
func Unlabeled(x *tensor.Tensor) (Dataset, error) {
	if x == nil || x.Dims() < 2 {
		return nil, fmt.Errorf("%w: x needs a first dimension for the samples and at least one more", ErrData)
	}
	return &memory{x: x}, nil
}

func (m *memory) Len() int { return m.x.Dim(0) }

func (m *memory) Batch(indices []int) (Batch, error) {
	x, err := gather(m.x, indices)
	if err != nil {
		return Batch{}, err
	}
	b := Batch{X: x}
	if m.y != nil {
		b.Y, err = gather(m.y, indices)
		return b, err
	}
	if m.perRow == 0 {
		return b, nil
	}
	b.Classes = make([]int, 0, len(indices)*m.perRow)
	for _, i := range indices {
		b.Classes = append(b.Classes, m.classes[i*m.perRow:(i+1)*m.perRow]...)
	}
	return b, nil
}

// gather copies rows of t into a new tensor.
func gather(t *tensor.Tensor, indices []int) (*tensor.Tensor, error) {
	shape := t.Shape()
	n, size := shape[0], t.Len()/shape[0]
	shape[0] = len(indices)
	out, err := tensor.New(shape...)
	if err != nil {
		return nil, fmt.Errorf("data: batch: %w", err)
	}
	for k, i := range indices {
		if i < 0 || i >= n {
			return nil, fmt.Errorf("%w: no sample %d of %d", ErrData, i, n)
		}
		copy(out.Data()[k*size:(k+1)*size], t.Data()[i*size:(i+1)*size])
	}
	return out, nil
}

type subset struct {
	set     Dataset
	indices []int
}

var errNoSet = fmt.Errorf("%w: nil", ErrData)

// Subset returns the samples of a data set with the given indices.
func Subset(set Dataset, indices []int) (Dataset, error) {
	if set == nil {
		return nil, errNoSet
	}
	for _, i := range indices {
		if i < 0 || i >= set.Len() {
			return nil, fmt.Errorf("%w: no sample %d of %d", ErrData, i, set.Len())
		}
	}
	return &subset{set: set, indices: slices.Clone(indices)}, nil
}

func (s *subset) Len() int { return len(s.indices) }

func (s *subset) Batch(indices []int) (Batch, error) {
	mapped := make([]int, len(indices))
	for k, i := range indices {
		if i < 0 || i >= len(s.indices) {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, len(s.indices))
		}
		mapped[k] = s.indices[i]
	}
	return s.set.Batch(mapped)
}

// Split divides a data set at random into two parts, for example for training
// and validation. ratio is the share of the second part; both parts get at
// least one sample. A nil rng uses a randomly seeded source.
func Split(set Dataset, ratio float64, rng *rand.Rand) (first, second Dataset, err error) {
	if set == nil {
		return nil, nil, errNoSet
	}
	n := set.Len()
	if n < 2 || !(ratio > 0 && ratio < 1) {
		return nil, nil, fmt.Errorf("%w: cannot split %d samples with ratio %v", ErrData, n, ratio)
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	order := rng.Perm(n)
	k := min(max(int(ratio*float64(n)+0.5), 1), n-1)
	return &subset{set: set, indices: order[k:]}, &subset{set: set, indices: order[:k]}, nil
}

// Classes turns class names into indices. labels holds the different names in
// alphabetical order and fits nn.Config.Labels.
func Classes(names []string) (classes []int, labels []string) {
	labels = slices.Clone(names)
	slices.Sort(labels)
	labels = slices.Compact(labels)
	classes = make([]int, len(names))
	for i, name := range names {
		classes[i], _ = slices.BinarySearch(labels, name)
	}
	return classes, labels
}

package data

import (
	"fmt"
	"math/rand/v2"
)

// classer is implemented by data sets that know the classes of their samples
// without reading them.
type classer interface{ sampleClasses() ([]int, error) }

func (m *memory) sampleClasses() ([]int, error) {
	if m.perRow != 1 {
		return nil, errOneClass
	}
	return m.classes, nil
}

func (s *folder) sampleClasses() ([]int, error) { return s.classes, nil }

func (t *transformed) sampleClasses() ([]int, error) { return SampleClasses(t.set) }

func (s *subset) sampleClasses() ([]int, error) {
	all, err := SampleClasses(s.set)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(s.indices))
	for k, i := range s.indices {
		out[k] = all[i]
	}
	return out, nil
}

var errOneClass = fmt.Errorf("%w: needs one class per sample", ErrData)

// SampleClasses returns the class of every sample. For data sets of your own
// it reads all samples.
func SampleClasses(set Dataset) ([]int, error) {
	if set == nil {
		return nil, errNoSet
	}
	if s, ok := set.(classer); ok {
		return s.sampleClasses()
	}
	out := make([]int, 0, set.Len())
	const chunk = 64
	for from := 0; from < set.Len(); from += chunk {
		indices := make([]int, min(chunk, set.Len()-from))
		for i := range indices {
			indices[i] = from + i
		}
		b, err := set.Batch(indices)
		if err != nil {
			return nil, err
		}
		if len(b.Classes) != len(indices) {
			return nil, errOneClass
		}
		out = append(out, b.Classes...)
	}
	return out, nil
}

// count returns the number of samples of every class.
func count(classes []int, n int) ([]int, error) {
	out := make([]int, n)
	for _, c := range classes {
		if c >= n {
			return nil, fmt.Errorf("%w: class %d of %d", ErrData, c, n)
		}
		if c >= 0 {
			out[c]++
		}
	}
	return out, nil
}

// ClassWeights returns weights for nn.CrossEntropyConfig that make every class
// equally important, however many samples it has. The mean weight over all
// samples is one; classes without samples get zero.
func ClassWeights(set Dataset, classes int) ([]float64, error) {
	if classes < 1 {
		return nil, fmt.Errorf("%w: %d classes", ErrData, classes)
	}
	all, err := SampleClasses(set)
	if err != nil {
		return nil, err
	}
	n, err := count(all, classes)
	if err != nil {
		return nil, err
	}
	total, used := 0, 0
	for _, k := range n {
		total += k
		if k > 0 {
			used++
		}
	}
	out := make([]float64, classes)
	for c, k := range n {
		if k > 0 {
			out[c] = float64(total) / float64(used*k)
		}
	}
	return out, nil
}

// Balance returns a data set in which every class has as many samples as the
// most frequent one. Samples of rare classes appear several times, so combine
// it with random changes from Apply where possible. Use it for the training
// data only. A nil rng uses a randomly seeded source.
func Balance(set Dataset, rng *rand.Rand) (Dataset, error) {
	classes, err := SampleClasses(set)
	if err != nil {
		return nil, err
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	groups := map[int][]int{}
	var order []int // of the classes, because maps have none
	most := 0
	for i, c := range classes {
		if groups[c] == nil {
			order = append(order, c)
		}
		groups[c] = append(groups[c], i)
		most = max(most, len(groups[c]))
	}
	var indices []int
	for _, c := range order {
		g := groups[c]
		for n := most; n > 0; n -= len(g) {
			if n >= len(g) {
				indices = append(indices, g...)
				continue
			}
			for _, k := range rng.Perm(len(g))[:n] {
				indices = append(indices, g[k])
			}
		}
	}
	return &subset{set: set, indices: indices}, nil
}

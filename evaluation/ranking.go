package evaluation

import (
	"fmt"
	"io"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Ranking tells how far ahead the right answers are in a sorted list, for
// recommendations and search. Create it with NewRanking.
type Ranking struct {
	// Positions holds the places of the relevant items for every query,
	// starting at 1, the best first.
	Positions [][]int
}

// NewRanking sorts the items of every query by their score [queries, items], the
// highest first. relevant holds the numbers of the right items of every query.
// An item with the same score as a relevant one counts as ahead of it, so a
// network that gives all the same score is not rewarded.
func NewRanking(scores *tensor.Tensor, relevant [][]int) (*Ranking, error) {
	if scores == nil || scores.Dims() != 2 || scores.Dim(0) != len(relevant) {
		return nil, fmt.Errorf("%w: scores %v and right items for %d queries", ErrTargets, scores, len(relevant))
	}
	items := scores.Dim(1)
	e := &Ranking{Positions: make([][]int, len(relevant))}
	for q, want := range relevant {
		row := scores.Data()[q*items : (q+1)*items]
		right := make(map[int]bool, len(want))
		for _, i := range want {
			if i < 0 || i >= items {
				return nil, fmt.Errorf("%w: query %d: item %d of %d", ErrTargets, q, i, items)
			}
			right[i] = true
		}
		order := make([]int, 0, len(right))
		for i := range right {
			order = append(order, i)
		}
		slices.SortFunc(order, func(a, b int) int {
			switch {
			case row[a] > row[b]:
				return -1
			case row[a] < row[b]:
				return 1
			}
			return a - b
		})
		for k, i := range order {
			ahead := 0
			for j, s := range row {
				if !(s < row[i]) && !right[j] { // also NaN
					ahead++
				}
			}
			e.Positions[q] = append(e.Positions[q], ahead+k+1)
		}
	}
	return e, nil
}

// mean averages over the queries with at least one relevant item.
func (e *Ranking) mean(f func(positions []int) float64) float64 {
	var sum float64
	n := 0
	for _, p := range e.Positions {
		if len(p) > 0 {
			sum, n = sum+f(p), n+1
		}
	}
	return sum / float64(n) // NaN without any
}

func within(positions []int, k int) int {
	n := 0
	for _, p := range positions {
		if p <= k {
			n++
		}
	}
	return n
}

// HitRate returns the share of queries with at least one relevant item among the
// first k.
func (e *Ranking) HitRate(k int) float64 {
	return e.mean(func(p []int) float64 { return float64(min(within(p, k), 1)) })
}

// Recall returns the share of the relevant items that are among the first k, as
// the mean over all queries.
func (e *Ranking) Recall(k int) float64 {
	return e.mean(func(p []int) float64 { return float64(within(p, k)) / float64(len(p)) })
}

// MRR returns the mean reciprocal rank: 1 if the first item is always relevant,
// 0.5 if it is always the second.
func (e *Ranking) MRR() float64 {
	return e.mean(func(p []int) float64 { return 1 / float64(p[0]) })
}

// NDCG compares the first k places with the best possible order. Relevant items
// count more the further ahead they are; 1 is perfect.
func (e *Ranking) NDCG(k int) float64 {
	return e.mean(func(p []int) float64 {
		var got, best float64
		for i, at := range p {
			if at <= k {
				got += 1 / math.Log2(float64(at)+1)
			}
			if i < k {
				best += 1 / math.Log2(float64(i)+2)
			}
		}
		if best == 0 {
			return 0
		}
		return got / best
	})
}

// WriteSummary writes the most common measures.
func (e *Ranking) WriteSummary(w io.Writer) error {
	_, err := fmt.Fprintf(w, "queries: %d\nhit rate at 1: %.3f, at 10: %.3f\nrecall at 10: %.3f\nMRR: %.3f\nNDCG at 10: %.3f\n",
		len(e.Positions), e.HitRate(1), e.HitRate(10), e.Recall(10), e.MRR(), e.NDCG(10))
	return err
}

// similarities returns the cosine similarity of all rows of a with all of b.
func similarities(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	n, m, size := a.Dim(0), b.Dim(0), a.Dim(1)
	out, err := tensor.New(n, m)
	if err != nil {
		return nil, err
	}
	length := func(row []float32) float64 {
		var s float64
		for _, v := range row {
			s += float64(v) * float64(v)
		}
		return math.Sqrt(s) + 1e-12
	}
	lengths := make([]float64, m)
	for k := range m {
		lengths[k] = length(b.Data()[k*size : (k+1)*size])
	}
	for i := range n {
		x := a.Data()[i*size : (i+1)*size]
		l := length(x)
		for k := range m {
			var s float32
			for j, v := range b.Data()[k*size : (k+1)*size] {
				s += v * x[j]
			}
			out.Data()[i*m+k] = float32(float64(s) / l / lengths[k])
		}
	}
	return out, nil
}

// MatchRate is a metric for networks with two nn.Towers: the share of samples
// whose right partner is among the k most similar ones of the whole validation
// data. Samples with the same class count as right partners for each other.
func MatchRate(k int) nn.Metric {
	return nn.Metric{Name: fmt.Sprintf("match %d", k), Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		e, err := Matches(out, want.Classes)
		if err != nil {
			return 0, err
		}
		return e.HitRate(k), nil
	}}
}

// Matches ranks the second row of all samples by their similarity to the first
// one of every sample. out are the outputs [samples, 2, size] of a network with
// two nn.Towers. If classes is not nil, samples of the same class are right for
// each other, and every class is counted as one item.
func Matches(out *tensor.Tensor, classes []int) (*Ranking, error) {
	if out == nil || out.Dims() != 3 || out.Dim(1) != 2 || classes != nil && len(classes) != out.Dim(0) {
		return nil, fmt.Errorf("%w: matches need outputs [samples, 2, size], got %v and %d classes", ErrTargets, out, len(classes))
	}
	n, size := out.Dim(0), out.Dim(2)
	left, err := tensor.New(n, size)
	if err != nil {
		return nil, err
	}
	var right []float32
	items := map[int]int{}
	relevant := make([][]int, n)
	for i := range n {
		row := out.Data()[2*i*size : 2*(i+1)*size]
		copy(left.Data()[i*size:], row[:size])
		c := i
		if classes != nil {
			c = classes[i]
		}
		at, ok := items[c]
		if !ok {
			at = len(items)
			items[c] = at
			right = append(right, row[size:]...)
		}
		relevant[i] = []int{at}
	}
	all, err := tensor.FromSlice(right, len(items), size)
	if err != nil {
		return nil, err
	}
	scores, err := similarities(left, all)
	if err != nil {
		return nil, err
	}
	return NewRanking(scores, relevant)
}

// NearestNeighbor is a metric for networks that learn similarity, for example
// with nn.Contrastive: the share of samples whose most similar other sample in
// the validation data has the same class.
var NearestNeighbor = nn.Metric{Name: "nearest neighbor", Higher: true, Value: nearest}

func nearest(out *tensor.Tensor, want data.Batch) (float64, error) {
	if out == nil || out.Dims() < 2 || len(want.Classes) != out.Dim(0) || out.Dim(0) < 2 {
		return 0, fmt.Errorf("%w: outputs %v and %d classes", ErrTargets, out, len(want.Classes))
	}
	rows, err := out.Reshape(out.Dim(0), out.Len()/out.Dim(0))
	if err != nil {
		return 0, err
	}
	s, err := similarities(rows, rows)
	if err != nil {
		return 0, err
	}
	n, right := rows.Dim(0), 0
	for i := range n {
		row := s.Data()[i*n : (i+1)*n]
		row[i] = float32(math.Inf(-1))
		if want.Classes[nn.ArgMax(row)] == want.Classes[i] {
			right++
		}
	}
	return float64(right) / float64(n), nil
}

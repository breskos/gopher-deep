package evaluation

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func TestSymmetricSkipsZeros(t *testing.T) {
	values, _ := symmetric([]float64{1, 0, 0, 0, 2, 1, 0, 1, 3}, 3)
	slices.Sort(values)
	want := []float64{1, (5 - math.Sqrt(5)) / 2, (5 + math.Sqrt(5)) / 2}
	slices.Sort(want)
	for i := range want {
		if math.Abs(values[i]-want[i]) > 1e-9 {
			t.Fatalf("eigenvalues %v, want %v", values, want)
		}
	}
}

func TestRankingOfManyRelevant(t *testing.T) {
	row := []float32{0.1, 0.2, 0.3, 0.4, 0.4, 0.6}
	var scores []float32
	var relevant [][]int
	for range 8 {
		scores = append(scores, row...)
		relevant = append(relevant, []int{0, 1, 2, 3, 4, 5})
	}
	e, err := NewRanking(matrix(t, 6, scores...), relevant)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range e.Positions {
		if !slices.Equal(p, []int{1, 2, 3, 4, 5, 6}) {
			t.Fatalf("positions %v", p)
		}
	}
}

func TestSuspectsWithTies(t *testing.T) {
	e, err := NewClassification(nil, matrix(t, 2, 2, 0, 3, 0, 2, 0, 2, 0), []int{0, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	s := e.Suspects(5)
	if len(s) != 3 || s[0].Sample != 1 || s[1].Sample != 2 || s[2].Sample != 3 {
		t.Errorf("suspects %+v", s)
	}
}

func TestUncertaintyStops(t *testing.T) {
	net, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(4), nn.Dropout(0.3), nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.FromSlice([]float32{1, 2}, 2)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := Uncertainty(ctx, net, x, 5, nil); err != context.Canceled {
		t.Errorf("canceled: %v", err)
	}
	wrong, _ := tensor.New(3, 3)
	net.Params()[0].Value = wrong
	if _, _, err := Uncertainty(context.Background(), net, x, 5, nil); err == nil {
		t.Error("a broken network gave no error")
	}
}

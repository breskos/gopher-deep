package evaluation

import (
	"bytes"
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func values2(t *testing.T, v []float32, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice(v, shape...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestRanking(t *testing.T) {
	scores := values2(t, []float32{
		0.9, 0.1, 0.5, 0.3,
		0.9, 0.1, 0.5, 0.3,
		1, 1, 1, 1,
		0, 0, 0, 0,
	}, 4, 4)
	e, err := NewRanking(scores, [][]int{{0, 3}, {2}, {1}, nil})
	if err != nil {
		t.Fatal(err)
	}
	if want := [][]int{{1, 3}, {2}, {4}, nil}; !slices.EqualFunc(e.Positions, want, slices.Equal[[]int]) {
		t.Errorf("positions %v, want %v", e.Positions, want)
	}
	for name, c := range map[string][2]float64{
		"hit 1":    {e.HitRate(1), 1. / 3},
		"hit 2":    {e.HitRate(2), 2. / 3},
		"recall 2": {e.Recall(2), (0.5 + 1 + 0) / 3},
		"mrr":      {e.MRR(), (1 + 0.5 + 0.25) / 3},
		"ndcg":     {e.NDCG(10), ((1+0.5)/(1+1/math.Log2(3)) + 1/math.Log2(3) + 1/math.Log2(5)) / 3},
		"ndcg 0":   {e.NDCG(0), 0},
	} {
		if math.Abs(c[0]-c[1]) > 1e-9 {
			t.Errorf("%s: %v, want %v", name, c[0], c[1])
		}
	}
	var out bytes.Buffer
	if err := e.WriteSummary(&out); err != nil || !strings.Contains(out.String(), "queries: 4") {
		t.Errorf("%v\n%s", err, out.String())
	}
	if _, err := NewRanking(scores, nil); err == nil {
		t.Error("queries without right items must be an error")
	}
	if _, err := NewRanking(scores, [][]int{{0}, {4}, nil, nil}); err == nil {
		t.Error("unknown item")
	}
}

func TestMatches(t *testing.T) {
	// The second sample points to the partner of the first.
	out := values2(t, []float32{1, 0, 2, 0, 1, 0.1, 0, 3, 0, 1, 0, 2}, 3, 2, 2)
	e, err := Matches(out, nil)
	if err != nil {
		t.Fatal(err)
	}
	if e.HitRate(1) >= 1 || e.HitRate(3) != 1 {
		t.Errorf("%+v", e)
	}
	if e, err := Matches(out, []int{7, 7, 9}); err != nil || e.HitRate(1) != 1 {
		t.Errorf("with classes: %+v %v", e, err)
	}
	if v, err := MatchRate(3).Value(out, data.Batch{}); err != nil || v != 1 {
		t.Errorf("%v %v", v, err)
	}
	if _, err := MatchRate(1).Value(nil, data.Batch{}); err == nil {
		t.Error("nil outputs")
	}
	if v, err := NearestNeighbor.Value(values2(t, []float32{1, 0, 1, 0.1, 0, 1, 0.1, 1}, 4, 2), data.Batch{Classes: []int{0, 0, 1, 1}}); err != nil || v != 1 {
		t.Errorf("nearest neighbor %v %v", v, err)
	}
	if _, err := NearestNeighbor.Value(nil, data.Batch{}); err == nil {
		t.Error("nil outputs")
	}
}

func TestIntervals(t *testing.T) {
	want := values2(t, []float32{0, 5, 10, 1}, 4, 1)
	out := values2(t, []float32{-1, 1, 7, 6, 0, 1, 0, 2}, 4, 2) // the second row is crossed
	e, err := NewIntervals(out, want, 0.1, 0.9)
	if err != nil {
		t.Fatal(err)
	}
	if e.Coverage() != 0.5 || math.Abs(e.Expected()-0.8) > 1e-12 || e.Width() != 1.5 || e.Below(0) != 0.25 || e.Below(1) != 0.75 || !math.IsNaN(e.Below(2)) || e.Loss() <= 0 {
		t.Errorf("%v %v %v %v %v %v", e.Coverage(), e.Expected(), e.Width(), e.Below(0), e.Below(1), e.Loss())
	}
	var buf bytes.Buffer
	if err := e.WriteSummary(&buf); err != nil || !strings.Contains(buf.String(), "expected 0.800") {
		t.Errorf("%v\n%s", err, buf.String())
	}
	for _, room := range []int{0, 1} {
		if err := e.WriteSummary(&full{room}); err == nil {
			t.Error("a full disk must be an error")
		}
	}
	for _, levels := range [][]float64{nil, {0.1}, {0.9, 0.1}, {0, 0.5}, {0.5, 1}} {
		if _, err := NewIntervals(out, want, levels...); err == nil {
			t.Errorf("levels %v", levels)
		}
	}
	errs := &Regression{Predicted: values2(t, make([]float32, 19), 19, 1), Actual: values2(t, make([]float32, 19), 19, 1)}
	for i := range 19 {
		errs.Actual.Data()[i] = float32(i + 1)
	}
	if m := errs.Margin(0.9); m != 18 {
		t.Errorf("margin %v, want 18", m)
	}
	if !math.IsInf(errs.Margin(0.99), 1) || errs.Margin(0) != 0 {
		t.Error("extreme shares")
	}
}

type full struct{ room int }

func (f *full) Write(p []byte) (int, error) {
	if f.room--; f.room < 0 {
		return 0, bytes.ErrTooLarge
	}
	return len(p), nil
}

func TestIoU(t *testing.T) {
	out := values2(t, []float32{1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0}, 4, 3)
	e, err := NewClassification(nil, out, []int{0, 1, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if e.IoU("0") != 0.5 || math.Abs(e.IoU("1")-2./3) > 1e-9 || !math.IsNaN(e.IoU("2")) || !math.IsNaN(e.IoU("x")) || math.Abs(e.MeanIoU()-7./12) > 1e-9 {
		t.Errorf("%v %v %v", e.IoU("0"), e.IoU("1"), e.MeanIoU())
	}
}

// kinds returns samples of many classes. Every class has a place in 8
// dimensions, hidden in 40 values under much stronger changes that say nothing.
func kinds(t *testing.T, rng *rand.Rand, hidden, noise [][]float32, classes, per int) data.Dataset {
	var x []float32
	var ids []int
	for c := range classes {
		place := make([]float64, len(hidden))
		for i := range place {
			place[i] = rng.NormFloat64()
		}
		for range per {
			row := make([]float32, len(hidden[0]))
			for i, d := range hidden {
				for k, v := range d {
					row[k] += v * float32(place[i]+0.15*rng.NormFloat64())
				}
			}
			for _, d := range noise {
				f := float32(3 * rng.NormFloat64())
				for k, v := range d {
					row[k] += v * f
				}
			}
			x, ids = append(x, row...), append(ids, c)
		}
	}
	set, err := data.Classification(values2(t, x, len(ids), len(hidden[0])), ids)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

// A network that learns to compare must also recognize classes that it has
// never seen.
func TestLearnsSimilarity(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	directions := func(n int) [][]float32 {
		all := make([][]float32, n)
		for i := range all {
			all[i] = make([]float32, 40)
			for k := range all[i] {
				all[i][k] = float32(rng.NormFloat64())
			}
		}
		return all
	}
	hidden, noise := directions(8), directions(8)
	train, fresh := kinds(t, rng, hidden, noise, 60, 20), kinds(t, rng, hidden, noise, 30, 10)
	b, err := fresh.Batch(indices(fresh.Len()))
	if err != nil {
		t.Fatal(err)
	}
	plain, err := NearestNeighbor.Value(b.X, b)
	if err != nil {
		t.Fatal(err)
	}
	for name, loss := range map[string]nn.Loss{"contrastive": nn.Contrastive(0.1), "triplet": nn.Triplet(0.2)} {
		n, err := nn.New(nn.Config{Input: []int{40}, Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(16)}, Rand: synth.Rand(1)})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: 30, BatchSize: 128, LearningRate: 0.003, Loss: loss, Rand: synth.Rand(1)}); err != nil {
			t.Fatal(err)
		}
		out, want, err := nn.Outputs(context.Background(), n, fresh)
		if err != nil {
			t.Fatal(err)
		}
		score, err := NearestNeighbor.Value(out, want)
		t.Logf("%s: %.3f of new classes recognized, without network %.3f", name, score, plain)
		if err != nil || score < 0.9 || score < plain+0.2 {
			t.Errorf("%s: %v %v", name, score, err)
		}
	}
}

func indices(n int) []int {
	all := make([]int, n)
	for i := range all {
		all[i] = i
	}
	return all
}

// Two changed copies of every digit, no classes: what the network has learned
// must help to tell the digits apart.
func TestLearnsWithoutLabels(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a network")
	}
	all, err := synth.Digits(1500, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, test, err := data.Cut(all, 0.3)
	if err != nil {
		t.Fatal(err)
	}
	rng := synth.Rand(1)
	views, err := data.Views(train, 2, rng, data.Crop(0.7), data.Rotate(15), data.Noise(0.1))
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{2, 1, 28, 28}, Layers: []nn.Layer{nn.Twins(models.CNN(32)...)}, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	score := func() float64 {
		tower, err := n.Tower(0)
		if err != nil {
			t.Fatal(err)
		}
		out, want, err := nn.Outputs(context.Background(), tower, test)
		if err != nil {
			t.Fatal(err)
		}
		v, err := NearestNeighbor.Value(out, want)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	before := score()
	if _, err := nn.Fit(context.Background(), n, views, nil, nn.FitConfig{Epochs: 8, BatchSize: 128, Loss: nn.Contrastive(0.2), Rand: rng}); err != nil {
		t.Fatal(err)
	}
	after := score()
	t.Logf("nearest neighbor of the same kind: %.3f, untrained %.3f", after, before)
	if after < before+0.05 {
		t.Errorf("%.3f, untrained %.3f", after, before)
	}
}

// Users like items of their own kind. The network must find items that a user
// has not had before.
func TestRecommends(t *testing.T) {
	const users, items, kinds = 120, 60, 4
	rng := rand.New(rand.NewPCG(1, 1))
	var x, held []float32
	var ids, heldIDs []int
	for u := range users {
		order := rng.Perm(items / kinds)
		for k, o := range order[:10] {
			item := o*kinds + u%kinds
			if k < 8 {
				x, ids = append(x, float32(u), float32(item)), append(ids, item)
			} else {
				held, heldIDs = append(held, float32(u), float32(item)), append(heldIDs, item)
			}
		}
	}
	train, err := data.Classification(values2(t, x, len(ids), 2), ids)
	if err != nil {
		t.Fatal(err)
	}
	test, err := data.Classification(values2(t, held, len(heldIDs), 2), heldIDs)
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: models.Recommender(users, items, 16), Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	h, err := nn.Fit(context.Background(), n, train, test, nn.FitConfig{
		Epochs: 15, BatchSize: 64, LearningRate: 0.01, Loss: nn.MatchPairs(0.2), Metrics: []nn.Metric{MatchRate(15)}, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	// 15 of 60 items are of the right kind; guessing finds one of four.
	if got := h.Epochs[h.BestEpoch].Metrics["match 15"]; got < 0.9 {
		t.Errorf("only %.2f of the items among the best 15", got)
	}
}

// The noise grows with x, and the ranges must do the same.
func TestLearnsRanges(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	make1 := func(n int) data.Dataset {
		x, y := make([]float32, n), make([]float32, n)
		for i := range x {
			v := rng.Float64()*2 - 1
			x[i], y[i] = float32(v), float32(v*v+(0.1+0.4*max(v, 0))*rng.NormFloat64())
		}
		set, err := data.Regression(values2(t, x, n, 1), values2(t, y, n, 1))
		if err != nil {
			t.Fatal(err)
		}
		return set
	}
	train, test := make1(3000), make1(2000)
	fit := func(outputs int, loss nn.Loss) *nn.Network {
		n, err := nn.New(nn.Config{Input: []int{1}, Layers: []nn.Layer{nn.Dense(32), nn.Tanh(), nn.Dense(outputs)}, Rand: rng})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: 30, LearningRate: 0.01, Schedule: nn.CosineDecay(30), Loss: loss, Rand: rng}); err != nil {
			t.Fatal(err)
		}
		return n
	}
	n := fit(3, nn.Quantiles(0.1, 0.5, 0.9))
	out, want, err := nn.Outputs(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewIntervals(out, want.Y, 0.1, 0.5, 0.9)
	if err != nil {
		t.Fatal(err)
	}
	if c := e.Coverage(); math.Abs(c-0.8) > 0.04 {
		t.Errorf("%.3f of the targets inside, want 0.8", c)
	}
	width := func(x float32) float64 {
		y, err := n.Predict(values2(t, []float32{x}, 1))
		if err != nil {
			t.Fatal(err)
		}
		return float64(y[2] - y[0])
	}
	if a, b := width(-0.8), width(0.8); b < 2.5*a {
		t.Errorf("ranges of %.2f and %.2f, the second must be much wider", a, b)
	}
	g := fit(2, nn.Gaussian)
	y, err := g.Predict(values2(t, []float32{0.8}, 1))
	if d := math.Exp(float64(y[1]) / 2); err != nil || math.Abs(d-0.42) > 0.08 {
		t.Errorf("deviation %.3f, want 0.42, %v", d, err)
	}
	// Half of the new samples give the margin for the other half.
	plain := fit(1, nil)
	first, second, _ := data.Split(test, 0.5, rng)
	r1, err := Regress(context.Background(), plain, first)
	if err != nil {
		t.Fatal(err)
	}
	r2, err := Regress(context.Background(), plain, second)
	if err != nil {
		t.Fatal(err)
	}
	m, inside := r1.Margin(0.9), 0
	for i, a := range r2.Actual.Data() {
		if math.Abs(float64(a-r2.Predicted.Data()[i])) <= m {
			inside++
		}
	}
	if share := float64(inside) / float64(r2.Actual.Len()); math.Abs(share-0.9) > 0.03 {
		t.Errorf("%.3f inside the margin, want 0.9", share)
	}
}

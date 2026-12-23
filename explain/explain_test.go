package explain

import (
	"bytes"
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func seeded(n uint64) *rand.Rand { return rand.New(rand.NewPCG(n, n)) }

func random(t *testing.T, rng *rand.Rand, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	return x
}

func network(t *testing.T, input []int, layers ...nn.Layer) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func predict(t *testing.T, n *nn.Network, x *tensor.Tensor) []float32 {
	t.Helper()
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func TestSaliencyOfALinearNetwork(t *testing.T) {
	n := network(t, []int{4}, nn.Dense(3))
	x := random(t, seeded(2), 4)
	s, err := Saliency(n, x, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range s.Data() { // measured by a step of 1
		moved := x.Clone()
		moved.Data()[i]++
		if d := math.Abs(float64(predict(t, n, moved)[1] - predict(t, n, x)[1])); math.Abs(d-float64(v)) > 1e-5 {
			t.Errorf("value %d: %v, want %v", i, v, d)
		}
	}
	for _, p := range n.Params() {
		if p.Grad != nil {
			t.Errorf("%s has got a gradient", p.Name)
		}
	}
}

// The contributions add up to the difference between the outputs.
func TestIntegratedGradientsAreComplete(t *testing.T) {
	rng := seeded(3)
	sum := func(x *tensor.Tensor) (s float64) {
		for _, v := range x.Data() {
			s += float64(v)
		}
		return s
	}
	n := network(t, []int{2, 6, 6}, nn.Conv(4, 3), nn.SiLU(), nn.GlobalAvgPool(), nn.Dense(8), nn.Tanh(), nn.Dense(3))
	x, zero := random(t, rng, 2, 6, 6), random(t, rng, 2, 6, 6)
	clear(zero.Data())
	for name, base := range map[string]*tensor.Tensor{"zeros": nil, "other": random(t, rng, 2, 6, 6)} {
		g, err := IntegratedGradients(n, x, base, 2, 200)
		if err != nil {
			t.Fatal(err)
		}
		from := base
		if from == nil {
			from = zero
		}
		if want := float64(predict(t, n, x)[2] - predict(t, n, from)[2]); math.Abs(sum(g)-want) > 1e-3 || !slices.Equal(g.Shape(), x.Shape()) {
			t.Errorf("%s: sum %v, want %v", name, sum(g), want)
		}
	}

	// For tokens, the baseline are empty embeddings, whose output is the bias.
	words := network(t, []int{5}, nn.Embedding(10, 6), nn.Flatten(), nn.Dense(2))
	tokens, _ := tensor.FromSlice([]float32{1, 7, 3, 3, 0}, 5)
	g, err := IntegratedGradients(words, tokens, nil, 0, 3)
	if err != nil || g.Len() != 5 {
		t.Fatal(g, err)
	}
	bias := float64(words.Params()[2].Value.Data()[0])
	if want := float64(predict(t, words, tokens)[0]) - bias; math.Abs(sum(g)-want) > 1e-5 {
		t.Errorf("tokens: sum %v, want %v", sum(g), want)
	}
	if s, err := Saliency(words, tokens, 0); err != nil || s.Len() != 5 || slices.Min(s.Data()) <= 0 {
		t.Errorf("tokens: saliency %v %v", s, err)
	}
	if _, err := IntegratedGradients(words, tokens, tokens, 0, 3); err == nil {
		t.Error("no error for a baseline of tokens")
	}
	if _, err := IntegratedGradients(n, x, nil, 0, 0); err == nil {
		t.Error("no error for zero steps")
	}
}

// squares returns noisy images with a bright square; class 1 has a brighter
// frame around a hole.
func squares(t *testing.T, rng *rand.Rand, n int) (data.Dataset, *tensor.Tensor, [][2]int) {
	x := random(t, rng, n, 1, 16, 16)
	classes, places := make([]int, n), make([][2]int, n)
	for i := range x.Data() {
		x.Data()[i] *= 0.1
	}
	for i := range n {
		classes[i], places[i] = rng.IntN(2), [2]int{rng.IntN(12), rng.IntN(12)}
		for r := range 4 {
			for c := range 4 {
				if classes[i] == 1 && (r == 1 || r == 2) && (c == 1 || c == 2) {
					continue
				}
				x.Data()[i*256+(places[i][0]+r)*16+places[i][1]+c] = 1
			}
		}
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	return set, x, places
}

// Every method finds the square that decides.
func TestExplanationsFindTheObject(t *testing.T) {
	rng := seeded(5)
	set, _, _ := squares(t, rng, 600)
	n := network(t, []int{1, 16, 16}, nn.Conv(8, 3), nn.ReLU(), nn.Conv(16, 3), nn.ReLU(), nn.MaxPool(2), nn.Conv(16, 3), nn.ReLU(), nn.GlobalAvgPool(), nn.Dense(2))
	if _, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: 12, LearningRate: 0.01, Rand: rng}); err != nil {
		t.Fatal(err)
	}
	test, x, places := squares(t, rng, 30)
	e, err := evaluation.Classify(context.Background(), n, test)
	if err != nil || e.Accuracy() < 0.95 {
		t.Fatalf("accuracy %v: %v", e.Accuracy(), err)
	}
	methods := map[string]func(x *tensor.Tensor, class int) (*tensor.Tensor, error){
		"GradCAM": func(x *tensor.Tensor, c int) (*tensor.Tensor, error) { return GradCAM(n, x, c, "") },
		"IntegratedGradients": func(x *tensor.Tensor, c int) (*tensor.Tensor, error) {
			return IntegratedGradients(n, x, nil, c, 20)
		},
		"Saliency":  func(x *tensor.Tensor, c int) (*tensor.Tensor, error) { return Saliency(n, x, c) },
		"Occlusion": func(x *tensor.Tensor, c int) (*tensor.Tensor, error) { return Occlusion(n, x, c, 2, 0) },
	}
	for name, f := range methods {
		hits, all := 0, 0
		for i := range 30 {
			// GradCAM shows only what speaks for a class. The full squares are the
			// class without a hole, and nothing in the image speaks for that.
			if name == "GradCAM" && e.Predicted[i] == 0 {
				continue
			}
			all++
			one, _ := x.Row(i)
			heat, err := f(one, e.Predicted[i])
			if err != nil {
				t.Fatal(name, err)
			}
			top := 0
			for k, v := range heat.Data() {
				if v > heat.Data()[top] {
					top = k
				}
			}
			r, c := top/16-places[i][0], top%16-places[i][1]
			if r >= -2 && r < 6 && c >= -2 && c < 6 {
				hits++
			}
			if img, err := Overlay(one, heat); err != nil || img.Bounds().Dx() != 16 {
				t.Fatal(name, err)
			}
		}
		if all < 10 || hits*10 < all*8 { // a random place hits in about 1 of 4
			t.Errorf("%s finds only %d of %d squares", name, hits, all)
		}
	}
}

func TestOcclusionShapes(t *testing.T) {
	x := random(t, seeded(1), 6)
	row := network(t, []int{6}, nn.Dense(1))
	o, err := Occlusion(row, x, 0, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range row.Params()[0].Value.Data() {
		if math.Abs(float64(o.Data()[i]-w*x.Data()[i])) > 1e-5 {
			t.Errorf("value %d: %v", i, o.Data()[i])
		}
	}
	steps := network(t, []int{5, 3}, nn.Flatten(), nn.Dense(1))
	if o, err = Occlusion(steps, random(t, seeded(1), 5, 3), 0, 2, 0); err != nil || o.Len() != 5 || o.Data()[0] != o.Data()[1] || o.Data()[1] == o.Data()[2] {
		t.Errorf("sequence: %v %v", o, err)
	}
	if _, err := Occlusion(row, x, 0, 0, 0); err == nil {
		t.Error("no error for size 0")
	}
}

func TestAttention(t *testing.T) {
	n := network(t, []int{4, 8}, nn.Residual(nn.Attention(2)), nn.Residual(nn.Attention(4, nn.Causal())), nn.MeanSteps(), nn.Dense(2))
	maps, err := Attention(n, random(t, seeded(1), 4, 8))
	if err != nil || len(maps) != 2 || !slices.Equal(maps[0].Shape(), []int{2, 4, 4}) || !slices.Equal(maps[1].Shape(), []int{4, 4, 4}) {
		t.Fatal(maps, err)
	}
	for _, m := range maps {
		for o := 0; o < m.Len(); o += 4 {
			var sum float32
			for _, v := range m.Data()[o : o+4] {
				sum += v
			}
			if math.Abs(float64(sum-1)) > 1e-5 {
				t.Errorf("row adds up to %v", sum)
			}
		}
	}
	if maps[1].Data()[1] != 0 {
		t.Error("a causal layer looks ahead")
	}
	if _, err := Attention(network(t, []int{2}, nn.Dense(1)), random(t, seeded(1), 2)); err == nil {
		t.Error("no error without Attention")
	}
}

func TestPermutation(t *testing.T) {
	rng := seeded(6)
	x := random(t, rng, 300, 3)
	y := random(t, rng, 300, 1)
	n := network(t, []int{3}, nn.Dense(1))
	copy(n.Params()[0].Value.Data(), []float32{3, 0, 1})
	for i := range 300 {
		y.Data()[i] = 3*x.Data()[3*i] + x.Data()[3*i+2]
	}
	set, _ := data.Regression(x, y)
	got, err := Permutation(context.Background(), n, set, evaluation.MAE, 5, rng)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Column != 0 || got[1].Column != 2 || got[2].Column != 1 || got[2].Drop != 0 || !(got[0].Drop > 2*got[1].Drop) || got[0].Deviation == 0 {
		t.Errorf("%+v", got)
	}
	if _, err := Permutation(context.Background(), n, set, nn.Metric{}, 5, nil); err == nil {
		t.Error("no error without a metric")
	}
}

func TestFeaturesAndIndex(t *testing.T) {
	n := network(t, []int{3}, nn.Dense(5), nn.Tanh(), nn.Dense(2))
	x := random(t, seeded(7), 70, 3)
	set, _ := data.Classification(x, make([]int, 70))
	f, err := Features(context.Background(), n, set, "1")
	if err != nil || !slices.Equal(f.Shape(), []int{70, 5}) {
		t.Fatal(f, err)
	}
	out, err := Features(context.Background(), n, set, "2")
	if err != nil {
		t.Fatal(err)
	}
	row, _ := x.Row(69)
	if y := predict(t, n, row); math.Abs(float64(y[1]-out.Data()[69*2+1])) > 1e-5 {
		t.Errorf("%v, want %v", out.Data()[69*2:], y)
	}
	if _, err := Features(context.Background(), n, set, "9"); err == nil {
		t.Error("no error for an unknown layer")
	}

	index, err := NewIndex(f)
	if err != nil {
		t.Fatal(err)
	}
	twice := slices.Clone(f.Data()[15:20])
	for i := range twice {
		twice[i] *= 2
	}
	m, err := index.Search(twice, 3)
	if err != nil || len(m) != 3 || m[0].Row != 3 || math.Abs(m[0].Similarity-1) > 1e-5 || m[1].Similarity < m[2].Similarity {
		t.Errorf("%v %v", m, err)
	}
	if _, err := index.Search(twice[:2], 1); err == nil {
		t.Error("no error for a short row")
	}
	if _, err := NewIndex(row); err == nil {
		t.Error("no error for a single row")
	}
}

// With all components, PCA only turns the points: distances stay the same.
func TestPCA(t *testing.T) {
	x := random(t, seeded(8), 60, 4)
	for i := range 60 {
		x.Data()[4*i] *= 5
		x.Data()[4*i+1] = x.Data()[4*i] * 0.5
	}
	p, share, err := PCA(x, 4)
	if err != nil {
		t.Fatal(err)
	}
	if sum := share[0] + share[1] + share[2] + share[3]; math.Abs(sum-1) > 1e-6 || share[0] < 0.8 || share[3] > 1e-6 || !slices.IsSortedFunc(share, func(a, b float64) int {
		if a > b {
			return -1
		}
		return 1
	}) {
		t.Errorf("shares %v", share)
	}
	distance := func(v []float32, a, b int) (s float64) {
		for k := range 4 {
			d := float64(v[4*a+k] - v[4*b+k])
			s += d * d
		}
		return math.Sqrt(s)
	}
	for i := 1; i < 60; i++ {
		if a, b := distance(x.Data(), i, i-1), distance(p.Data(), i, i-1); math.Abs(a-b) > 1e-4 {
			t.Errorf("distance %v became %v", a, b)
		}
	}
	for _, c := range []int{0, 5} {
		if _, _, err := PCA(x, c); err == nil {
			t.Errorf("no error for %d components", c)
		}
	}
	x.Data()[0] = float32(math.NaN())
	if _, _, err := PCA(x, 1); err == nil {
		t.Error("no error for NaN")
	}
}

func TestTSNE(t *testing.T) {
	rng := seeded(9)
	x := random(t, rng, 150, 10)
	classes := make([]int, 150)
	for i := range 150 {
		classes[i] = i % 3
		x.Data()[i*10+classes[i]] += 8
	}
	p, err := TSNE(context.Background(), x, TSNEConfig{Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	for i := range 150 { // the nearest neighbor belongs to the same group
		best, at := math.Inf(1), 0
		for j := range 150 {
			a, b := float64(p.Data()[2*i]-p.Data()[2*j]), float64(p.Data()[2*i+1]-p.Data()[2*j+1])
			if d := a*a + b*b; i != j && d < best {
				best, at = d, j
			}
		}
		if classes[at] == classes[i] {
			right++
		}
	}
	if right < 148 {
		t.Errorf("%d of 150 neighbors belong together", right)
	}
	var b bytes.Buffer
	if err := WriteMap(&b, p, classes, []string{"a<b", "c", "d"}); err != nil || strings.Contains(b.String(), "a<b") || strings.Count(b.String(), "<circle") != 153 {
		t.Errorf("map %v: %d circles", err, strings.Count(b.String(), "<circle"))
	}
	if err := WriteMap(&b, x, nil, nil); err == nil {
		t.Error("no error for points with 10 values")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TSNE(ctx, x, TSNEConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: %v", err)
	}
	if _, err := TSNE(context.Background(), random(t, rng, 3, 2), TSNEConfig{}); err == nil {
		t.Error("no error for 3 rows")
	}
	same, _ := tensor.New(20, 2) // all rows are the same
	if p, err := TSNE(context.Background(), same, TSNEConfig{Rand: rng}); err != nil || math.IsNaN(float64(p.Data()[0])) {
		t.Errorf("equal rows: %v %v", p, err)
	}
}

func TestInvalidArguments(t *testing.T) {
	n := network(t, []int{3}, nn.Dense(2))
	good, bad := random(t, seeded(1), 3), random(t, seeded(1), 4)
	if _, err := Saliency(nil, good, 0); err == nil {
		t.Error("no error without a network")
	}
	if _, err := Saliency(n, bad, 0); !errors.Is(err, nn.ErrShape) {
		t.Errorf("shape: %v", err)
	}
	if _, err := Saliency(n, good, 2); err == nil {
		t.Error("no error for output 2 of 2")
	}
	if _, err := GradCAM(n, good, 0, ""); err == nil {
		t.Error("no error for a row in GradCAM")
	}
	if _, err := Overlay(good, good); err == nil {
		t.Error("no error for a row in Overlay")
	}
}

// In front of global average pooling and one Dense layer, the weights of the
// channels are those of the Dense layer.
func TestGradCAMFormula(t *testing.T) {
	n := network(t, []int{1, 6, 6}, nn.Conv(5, 3), nn.Tanh(), nn.GlobalAvgPool(), nn.Dense(3))
	x := random(t, seeded(4), 1, 6, 6)
	heat, err := GradCAM(n, x, 1, "1")
	if err != nil {
		t.Fatal(err)
	}
	one, _ := tensor.FromSlice(x.Data(), 1, 1, 6, 6)
	set, _ := data.Classification(one, []int{0})
	f, err := Features(context.Background(), n, set, "1")
	if err != nil {
		t.Fatal(err)
	}
	size := heat.Len()
	want := make([]float64, size)
	if f.Len() != 5*size {
		t.Fatalf("%d features for a map of %d", f.Len(), size)
	}
	weights := n.Params()[2].Value // [outputs, inputs]
	if weights.Dim(0) != 3 {
		t.Fatalf("weights %v", weights)
	}
	for k := range 5 {
		for i := range want {
			want[i] += float64(weights.Data()[1*5+k]) * float64(f.Data()[k*size+i])
		}
	}
	top := slices.Max(want)
	for i, w := range want {
		if math.Abs(float64(heat.Data()[i])-max(w, 0)/top) > 1e-4 {
			t.Fatalf("place %d: %v, want %v", i, heat.Data()[i], max(w, 0)/top)
		}
	}
	if _, err := GradCAM(n, x, 1, "3"); err == nil {
		t.Error("no error for a Dense layer")
	}
}

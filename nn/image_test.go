package nn

import (
	"context"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

func imageNet(t testing.TB) *Network {
	t.Helper()
	n, err := New(Config{
		Input: []int{2, 9, 8},
		Layers: []Layer{
			Sequential(Normalize([]float32{0.1, 0.2}, []float32{2, 0.5}), Conv(4, 3, NoBias())), BatchNorm(), ReLU(), MaxPool(3, Stride(2), Padding(1)),
			Residual(Conv(4, 3), ReLU()),
			Residual(Conv(6, 3, Stride(2)), BatchNorm()), AvgPool(2), Conv(5, 1, Padding(0)),
			GlobalAvgPool(), Residual(Dense(7)), BatchNorm(), Dense(3),
		},
		Labels: []string{"a", "b", "c"}, Rand: seeded(1),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestImageLayers(t *testing.T) {
	n := imageNet(t)
	want := [][]int{{4, 9, 8}, {4, 9, 8}, {4, 9, 8}, {4, 5, 4}, {4, 5, 4}, {6, 3, 2}, {6, 1, 1}, {5, 1, 1}, {5}, {7}, {7}, {3}}
	if !slices.EqualFunc(n.body.shapes, want, slices.Equal[[]int]) {
		t.Errorf("shapes %v", n.body.shapes)
	}
	set, err := data.Classification(random(t, seeded(2), 12, 2, 9, 8), []int{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 40, BatchSize: 6, LearningRate: 0.01, Rand: seeded(3)}); err != nil {
		t.Fatal(err)
	}
	if e, err := Evaluate(context.Background(), n, set); err != nil || e.Accuracy != 1 {
		t.Errorf("12 random images cannot be learned by heart: %+v %v", e, err)
	}
	checkRestore(t, n, random(t, seeded(4), 2, 9, 8))
}

// checkRestore saves and restores n and compares the predictions for x.
func checkRestore(t *testing.T, n *Network, x *tensor.Tensor) {
	t.Helper()
	arch, err := n.Architecture()
	if err != nil {
		t.Fatal(err)
	}
	saved := map[string][]float32{}
	for _, p := range n.Params() {
		saved[p.Name] = p.Value.Data()
	}
	m, err := Restore(arch, func(name string, _ []int) ([]float32, error) { return saved[name], nil })
	if err != nil {
		t.Fatal(err)
	}
	a, _ := n.Predict(x)
	if b, err := m.Predict(x); err != nil || !slices.Equal(a, b) {
		t.Errorf("restored network: %v, want %v (%v)", b, a, err)
	}
}

func TestImageLayerErrors(t *testing.T) {
	image, row := []int{1, 6, 6}, []int{4}
	c, bn := Conv(1, 3), BatchNorm()
	for name, tc := range map[string]struct {
		input  []int
		layers []Layer
		want   string
	}{
		"conv on a row":   {row, []Layer{Conv(1, 3)}, "[channels, height, width]"},
		"no filters":      {image, []Layer{Conv(0, 3)}, "invalid convolution"},
		"stride":          {image, []Layer{Conv(1, 3, Stride(0))}, "invalid convolution"},
		"padding":         {image, []Layer{Conv(1, 3, Padding(3))}, "smaller than the filter"},
		"large filter":    {image, []Layer{Conv(1, 9, Padding(0))}, "larger than the image"},
		"conv twice":      {image, []Layer{c, c}, ErrBuilt.Error()},
		"norm twice":      {image, []Layer{bn, bn}, ErrBuilt.Error()},
		"pool on a row":   {row, []Layer{MaxPool(2)}, "[channels, height, width]"},
		"normalize":       {image, []Layer{Normalize([]float32{1, 2}, []float32{1, 2})}, "2 mean values"},
		"deviation":       {image, []Layer{Normalize([]float32{1}, []float32{0})}, "positive"},
		"pool padding":    {image, []Layer{MaxPool(3, Padding(2))}, "invalid window"},
		"pool size":       {image, []Layer{AvgPool(7)}, "invalid window"},
		"pool bias":       {image, []Layer{MaxPool(2, NoBias())}, "only the options"},
		"normalize mean":  {image, []Layer{Normalize([]float32{float32(math.NaN())}, []float32{1})}, "invalid mean"},
		"global on a row": {row, []Layer{GlobalAvgPool()}, "[channels, height, width]"},
		"residual shape":  {image, []Layer{Residual(Flatten())}, "cannot be added"},
		"residual body":   {image, []Layer{Residual()}, "no layers"},
		"residual size":   {image, []Layer{Residual(Conv(1, 2, Padding(0)))}, "the shortcut into"},
	} {
		if _, err := New(Config{Input: tc.input, Layers: tc.layers}); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: got %v, want %q", name, err, tc.want)
		}
	}
}

func TestImagePredictorDoesNotAllocate(t *testing.T) {
	n := imageNet(t)
	x, _ := tensor.New(2, 9, 8)
	p := n.NewPredictor()
	_, _ = p.Predict(x)                                                                         // the first call reserves the memory
	if a := testing.AllocsPerRun(20, func() { _, _ = p.Predict(x) }); a != 0 && !raceDetector { // which empties a sync.Pool at random
		t.Errorf("Predict allocates %v times", a)
	}
}

func TestWorkersDoNotChangeTheResult(t *testing.T) {
	set, err := data.Classification(random(t, seeded(2), 30, 2, 9, 8), slices.Repeat([]int{0, 1, 2}, 10))
	if err != nil {
		t.Fatal(err)
	}
	train := func(workers int) []float32 {
		n := imageNet(t)
		if _, err := Fit(context.Background(), n, set, set, FitConfig{Epochs: 3, BatchSize: 13, Rand: seeded(3), Workers: workers}); err != nil {
			t.Fatal(err)
		}
		var all []float32
		for _, p := range n.Params() {
			all = append(all, p.Value.Data()...)
		}
		return all
	}
	want := train(1)
	for _, workers := range []int{2, 3, 16} {
		if !slices.Equal(train(workers), want) {
			t.Errorf("%d workers give another network than one", workers)
		}
	}
}

// Filters with gaps compute the same as a direct sum over the pixels, learn,
// keep their gaps and survive saving.
func TestDilatedConv(t *testing.T) {
	n, err := New(Config{Input: []int{2, 9, 8}, Layers: []Layer{Conv(3, 3, Dilation(2)), Conv(2, 2, Dilation(3), Stride(2), Padding(1), NoBias())}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	if want := [][]int{{3, 9, 8}, {2, 4, 4}}; !slices.EqualFunc(n.body.shapes, want, slices.Equal[[]int]) {
		t.Fatalf("shapes %v", n.body.shapes)
	}
	x := random(t, seeded(2), 2, 9, 8)
	got, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	// direct computes one layer.
	direct := func(in []float64, c, h, w int, l *conv, out []int) []float64 {
		weights, d := l.weight.Value.Data(), l.dilation
		y := make([]float64, out[0]*out[1]*out[2])
		for f := range out[0] {
			for i := range out[1] {
				for j := range out[2] {
					sum := 0.0
					if l.bias != nil {
						sum = float64(l.bias.Value.Data()[f])
					}
					for k := range c {
						for a := range l.size {
							for b := range l.size {
								p, q := i*l.stride-l.pad+a*d, j*l.stride-l.pad+b*d
								if p >= 0 && p < h && q >= 0 && q < w {
									sum += in[(k*h+p)*w+q] * float64(weights[((f*c+k)*l.size+a)*l.size+b])
								}
							}
						}
					}
					y[(f*out[1]+i)*out[2]+j] = sum
				}
			}
		}
		return y
	}
	in := make([]float64, 2*9*8)
	for i, v := range x.Data() {
		in[i] = float64(v)
	}
	first, second := n.body.layers[0].(*conv), n.body.layers[1].(*conv)
	want := direct(direct(in, 2, 9, 8, first, []int{3, 9, 8}), 3, 9, 8, second, []int{2, 4, 4})
	for i := range want {
		if math.Abs(float64(got[i])-want[i]) > 1e-4 {
			t.Fatalf("value %d is %v, want %v", i, got[i], want[i])
		}
	}
	set, err := data.Regression(random(t, seeded(3), 8, 2, 9, 8), random(t, seeded(4), 8, 32))
	if err != nil {
		t.Fatal(err)
	}
	before := slices.Clone(first.weight.Value.Data())
	if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 3, BatchSize: 4, LearningRate: 0.01, Rand: seeded(5)}); err != nil {
		t.Fatal(err)
	}
	if slices.Equal(before, first.weight.Value.Data()) || len(before) != 3*2*9 {
		t.Error("the filters did not learn or have the wrong size")
	}
	checkRestore(t, n, x)
}

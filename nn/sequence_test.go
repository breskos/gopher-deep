package nn

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

func sequenceNet(t testing.TB) *Network {
	t.Helper()
	n, err := New(Config{
		Input: []int{7},
		Layers: []Layer{
			Embedding(5, 6), Positions(), Residual(LayerNorm(), Attention(2), GELU()), Attention(3, Causal()), Conv1D(8, 3), ReLU(), Conv1D(8, 2, Stride(2), NoBias()),
			Residual(GRU(8)), LSTM(9), LastStep(), Dense(3),
		},
		Labels: []string{"a", "b", "c"}, Rand: seeded(1),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// tokens returns n random sequences of 7 tokens below 5.
func tokens(t testing.TB, n int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(n, 7)
	if err != nil {
		t.Fatal(err)
	}
	rng := seeded(2)
	for i := range x.Data() {
		x.Data()[i] = float32(rng.IntN(5))
	}
	return x
}

func TestSequenceLayers(t *testing.T) {
	n := sequenceNet(t)
	want := [][]int{{7, 6}, {7, 6}, {7, 6}, {7, 6}, {7, 8}, {7, 8}, {3, 8}, {3, 8}, {3, 9}, {9}, {3}}
	if !slices.EqualFunc(n.body.shapes, want, slices.Equal[[]int]) {
		t.Errorf("shapes %v", n.body.shapes)
	}
	x := tokens(t, 24)
	set, err := data.Classification(x, slices.Repeat([]int{0, 1, 2}, 8))
	if err != nil {
		t.Fatal(err)
	}
	var first []float32
	for _, workers := range []int{1, 4} {
		n := sequenceNet(t)
		if _, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 60, BatchSize: 12, LearningRate: 0.01, Rand: seeded(3), Workers: workers}); err != nil {
			t.Fatal(err)
		}
		if e, err := Evaluate(context.Background(), n, set); err != nil || e.Accuracy != 1 {
			t.Errorf("24 random sequences cannot be learned by heart: %+v %v", e, err)
		}
		row, _ := x.Row(0)
		checkRestore(t, n, row)
		y, err := n.Predict(row)
		if err != nil {
			t.Fatal(err)
		}
		if first == nil {
			first = y
		} else if !slices.Equal(first, y) {
			t.Errorf("%d workers give another network than one", workers)
		}
	}
}

func TestReduceSteps(t *testing.T) {
	x, _ := tensor.New(3, 2)
	copy(x.Data(), []float32{1, 9, 5, 2, 3, 4})
	for _, tc := range []struct {
		layer Layer
		want  []float32
	}{{LastStep(), []float32{3, 4}}, {MeanSteps(), []float32{3, 5}}, {MaxSteps(), []float32{5, 9}}} {
		n, err := New(Config{Input: []int{3, 2}, Layers: []Layer{tc.layer}})
		if err != nil {
			t.Fatal(err)
		}
		y, err := n.Predict(x)
		if err != nil || len(y) != 2 || max(y[0]-tc.want[0], tc.want[0]-y[0], y[1]-tc.want[1], tc.want[1]-y[1]) > 1e-6 {
			t.Errorf("%s: %v %v, want %v", layerName(tc.layer), y, err, tc.want)
		}
		checkRestore(t, n, x)
	}
}

func TestSequenceLayerErrors(t *testing.T) {
	sequence, row := []int{6, 2}, []int{4}
	e, g, c := Embedding(3, 4), GRU(2), Conv1D(2, 3)
	a, p, l := Attention(1), Positions(), LayerNorm()
	for name, tc := range map[string]struct {
		input  []int
		layers []Layer
		want   string
	}{
		"no entries":      {row, []Layer{Embedding(0, 3)}, "invalid embedding"},
		"embedding twice": {row, []Layer{e, e}, ErrBuilt.Error()},
		"GRU on a row":    {row, []Layer{GRU(3)}, "[steps, values]"},
		"GRU without":     {sequence, []Layer{GRU(0)}, "at least one value"},
		"GRU twice":       {sequence, []Layer{g, g}, ErrBuilt.Error()},
		"conv on a row":   {row, []Layer{Conv1D(1, 3)}, "[steps, values]"},
		"long gaps":       {sequence, []Layer{Conv1D(1, 3, Dilation(9), Padding(0))}, "longer than the sequence"},
		"negative gap":    {sequence, []Layer{Conv1D(1, 3, Dilation(-1))}, "Dilation -1"},
		"past and pad":    {sequence, []Layer{Conv1D(1, 3, PastOnly(), Padding(1))}, "sets the padding itself"},
		"wide padding":    {sequence, []Layer{Conv1D(1, 3, Padding(3))}, "smaller than the 3 steps"},
		"gaps in volumes": {[]int{1, 6, 6, 6}, []Layer{Conv(1, 3, Dilation(2))}, "works with images"},
		"gaps, negative":  {[]int{1, 6, 6}, []Layer{Conv(1, 3, Dilation(-1))}, "works with images"},
		"gaps too wide":   {[]int{1, 6, 6}, []Layer{Conv(1, 3, Dilation(4), Padding(0))}, "larger than the image"},
		"past in images":  {[]int{1, 6, 6}, []Layer{Conv(1, 3, PastOnly())}, "option for Conv1D"},
		"negative border": {sequence, []Layer{Conv1D(1, 3, Padding(-1))}, "invalid convolution"},
		"no filters":      {sequence, []Layer{Conv1D(0, 3)}, "invalid convolution"},
		"long filter":     {sequence, []Layer{Conv1D(1, 9, Padding(0))}, "longer than the sequence"},
		"conv twice":      {sequence, []Layer{c, c}, ErrBuilt.Error()},
		"attention row":   {row, []Layer{Attention(1)}, "[steps, values]"},
		"heads":           {sequence, []Layer{Attention(3)}, "among 3 heads"},
		"attention twice": {sequence, []Layer{a, a}, ErrBuilt.Error()},
		"positions row":   {row, []Layer{Positions()}, "[steps, values]"},
		"positions twice": {sequence, []Layer{p, p}, ErrBuilt.Error()},
		"norm twice":      {row, []Layer{l, l}, ErrBuilt.Error()},
		"last of a row":   {row, []Layer{LastStep()}, "[steps, values]"},
	} {
		if _, err := New(Config{Input: tc.input, Layers: tc.layers}); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: got %v, want %q", name, err, tc.want)
		}
	}
	n := sequenceNet(t)
	x, _ := tensor.New(7)
	x.Data()[3] = 5
	if _, err := n.Predict(x); err == nil || !strings.Contains(err.Error(), "row number") {
		t.Errorf("unknown token: %v", err)
	}
}

func TestSequencePredictorDoesNotAllocate(t *testing.T) {
	x, _ := tensor.New(7)
	p := sequenceNet(t).NewPredictor()
	_, _ = p.Predict(x)
	if a := testing.AllocsPerRun(20, func() { _, _ = p.Predict(x) }); a != 0 && !raceDetector { // which empties a sync.Pool at random
		t.Errorf("Predict allocates %v times", a)
	}
}

// Filters with gaps that see only the past, compared with loops, and a step in
// the future must not matter.
func TestPastOnly(t *testing.T) {
	const steps, values, filters, size, gap = 9, 2, 3, 3, 2
	n := mustNew(t, []int{steps, values}, Conv1D(filters, size, PastOnly(), Dilation(gap)))
	x := random(t, seeded(3), steps, values)
	w, b := n.Params()[0].Value.Data(), n.Params()[1].Value.Data()
	b[1] = 0.5
	want := make([]float32, steps*filters)
	for s := range steps {
		for f := range filters {
			sum := b[f]
			for k := range size {
				if at := s - (size-1-k)*gap; at >= 0 {
					for v := range values {
						sum += w[(f*size+k)*values+v] * x.Data()[at*values+v]
					}
				}
			}
			want[s*filters+f] = sum
		}
	}
	got, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if !near(got, want, 1e-5) {
		t.Errorf("%v\n%v", got, want)
	}
	x.Data()[(steps-1)*values]++
	changed, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if last := (steps - 1) * filters; !near(changed[:last], got[:last], 0) || near(changed[last:], got[last:], 1e-3) {
		t.Errorf("a new last step changes %v to %v", got, changed)
	}
}

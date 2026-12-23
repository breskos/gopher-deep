package nn

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func seeded(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed)) }

func random(t testing.TB, rng *rand.Rand, shape ...int) *tensor.Tensor {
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

func classifier(t testing.TB) *Network {
	t.Helper()
	n, err := New(Config{
		Input:  []int{2, 3},
		Layers: []Layer{Flatten(), Dense(8), Sequential(Tanh(), Dropout(0.5)), Dense(8), Sigmoid(), Dense(8), ReLU(), Dense(3)},
		Labels: []string{"a", "b", "c"},
		Rand:   seeded(1),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// lying announces another shape than it returns.
type lying struct{ Layer }

func (lying) Build(*Builder, []int) ([]int, error) { return []int{5}, nil }

// sameName creates two parameters with one name.
type sameName struct{ Layer }

func (sameName) Build(b *Builder, in []int) ([]int, error) {
	b.Constant("x", 0, 1)
	b.Buffer("x", 0, 1)
	return in, nil
}

type noShape struct{ Layer }

func (noShape) Build(*Builder, []int) ([]int, error) { return nil, nil }

type failing struct{ Layer }

func (failing) Forward(t *grad.Tape, _ *grad.Var) *grad.Var { return t.Fail(errors.New("broken")) }

func TestNewErrors(t *testing.T) {
	used := Dense(2)
	block := Sequential(ReLU())
	for name, c := range map[string]struct {
		cfg  Config
		want string
	}{
		"no input":       {Config{Layers: []Layer{ReLU()}}, "invalid input shape"},
		"bad input":      {Config{Input: []int{0}, Layers: []Layer{ReLU()}}, "invalid input shape"},
		"no layers":      {Config{Input: []int{2}}, "no layers"},
		"nil layer":      {Config{Input: []int{2}, Layers: []Layer{ReLU(), nil}}, "layer 1 is nil"},
		"dense size":     {Config{Input: []int{2}, Layers: []Layer{Dense(0)}}, "layer 0 (dense)"},
		"huge dense":     {Config{Input: []int{2}, Layers: []Layer{Dense(math.MaxInt)}}, "too large"},
		"dropout rate":   {Config{Input: []int{2}, Layers: []Layer{ReLU(), Dropout(1)}}, "layer 1 (dropout)"},
		"nested":         {Config{Input: []int{2}, Layers: []Layer{Sequential(ReLU(), Dense(-1))}}, "layer 0 (sequential): input [2]: layer 1 (dense)"},
		"labels":         {Config{Input: []int{2}, Layers: []Layer{Dense(3)}, Labels: []string{"a"}}, "1 labels, but the last layer returns [3]"},
		"dense twice":    {Config{Input: []int{2}, Layers: []Layer{used, used}}, ErrBuilt.Error()},
		"block twice":    {Config{Input: []int{2}, Layers: []Layer{block, block}}, ErrBuilt.Error()},
		"wrong announce": {Config{Input: []int{2}, Layers: []Layer{lying{ReLU()}}}, "announced [5]"},
		"same name":      {Config{Input: []int{2}, Layers: []Layer{sameName{ReLU()}}}, `"0.x" exists twice`},
		"no shape":       {Config{Input: []int{2}, Layers: []Layer{noShape{ReLU()}}}, "invalid output shape"},
		"failing":        {Config{Input: []int{2}, Layers: []Layer{failing{ReLU()}}}, "broken"},
	} {
		if _, err := New(c.cfg); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", name, err, c.want)
		}
	}
}

func TestPredict(t *testing.T) {
	n := classifier(t)
	x := random(t, seeded(2), 4, 2, 3)
	all, err := n.PredictBatch(x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		sample, _ := x.Row(i)
		y, err := n.Predict(sample)
		if err != nil {
			t.Fatal(err)
		}
		if row, _ := all.Row(i); !slices.Equal(y, row.Data()) {
			t.Errorf("sample %d: alone %v, in a batch %v", i, y, row.Data())
		}
		scores, err := n.Scores(sample)
		if err != nil {
			t.Fatal(err)
		}
		label, err := n.Classify(sample)
		if err != nil {
			t.Fatal(err)
		}
		if sum := scores["a"] + scores["b"] + scores["c"]; math.Abs(float64(sum)-1) > 1e-6 {
			t.Errorf("scores add up to %v", sum)
		}
		for l, s := range scores {
			if s > scores[label] {
				t.Errorf("Classify returned %q, but %q scores higher", label, l)
			}
		}
	}
	if _, err := n.Predict(x); !errors.Is(err, ErrShape) {
		t.Errorf("batch as sample: %v", err)
	}
	if _, err := n.Predict(nil); !errors.Is(err, ErrShape) {
		t.Errorf("nil: %v", err)
	}
	if _, err := n.Classify(x); !errors.Is(err, ErrShape) {
		t.Errorf("Classify: %v", err)
	}
	if _, err := n.Scores(x); !errors.Is(err, ErrShape) {
		t.Errorf("Scores: %v", err)
	}
	sample, _ := x.Row(0)
	if _, err := n.PredictBatch(sample); !errors.Is(err, ErrShape) {
		t.Errorf("sample as batch: %v", err)
	}
}

func TestPredictorDoesNotAllocate(t *testing.T) {
	n := classifier(t)
	x := random(t, seeded(3), 2, 3)
	p := n.NewPredictor()
	if a := testing.AllocsPerRun(50, func() { _, _ = p.Classify(x) }); a != 0 {
		t.Errorf("Classify allocates %v times", a)
	}
}

func TestConcurrentPredict(t *testing.T) {
	n := classifier(t)
	x := random(t, seeded(4), 2, 3)
	want, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				if y, err := n.Predict(x); err != nil || !slices.Equal(y, want) {
					t.Errorf("got %v, %v", y, err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestLabels(t *testing.T) {
	x := random(t, seeded(5), 4)
	plain, err := New(Config{Input: []int{4}, Layers: []Layer{Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := plain.Classify(x); !errors.Is(err, ErrNoLabels) {
		t.Errorf("Classify: %v", err)
	}
	if _, err := plain.Scores(x); !errors.Is(err, ErrNoLabels) {
		t.Errorf("Scores: %v", err)
	}
	steps, err := New(Config{Input: []int{3, 4}, Layers: []Layer{Dense(2)}, Labels: []string{"a", "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := steps.Classify(random(t, seeded(6), 3, 4)); err == nil {
		t.Error("a label per step cannot be returned as one label")
	}
	if ArgMax(nil) != -1 {
		t.Error("ArgMax(nil) must be -1")
	}
}

func TestDescription(t *testing.T) {
	n := classifier(t)
	var b strings.Builder
	if err := n.WriteSummary(&b); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"1 dense       [8]", "total", "227"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("summary misses %q:\n%s", want, b.String())
		}
	}
	if n.String() != "network [2 3] -> [3], 227 parameters" {
		t.Error(n.String())
	}
	if !slices.Equal(n.Input(), []int{2, 3}) || !slices.Equal(n.Output(), []int{3}) || len(n.Labels()) != 3 {
		t.Error("wrong shapes or labels")
	}
	if p := n.Params(); len(p) != 8 || p[0].Name != "1.weight" {
		t.Errorf("%d parameters, the first is %q", len(p), p[0].Name)
	}
}

func TestArchitecture(t *testing.T) {
	n := classifier(t)
	a, err := n.Architecture()
	if err != nil {
		t.Fatal(err)
	}
	saved := map[string][]float32{}
	for _, p := range n.Params() {
		saved[p.Name] = p.Value.Data()
	}
	source := func(name string, shape []int) ([]float32, error) { return slices.Clone(saved[name]), nil }
	m, err := Restore(a, source)
	if err != nil {
		t.Fatal(err)
	}
	x := random(t, seeded(1), 2, 3)
	want, _ := n.Predict(x)
	if got, err := m.Predict(x); err != nil || !slices.Equal(got, want) {
		t.Errorf("restored network returns %v, want %v (%v)", got, want, err)
	}
	b, err := m.Architecture()
	if err != nil || string(a) != string(b) {
		t.Errorf("%v\n%s\n%s", err, a, b)
	}
	custom, err := New(Config{Input: []int{2}, Layers: []Layer{struct{ Layer }{ReLU()}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := custom.Architecture(); !errors.Is(err, ErrCustomLayer) {
		t.Errorf("custom layer: %v", err)
	}
	deep := `{"type":"relu"}`
	for range 40 {
		deep = `{"type":"sequential","layers":[` + deep + `]}`
	}
	for _, bad := range []string{`{`, `{"input":[0],"layers":[]}`, `{"input":[2],"layers":[{"type":"dense","size":3}]}`, `{"input":[2],"layers":[{"type":"magic"}]}`, `{"input":[2],"layers":[` + deep + `]}`} {
		if _, err := Restore([]byte(bad), source); err == nil {
			t.Errorf("no error for %.40s", bad)
		}
	}
}

func TestTemperature(t *testing.T) {
	n := classifier(t)
	x := random(t, seeded(5), n.Input()...)
	sure, err := n.Scores(x)
	if err != nil {
		t.Fatal(err)
	}
	if n.Temperature() != 1 {
		t.Errorf("temperature %v", n.Temperature())
	}
	for _, bad := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		if n.SetTemperature(bad) == nil {
			t.Errorf("no error for %v", bad)
		}
	}
	if err := n.SetTemperature(4); err != nil {
		t.Fatal(err)
	}
	modest, err := n.Scores(x)
	if err != nil {
		t.Fatal(err)
	}
	// The logarithm of the ratio of two probabilities is divided by it.
	labels := n.Labels()
	ratio := func(s map[string]float32) float64 { return math.Log(float64(s[labels[0]] / s[labels[1]])) }
	if math.Abs(ratio(sure)-4*ratio(modest)) > 1e-4 {
		t.Errorf("%v became %v", sure, modest)
	}
	// It is part of the architecture.
	js, err := n.Architecture()
	if err != nil {
		t.Fatal(err)
	}
	values := map[string][]float32{}
	for _, p := range n.Params() {
		values[p.Name] = slices.Clone(p.Value.Data())
	}
	back, err := Restore(js, func(name string, _ []int) ([]float32, error) { return values[name], nil })
	if err != nil || back.Temperature() != 4 {
		t.Fatalf("restored %v: %v", back.Temperature(), err)
	}
	if _, err := Restore([]byte(strings.Replace(string(js), `"temperature":4`, `"temperature":-4`, 1)), func(name string, _ []int) ([]float32, error) { return values[name], nil }); err == nil {
		t.Error("no error for a negative temperature in a file")
	}
}

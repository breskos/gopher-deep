package diagnose

import (
	"bytes"
	"context"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var ctx = context.Background()

func network(t *testing.T, input []int, layers ...nn.Layer) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func spirals(t *testing.T, n int) data.Dataset {
	t.Helper()
	set, err := synth.SpiralSet(n, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func kinds(f []Finding) []string {
	out := make([]string, len(f))
	for i := range f {
		out[i] = f[i].Kind
	}
	return out
}

func TestInspect(t *testing.T) {
	set := spirals(t, 100)
	n := network(t, []int{2}, nn.Dense(8), nn.ReLU(), nn.Dense(3))
	r, err := Inspect(ctx, n, set, nil)
	if err != nil {
		t.Fatal(err)
	}
	relu := r.Layers[1]
	if relu.Units != 8 || relu.Zeros <= 0 || relu.Zeros >= 1 || r.Layers[0].Gradient <= 0 || r.Layers[0].Weight <= 0 || r.Bad() != nil || !(r.Loss > 0) {
		t.Errorf("%+v", r)
	}
	for _, p := range n.Params() {
		if slices.ContainsFunc(p.Grad.Data(), func(g float32) bool { return g != 0 }) {
			t.Error("gradients are left over")
		}
	}
	var b strings.Builder
	if err := r.WriteSummary(&b); err != nil || !strings.Contains(b.String(), "1 relu") {
		t.Errorf("%v\n%s", err, b.String())
	}

	// A bias far below zero kills every neuron.
	for i := range 8 {
		n.Params()[1].Value.Data()[i] = -100
	}
	if r, err = Inspect(ctx, n, set, nil); err != nil {
		t.Fatal(err)
	}
	if r.Layers[1].Dead != 8 || !slices.Contains(kinds(Explain(nil, r)), "dead units") {
		t.Errorf("dead units not found: %+v", r.Layers[1])
	}
	n.Params()[2].Value.Data()[0] = float32(math.NaN())
	if r, err = Inspect(ctx, n, set, nil); err != nil {
		t.Fatal(err)
	}
	if bad := r.Bad(); bad == nil || bad.Name != "2" || kinds(Explain(nil, r))[0] != "not finite" {
		t.Errorf("origin of the NaN: %+v", bad)
	}
	if _, err := Inspect(ctx, nil, set, nil); err == nil {
		t.Error("no network: no error")
	}

	images, err := synth.Digits(20, 1)
	if err != nil {
		t.Fatal(err)
	}
	r, err = Inspect(ctx, network(t, []int{1, 28, 28}, nn.Conv(4, 3), nn.ReLU(), nn.Flatten(), nn.Dense(10)), images, nil)
	if err != nil || r.Layers[1].Units != 4 {
		t.Errorf("units of an image: %+v %v", r.Layers[1], err)
	}
}

func TestVanishingGradients(t *testing.T) {
	var layers []nn.Layer
	for range 10 {
		layers = append(layers, nn.Dense(8), nn.Sigmoid())
	}
	r, err := Inspect(ctx, network(t, []int{2}, append(layers, nn.Dense(3))...), spirals(t, 64), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(kinds(Explain(nil, r)), "vanishing gradients") {
		t.Errorf("not found in %v", r.Layers)
	}
}

func TestExplainHistory(t *testing.T) {
	history := func(stop nn.StopReason, best int, train, val []float64) *nn.History {
		h := &nn.History{BestEpoch: best, Stop: stop}
		for i := range train {
			h.Epochs = append(h.Epochs, nn.EpochStats{Epoch: i, TrainLoss: train[i], ValLoss: val[i], HasVal: true, LearningRate: 0.001})
		}
		return h
	}
	for want, h := range map[string]*nn.History{
		"":                history(nn.StopPatience, 3, []float64{1, 0.5, 0.3, 0.25, 0.24}, []float64{1, 0.5, 0.35, 0.3, 0.31}),
		"overfitting":     history(nn.StopEpochs, 1, []float64{1, 0.5, 0.3, 0.1, 0.05}, []float64{1, 0.6, 0.8, 0.9, 1.1}),
		"not learning":    history(nn.StopPatience, 1, []float64{1, 1, 0.99, 0.99, 0.99}, []float64{1, 1, 1, 1, 1}),
		"unstable":        history(nn.StopPatience, 1, []float64{1, 0.8, 1.2, 0.9, 1.3, 0.9, 1.1}, []float64{1, 1, 1, 1, 1, 1, 1}),
		"still improving": history(nn.StopEpochs, 4, []float64{1, 0.8, 0.6, 0.5, 0.4}, []float64{1, 0.8, 0.6, 0.5, 0.4}),
		"diverged":        history(nn.StopDiverged, 0, []float64{1, math.NaN()}, []float64{1, math.NaN()}),
		"gap":             history(nn.StopPatience, 3, []float64{1, 0.5, 0.2, 0.1}, []float64{1, 0.6, 0.5, 0.45}),
	} {
		if got := strings.Join(kinds(Explain(h, nil)), ","); got != want {
			t.Errorf("found %q, want %q", got, want)
		}
	}
}

func TestReport(t *testing.T) {
	set := spirals(t, 300)
	train, val, err := data.Split(set, 0.3, synth.Rand(1))
	if err != nil {
		t.Fatal(err)
	}
	n := network(t, []int{2}, nn.Dense(32), nn.ReLU(), nn.Dense(32), nn.ReLU(), nn.Dense(3))
	m := NewMonitor(n, val)
	h, err := nn.Fit(ctx, n, train, val, nn.FitConfig{
		Epochs: 30, LearningRate: 0.01, Schedule: nn.OneCycle(30), Rand: synth.Rand(2), OnEpoch: m.OnEpoch, Metrics: []nn.Metric{evaluation.MacroF1},
	})
	if err != nil || m.Err() != nil {
		t.Fatal(err, m.Err())
	}
	if len(m.Inspections()) != 30 {
		t.Errorf("%d inspections", len(m.Inspections()))
	}
	r := m.Report(h)
	r.Title = "Spirals <1>"
	if r.Classification, err = evaluation.Classify(ctx, n, val); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "report.html")
	if dir := os.Getenv("REPORT_DIR"); dir != "" {
		path = filepath.Join(dir, "report.html")
	}
	if err := r.Save(path); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"Spirals &lt;1&gt;", "Learning rate", "macro f1", "Confusion matrix", "Size of the gradients", "</html>"} {
		if !bytes.Contains(b, []byte(want)) {
			t.Errorf("no %q in the report", want)
		}
	}
	if bytes.Contains(b, []byte("ZgotmplZ")) || bytes.Contains(b, []byte("NaN")) {
		t.Error("the page contains rejected or undefined values")
	}

	x, _ := tensor.FromSlice([]float32{1, 2, 3}, 3, 1)
	y, _ := tensor.FromSlice([]float32{1, 2, 4}, 3, 1)
	reg, err := evaluation.NewRegression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	var out strings.Builder
	if err := (&Report{Regression: reg}).WriteHTML(&out); err != nil || !strings.Contains(out.String(), "mean absolute error") {
		t.Error(err)
	}
	if err := r.Save(filepath.Join(t.TempDir(), "missing", "x.html")); err == nil {
		t.Error("missing folder: no error")
	}
}

// ResNet-18 needs about 1.8 billion multiply-adds for a photo.
func TestProfile(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{3, 224, 224}, Layers: models.ResNet18(1000)})
	if err != nil {
		t.Fatal(err)
	}
	c, err := Profile(context.Background(), n, 1)
	if err != nil {
		t.Fatal(err)
	}
	if c.Work < 1.80e9 || c.Work > 1.83e9 || c.Time <= 0 || c.Layers[1].Memory != 4*64*112*112 {
		t.Errorf("work %d, time %v, second layer %+v", c.Work, c.Time, c.Layers[1])
	}
	var b strings.Builder
	if err := c.WriteSummary(&b); err != nil || !strings.Contains(b.String(), "1.81 G") && !strings.Contains(b.String(), "1.82 G") {
		t.Errorf("%v\n%s", err, b.String())
	}
	if _, err := Profile(context.Background(), nil, 1); err == nil {
		t.Error("no error without a network")
	}
}

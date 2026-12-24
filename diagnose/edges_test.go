package diagnose

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

type broken struct{ data.Dataset }

var errDisk = errors.New("disk error")

func (broken) Batch([]int) (data.Batch, error) { return data.Batch{}, errDisk }

func TestInspectErrors(t *testing.T) {
	n, set := network(t, []int{2}, nn.Dense(3)), spirals(t, 30)
	gone, cancel := context.WithCancel(ctx)
	cancel()
	fails := func(tape *grad.Tape, _ *grad.Var, _ data.Batch) *grad.Var { return tape.Fail(errDisk) }
	for name, f := range map[string]func() (*Inspection, error){
		"network":  func() (*Inspection, error) { return Inspect(ctx, nil, set, nil) },
		"canceled": func() (*Inspection, error) { return Inspect(gone, n, set, nil) },
		"disk":     func() (*Inspection, error) { return Inspect(ctx, n, broken{set}, nil) },
		"loss":     func() (*Inspection, error) { return Inspect(ctx, n, set, fails) },
	} {
		if r, err := f(); err == nil {
			t.Errorf("%s: %v", name, r)
		}
	}
	// An error of the monitor must not stop the training, but be reported.
	m := NewMonitor(n, broken{set})
	if !m.OnEpoch(nn.EpochStats{}) || !errors.Is(m.Err(), errDisk) || len(m.Inspections()) != 0 {
		t.Errorf("monitor: %v", m.Err())
	}
}

// Networks for values use the squared error, and broken weights are counted.
func TestInspectValues(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{1, 2, 3, 4}, 4, 1)
	set, err := data.Regression(x, x)
	if err != nil {
		t.Fatal(err)
	}
	n := network(t, []int{1}, nn.Dense(1))
	copy(n.Params()[0].Value.Data(), []float32{2})
	r, err := Inspect(ctx, n, set, nil)
	if err != nil || math.Abs(r.Loss-7.5) > 1e-6 { // the mean of 1, 4, 9 and 16
		t.Errorf("%+v %v", r, err)
	}
	n.Params()[0].Value.Data()[0] = float32(math.NaN())
	if r, err = Inspect(ctx, n, set, nil); err != nil || r.Bad() == nil {
		t.Errorf("%+v %v", r, err)
	}
	found := Explain(nil, r)
	if len(found) != 1 || found[0].Kind != "not finite" || !strings.HasPrefix(found[0].String(), string(Problem)+": The first NaN") {
		t.Errorf("%v", found)
	}
}

func TestExplainMore(t *testing.T) {
	h := &nn.History{Stop: nn.StopPatience}
	for i, v := range []float64{1, 0.6, 0.4} {
		h.Epochs = append(h.Epochs, nn.EpochStats{Epoch: i, TrainLoss: v, Skipped: i})
	}
	if f := Explain(h, nil); len(f) != 1 || f[0].Kind != "skipped steps" || !strings.HasPrefix(f[0].Text, "3 steps") {
		t.Errorf("%v", f)
	}
	r := &Inspection{}
	for i, g := range []float64{0.001, 0.002, 0.003, 500} {
		l := Layer{Units: 2, Deviation: 1, Gradient: g}
		l.Name, l.Type = string(rune('0'+i)), "dense"
		r.Layers = append(r.Layers, l)
	}
	if f := Explain(nil, r); len(f) != 1 || f[0].Kind != "exploding gradients" || !strings.Contains(f[0].Text, "layer 3") {
		t.Errorf("%v", f)
	}
}

func TestChart(t *testing.T) {
	draw := func(log bool, v ...float64) string {
		return string(chart{Title: "a<b", Log: log, Marker: -1, Lines: []line{{Name: "x", Values: v}}}.SVG())
	}
	if s := draw(false); s != "" {
		t.Errorf("a chart of nothing: %s", s)
	}
	if s := draw(true, 0, -1); s != "" {
		t.Errorf("no value can be drawn: %s", s)
	}
	if s := draw(false, 5); !strings.Contains(s, "<circle") || !strings.Contains(s, "a&lt;b") {
		t.Errorf("one point: %s", s)
	}
	// A gap divides the line in two.
	if s := draw(false, 1, 2, math.NaN(), 3, 4); strings.Contains(s, "NaN") || strings.Count(s, "M") != 2 {
		t.Errorf("gap: %s", s)
	}
	if s := draw(true, 0, 1, 100); strings.Contains(s, "NaN") || strings.Contains(s, "Inf") {
		t.Errorf("logarithm: %s", s)
	}
}

// Values that are not defined are shown as a dash.
func TestReportWithGaps(t *testing.T) {
	out, _ := tensor.FromSlice([]float32{2, 1, 0, 3, 1, 0}, 2, 3)
	e, err := evaluation.NewClassification([]string{"a", "b", "c"}, out, []int{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	h := &nn.History{Epochs: []nn.EpochStats{
		{TrainLoss: 1, LearningRate: 0.1, Metrics: map[string]float64{"f1": 0.5}},
		{Epoch: 1, TrainLoss: 0.5, LearningRate: 0.1},
	}}
	var b strings.Builder
	if err := (&Report{History: h, Classification: e}).WriteHTML(&b); err != nil {
		t.Fatal(err)
	}
	if s := b.String(); !strings.Contains(s, "–") || strings.Contains(s, "NaN") || strings.Contains(s, "Learning rate") {
		t.Error("the report shows undefined values or a chart of a constant")
	}
}

func TestProfileErrors(t *testing.T) {
	if _, err := Profile(context.Background(), nil, 1); err == nil {
		t.Error("no error without a network")
	}
	now := false
	n := network(t, []int{2}, refuses{&now})
	now = true
	if _, err := Profile(context.Background(), n, 1); !errors.Is(err, errDisk) {
		t.Errorf("a layer that fails: %v", err)
	}
	for n, want := range map[int64]string{12: "12 ", 3500: "3.5 k", 2e6: "2 M", 5e12: "5e+03 G"} {
		if got := short(n); got != want {
			t.Errorf("%d: %q, want %q", n, got, want)
		}
	}
}

// refuses is a layer that cannot compute anything once now is set. nn.New needs
// a layer that works.
type refuses struct{ now *bool }

func (refuses) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }

func (l refuses) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if *l.now {
		return t.Fail(errDisk)
	}
	return x
}

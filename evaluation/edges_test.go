package evaluation

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

// broken is a data set on a disk that fails.
type broken struct{ data.Dataset }

var errDisk = errors.New("disk error")

func (broken) Batch([]int) (data.Batch, error) { return data.Batch{}, errDisk }

// Values that are not defined must be NaN and never a number that looks good.
func TestUndefinedValues(t *testing.T) {
	e := example(t)
	tags, err := NewMultiLabel(nil, matrix(t, 2, -1, 2, -1, 2), matrix(t, 2, 0, 1, 0, 1), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func(string) float64{
		"precision": e.Precision, "recall": e.Recall, "specificity": e.Specificity, "f1": e.F1, "auc": e.AUC,
		"precision of tags": tags.Precision, "recall of tags": tags.Recall, "f1 of tags": tags.F1, "auc of tags": tags.AUC,
	} {
		near(t, name, f("fish"), math.NaN())
	}
	// Without labels, the numbers are the names. Label 0 occurs nowhere.
	near(t, "label 0", tags.F1("0"), math.NaN())
	near(t, "label 1", tags.F1("1"), 1)
	near(t, "macro f1", tags.MacroF1(), 1)
	none, err := NewMultiLabel(nil, matrix(t, 1, -1, -1), matrix(t, 1, 0, 0), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "macro f1 without tags", none.MacroF1(), math.NaN())
	one, err := NewClassification(nil, matrix(t, 2, 2, 1, 3, 1), []int{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "macro auc of one class", one.mean(one.auc), math.NaN())
}

func TestMetricValues(t *testing.T) {
	out := matrix(t, 2, 3, 0, 0, 3, 3, 0)
	classes := data.Batch{Classes: []int{0, 1, 1}}
	for _, c := range []struct {
		metric nn.Metric
		want   data.Batch
		value  float64
	}{
		{F1(1), classes, 2.0 / 3}, {F1(7), classes, math.NaN()}, {F1(-1), classes, math.NaN()},
		{Accuracy, classes, 2.0 / 3}, {TopK(2), classes, 1},
		{MicroF1, data.Batch{Y: matrix(t, 2, 1, 0, 0, 1, 0, 1)}, 2.0 / 3},
		{MAE, data.Batch{Y: matrix(t, 2, 3, 0, 0, 3, 3, 6)}, 1},
	} {
		v, err := c.metric.Value(out, c.want)
		if err != nil {
			t.Errorf("%s: %v", c.metric.Name, err)
		}
		near(t, c.metric.Name, v, c.value)
		if _, err := c.metric.Value(out, data.Batch{}); !errors.Is(err, ErrTargets) {
			t.Errorf("%s without targets: %v", c.metric.Name, err)
		}
	}
}

func TestTag(t *testing.T) {
	x := matrix(t, 2, 1, -1, -2, 3)
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}, Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	copy(n.Params()[0].Value.Data(), []float32{1, 0, 0, 1})
	set, err := data.Regression(x, matrix(t, 2, 1, 0, 0, 0))
	if err != nil {
		t.Fatal(err)
	}
	e, err := Tag(context.Background(), n, set, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "label 0", e.F1("0"), 1)
	near(t, "label 1", e.Precision("1"), 0)
}

func TestDataErrors(t *testing.T) {
	ctx := context.Background()
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}, Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	set, err := data.Classification(matrix(t, 2, 1, 2, 3, 4), []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func() error{
		"Classify":    func() error { _, err := Classify(ctx, n, broken{set}); return err },
		"Regress":     func() error { _, err := Regress(ctx, n, broken{set}); return err },
		"Tag":         func() error { _, err := Tag(ctx, n, broken{set}, 0.5); return err },
		"Temperature": func() error { _, err := Temperature(ctx, n, broken{set}); return err },
	} {
		if err := f(); !errors.Is(err, errDisk) {
			t.Errorf("%s: %v", name, err)
		}
	}
	n.Params()[0].Value.Data()[0] = float32(math.NaN())
	if v, err := Temperature(ctx, n, set); err == nil {
		t.Errorf("temperature %v for a broken network", v)
	}
	if _, _, err := Uncertainty(context.Background(), n, matrix(t, 2, 1, 2), 5, nil); err == nil {
		t.Error("a sample of the wrong shape was accepted")
	}
}

func TestWorstAndEqual(t *testing.T) {
	e, err := NewRegression(matrix(t, 1, 1, 2, 3, 4), matrix(t, 1, 1, 5, 2, 5))
	if err != nil {
		t.Fatal(err)
	}
	if w := e.Worst(9); len(w) != 4 || w[0].Actual != 5 || w[0].Predicted != 2 || w[1].Predicted != 3 || w[3].Predicted != 1 {
		t.Errorf("%+v", w)
	}
	// Rows without a target must not count in the bins.
	table, _ := example(t).Calibration(1)
	if table[0].Count != 5 {
		t.Errorf("%d rows, want 5", table[0].Count)
	}
}

package evaluation

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func matrix(t *testing.T, cols int, v ...float32) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice(v, len(v)/cols, cols)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if !(math.Abs(got-want) < 1e-6) && !(math.IsNaN(got) && math.IsNaN(want)) {
		t.Errorf("%s: %g, want %g", name, got, want)
	}
}

// Five samples of cats and dogs and no bird; one row has no target.
func example(t *testing.T) *Classification {
	t.Helper()
	e, err := NewClassification([]string{"cat", "dog", "bird"}, matrix(t, 3,
		3, 1, 0, // cat, right
		2, 1, 0, // cat, right
		0, 1, 5, // cat, taken for a bird, and sure
		1, 2, 0, // dog, right
		2, 1, 0, // dog, taken for a cat
		9, 9, 9,
	), []int{0, 0, 0, 1, 1, -1})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestClassification(t *testing.T) {
	e := example(t)
	near(t, "accuracy", e.Accuracy(), 0.6)
	near(t, "top 2", e.TopK(2), 0.8)
	near(t, "top 3", e.TopK(3), 1)
	near(t, "precision", e.Precision("cat"), 2.0/3)
	near(t, "recall", e.Recall("cat"), 2.0/3)
	near(t, "f1 dog", e.F1("dog"), 2.0/3)
	near(t, "specificity", e.Specificity("cat"), 0.5)
	near(t, "precision of a bird", e.Precision("bird"), 0)
	near(t, "recall of a bird", e.Recall("bird"), math.NaN())
	near(t, "balanced accuracy", e.BalancedAccuracy(), (2.0/3+0.5)/2)
	near(t, "macro f1", e.MacroF1(), (2.0/3+2.0/3+0)/3)
	// Scores of cat: cats 0.84, 0.67, 0.007; dogs 0.24, 0.67. One tie.
	near(t, "auc", e.AUC("cat"), (2+1.5+0)/6)
	near(t, "auc of a bird", e.AUC("bird"), math.NaN())
	near(t, "unknown label", e.F1("cow"), math.NaN())
	w := e.Worst(2)
	if len(w) != 2 || w[0].Sample != 2 || w[0].Predicted != "bird" || w[0].Probability < 0.9 || len(e.Worst(99)) != 5 || len(e.Worst(-1)) != 0 {
		t.Errorf("worst: %+v", w)
	}
	if m := e.Mistakes(5); len(m) != 2 || m[0].Count != 1 || m[1] != (Mistake{"dog", "cat", 1, 0.5}) {
		t.Errorf("mistakes: %+v", m)
	}
	var b strings.Builder
	if err := errors.Join(e.WriteSummary(&b), e.WriteConfusionMatrix(&b)); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"cat       3        0.667      0.667", "bird      0        0.000      -", "accuracy  0.600", "cat                 2    0    1"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("no %q in\n%s", want, b.String())
		}
	}
}

func TestRegression(t *testing.T) {
	e, err := NewRegression(matrix(t, 2, 1, 10, 2, 20, 4, 30), matrix(t, 2, 1, 10, 2, 20, 3, 30))
	if err != nil {
		t.Fatal(err)
	}
	near(t, "mae", e.MAE(), 1.0/6)
	near(t, "rmse", e.RMSE(), math.Sqrt(1.0/6))
	near(t, "bias", e.Bias(), 1.0/6)
	near(t, "r2", e.R2(), (0.5+1)/2)
	if w := e.Worst(1); w[0] != (ValueError{2, 0, 3, 4}) {
		t.Errorf("worst: %+v", w)
	}
	flat, err := NewRegression(matrix(t, 1, 1, 2), matrix(t, 1, 3, 3))
	if err != nil {
		t.Fatal(err)
	}
	near(t, "r2 of equal targets", flat.R2(), math.NaN())
	var b strings.Builder
	if err := e.WriteSummary(&b); err != nil || !strings.Contains(b.String(), "r2                       0.750") {
		t.Errorf("%v\n%s", err, b.String())
	}
}

func TestMultiLabel(t *testing.T) {
	e, err := NewMultiLabel([]string{"red", "round"}, matrix(t, 2, 2, -1, 1, 1, -1, 3, -2, -2), matrix(t, 2, 1, 0, 0, 1, 1, 1, 0, 0), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "precision", e.Precision("red"), 0.5)
	near(t, "recall", e.Recall("red"), 0.5)
	near(t, "f1", e.F1("round"), 1)
	near(t, "micro f1", e.MicroF1(), 0.75)
	near(t, "macro f1", e.MacroF1(), 0.75)
	near(t, "exact match", e.ExactMatch(), 0.5)
	near(t, "auc", e.AUC("red"), 0.75)
	near(t, "unknown label", e.AUC("blue"), math.NaN())
	var b strings.Builder
	if err := e.WriteSummary(&b); err != nil || !strings.Contains(b.String(), "micro f1") {
		t.Error(err)
	}
}

func TestErrors(t *testing.T) {
	x := matrix(t, 2, 1, 2, 3, 4)
	for name, f := range map[string]func() error{
		"no classes":        func() error { _, err := NewClassification(nil, x, nil); return err },
		"number of classes": func() error { _, err := NewClassification(nil, x, []int{1}); return err },
		"class":             func() error { _, err := NewClassification(nil, x, []int{1, 2}); return err },
		"labels":            func() error { _, err := NewClassification([]string{"a"}, x, []int{1, 1}); return err },
		"only padding":      func() error { _, err := NewClassification(nil, x, []int{-1, -1}); return err },
		"values":            func() error { _, err := NewRegression(x, nil); return err },
		"tags":              func() error { _, err := NewMultiLabel([]string{"a"}, x, x, 0.5); return err },
	} {
		if err := f(); !errors.Is(err, ErrTargets) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := NewMultiLabel(nil, x, x, 1); err == nil {
		t.Error("threshold: no error")
	}
}

func TestTrainingWithMetrics(t *testing.T) {
	set, err := synth.SpiralSet(300, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, val, err := data.Split(set, 0.3, synth.Rand(1))
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(32), nn.ReLU(), nn.Dense(3)}, Labels: []string{"a", "b", "c"}, Rand: synth.Rand(2)})
	if err != nil {
		t.Fatal(err)
	}
	h, err := nn.Fit(context.Background(), n, train, val, nn.FitConfig{
		Epochs: 15, LearningRate: 0.01, Metrics: []nn.Metric{Accuracy, MacroF1, BalancedAccuracy, MacroAUC, TopK(2), F1(1)}, Monitor: "macro f1", Rand: synth.Rand(3),
	})
	if err != nil {
		t.Fatal(err)
	}
	e, err := Classify(context.Background(), n, val)
	if err != nil {
		t.Fatal(err)
	}
	best := h.Epochs[h.BestEpoch]
	near(t, "macro f1", e.MacroF1(), best.Metrics["macro f1"])
	near(t, "accuracy", e.Accuracy(), best.ValAccuracy)
	near(t, "loss", e.LogLoss(), best.ValLoss)

	x, y, err := synth.Friedman1(50, 1)
	if err != nil {
		t.Fatal(err)
	}
	values, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	n, err = nn.New(nn.Config{Input: []int{10}, Layers: []nn.Layer{nn.Dense(1)}})
	if err != nil {
		t.Fatal(err)
	}
	h, err = nn.Fit(context.Background(), n, values, values, nn.FitConfig{Epochs: 2, Metrics: []nn.Metric{MAE, RMSE, R2}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := Regress(context.Background(), n, values)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "mae", r.MAE(), h.Epochs[h.BestEpoch].Metrics["mae"])
}

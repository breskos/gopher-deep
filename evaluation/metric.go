package evaluation

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Metrics for nn.FitConfig.Metrics. The first ones are for classification, the
// next for regression, and MicroF1 is for several labels per sample with a
// threshold of 0.5.
var (
	Accuracy         = classes("accuracy", (*Classification).Accuracy)
	BalancedAccuracy = classes("balanced accuracy", (*Classification).BalancedAccuracy)
	MacroF1          = classes("macro f1", (*Classification).MacroF1)
	MacroAUC         = classes("macro auc", (*Classification).MacroAUC)
	MeanIoU          = classes("mean iou", (*Classification).MeanIoU)

	MAE  = values("mae", false, (*Regression).MAE)
	RMSE = values("rmse", false, (*Regression).RMSE)
	R2   = values("r2", true, (*Regression).R2)

	MicroF1 = nn.Metric{Name: "micro f1", Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		e, err := NewMultiLabel(nil, out, want.Y, 0.5)
		if err != nil {
			return 0, err
		}
		return e.MicroF1(), nil
	}}
)

// TopK returns the metric Classification.TopK.
func TopK(k int) nn.Metric {
	return classes(fmt.Sprintf("top %d", k), func(e *Classification) float64 { return e.TopK(k) })
}

// F1 returns the metric Classification.F1 for the class with the given number,
// for example the rare one of two.
func F1(class int) nn.Metric {
	return classes(fmt.Sprintf("f1 of class %d", class), func(e *Classification) float64 {
		if class < 0 || class >= len(e.Labels) {
			return math.NaN()
		}
		return e.f1(class)
	})
}

func classes(name string, f func(*Classification) float64) nn.Metric {
	return nn.Metric{Name: name, Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		e, err := NewClassification(nil, out, want.Classes)
		if err != nil {
			return 0, err
		}
		return f(e), nil
	}}
}

func values(name string, higher bool, f func(*Regression) float64) nn.Metric {
	return nn.Metric{Name: name, Higher: higher, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		e, err := NewRegression(out, want.Y)
		if err != nil {
			return 0, err
		}
		return f(e), nil
	}}
}

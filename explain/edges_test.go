package explain

import (
	"context"
	"errors"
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

// The errors of a layer must arrive, and wrong arguments must be refused.
func TestErrorsArrive(t *testing.T) {
	now := false
	image := random(t, seeded(1), 1, 4, 4)
	n := network(t, []int{1, 4, 4}, nn.Conv(2, 3, nn.Padding(1)), refuses{&now}, nn.GlobalAvgPool(), nn.Dense(2))
	now = true
	wrong := random(t, seeded(1), 3)
	deep := network(t, []int{1, 2, 2, 2}, nn.Flatten(), nn.Dense(2))
	for name, f := range map[string]func(n *nn.Network, x *tensor.Tensor) error{
		"Saliency": func(n *nn.Network, x *tensor.Tensor) error { _, err := Saliency(n, x, 0); return err },
		"IntegratedGradients": func(n *nn.Network, x *tensor.Tensor) error {
			_, err := IntegratedGradients(n, x, nil, 0, 3)
			return err
		},
		"GradCAM":   func(n *nn.Network, x *tensor.Tensor) error { _, err := GradCAM(n, x, 0, ""); return err },
		"Occlusion": func(n *nn.Network, x *tensor.Tensor) error { _, err := Occlusion(n, x, 0, 2, 0); return err },
		"Attention": func(n *nn.Network, x *tensor.Tensor) error { _, err := Attention(n, x); return err },
	} {
		if err := f(n, image); !errors.Is(err, errDisk) {
			t.Errorf("%s: %v", name, err)
		}
		if err := f(n, wrong); !errors.Is(err, nn.ErrShape) {
			t.Errorf("%s with the wrong shape: %v", name, err)
		}
	}
	if _, err := Occlusion(deep, random(t, seeded(1), 1, 2, 2, 2), 0, 1, 0); err == nil {
		t.Error("Occlusion covers parts of a sample with four dimensions")
	}
	if _, err := Occlusion(n, image, 0, 0, 0); err == nil {
		t.Error("Occlusion with parts of size 0")
	}
	if _, err := IntegratedGradients(n, image, nil, 0, 0); err == nil {
		t.Error("IntegratedGradients without steps")
	}
	if _, err := IntegratedGradients(n, image, wrong, 0, 1); err == nil {
		t.Error("IntegratedGradients with a baseline of another shape")
	}
}

func TestFeaturesErrors(t *testing.T) {
	ctx := context.Background()
	gone, cancel := context.WithCancel(ctx)
	cancel()
	n := network(t, []int{3}, nn.Dense(2))
	set, _ := data.Classification(random(t, seeded(1), 8, 3), make([]int, 8))
	wide, _ := data.Classification(random(t, seeded(1), 8, 4), make([]int, 8))
	now := false
	fail := network(t, []int{3}, nn.Dense(2), refuses{&now})
	now = true
	for name, f := range map[string]func() error{
		"network":  func() error { _, err := Features(ctx, nil, set, "0"); return err },
		"canceled": func() error { _, err := Features(gone, n, set, "0"); return err },
		"disk":     func() error { _, err := Features(ctx, n, broken{set}, "0"); return err },
		"shape":    func() error { _, err := Features(ctx, n, wide, "0"); return err },
		"layer":    func() error { _, err := Features(ctx, fail, set, "0"); return err },
		"one row":  func() error { _, _, err := PCA(random(t, seeded(1), 1, 3), 1); return err },
	} {
		if f() == nil {
			t.Errorf("%s: no error", name)
		}
	}
	index, err := NewIndex(tensorOf(t, []float32{1, 0, 1, 0, 0, 1}, 3, 2))
	if err != nil {
		t.Fatal(err)
	}
	// Equal rows stay in their order.
	if m, err := index.Search([]float32{1, 0}, 9); err != nil || len(m) != 3 || m[0].Row != 0 || m[1].Row != 1 {
		t.Errorf("%v %v", m, err)
	}
}

func tensorOf(t *testing.T, v []float32, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice(v, shape...)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestPermutationOfClasses(t *testing.T) {
	ctx, rng := context.Background(), seeded(4)
	x := random(t, rng, 100, 2)
	classes := make([]int, 100)
	for i := range classes {
		if x.Data()[2*i+1] > 0 {
			classes[i] = 1
		}
	}
	n := network(t, []int{2}, nn.Dense(2))
	copy(n.Params()[0].Value.Data(), []float32{0, 0, 0, 1}) // [outputs, inputs]
	set, _ := data.Classification(x, classes)
	r, err := Permutation(ctx, n, set, evaluation.Accuracy, 3, nil)
	if err != nil || r[0].Column != 1 || !(r[0].Drop > 0.3) || r[1].Drop != 0 {
		t.Errorf("%+v %v", r, err)
	}
	calls := 0
	later := nn.Metric{Name: "later", Value: func(*tensor.Tensor, data.Batch) (float64, error) {
		if calls++; calls > 1 {
			return 0, errDisk
		}
		return 1, nil
	}}
	images, _ := data.Classification(random(t, rng, 4, 1, 2, 2), make([]int, 4))
	eye := network(t, []int{1, 2, 2}, nn.Flatten(), nn.Dense(2))
	wide, _ := data.Classification(random(t, rng, 4, 5), make([]int, 4))
	for name, f := range map[string]func() error{
		"disk":   func() error { _, err := Permutation(ctx, n, broken{set}, evaluation.Accuracy, 1, rng); return err },
		"metric": func() error { _, err := Permutation(ctx, n, set, later, 1, rng); return err },
		"images": func() error { _, err := Permutation(ctx, eye, images, evaluation.Accuracy, 1, rng); return err },
		"shape":  func() error { _, err := Permutation(ctx, n, wide, evaluation.Accuracy, 1, rng); return err },
	} {
		if f() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

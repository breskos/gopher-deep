package generate

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// shifting gives samples of another shape after some calls of Batch.
type shifting struct {
	data.Dataset
	calls *int
	shape []int // of one sample, later
}

func (s shifting) Batch(i []int) (data.Batch, error) {
	b, err := s.Dataset.Batch(i)
	if *s.calls--; *s.calls >= 0 || err != nil {
		return b, err
	}
	x, err := tensor.New(append([]int{len(i)}, s.shape...)...)
	if err != nil {
		return b, err
	}
	copy(x.Data(), b.X.Data())
	return data.Batch{X: x}, nil
}

// countdown is a context that ends after some calls of Err.
type countdown struct {
	context.Context
	calls *int
}

func (c countdown) Err() error {
	if *c.calls--; *c.calls < 0 {
		return context.Canceled
	}
	return nil
}

// Samples that change their shape during training stop the GAN with an error.
func TestGANSamplesChangeShape(t *testing.T) {
	set := bars(16, 1)
	for _, shape := range [][]int{{64}, {1, 4, 4}} {
		calls := 17 // measuring the scale and checking the first sample
		_, err := TrainGAN(context.Background(), shifting{set, &calls, shape}, Config{Width: 4, Fit: nn.FitConfig{Epochs: 1, BatchSize: 8}})
		if err == nil {
			t.Errorf("%v: no error", shape)
		}
	}
}

func TestInternalErrors(t *testing.T) {
	ctx, set, one := context.Background(), bars(32, 1), nn.FitConfig{Epochs: 1}
	d, _, err := TrainDiffusion(ctx, set, nil, Config{Width: 3, Fit: one})
	if err != nil {
		t.Fatal(err)
	}
	// The second direction of a step finds the context ended.
	for n := 0; n < 8; n++ {
		calls := n
		if _, err := d.Sample(countdown{ctx, &calls}, SampleConfig{Steps: 1, Rand: seeded(1)}); err == nil && n < 2 {
			t.Errorf("%d calls: no error", n)
		}
	}
	if _, err := d.direction(ctx, nil, 0, SampleConfig{Count: math.MaxInt / 2}, false); err == nil {
		t.Error("too many inputs")
	}
	other := *d
	other.classes = 1
	x := make([]float32, 64)
	if _, err := other.direction(ctx, x, 0, SampleConfig{Count: 1}, false); err == nil {
		t.Error("a network for another input")
	}
	huge := &Diffusion{shape: []int{1, 8, 8}, classes: math.MaxInt / 2}
	labeled := bars(4, 1)
	if _, err := (&mixtures{d: huge, set: labeled}).Batch([]int{0, 1}); err == nil {
		t.Error("too many inputs of mixtures")
	}

	v, _, err := TrainVAE(ctx, set, nil, Config{Width: 4, Code: 2, Fit: one})
	if err != nil {
		t.Fatal(err)
	}
	if err := v.split(len(v.net.Layers()) + 1); err == nil {
		t.Error("split beyond the layers")
	}
	zero := *v
	zero.code = 0
	if _, err := zero.Encode(must(tensor.New(1, 1, 8, 8))); err == nil {
		t.Error("codes of no values")
	}
	if _, err := draw(v.decoder, v.scale, v.shape, must(tensor.New(1, 3))); err == nil {
		t.Error("codes of the wrong size")
	}
	// The loss does nothing on a tape that has failed.
	tape := grad.NewTape()
	out := tape.Fail(errors.New("earlier"))
	if got := variationalLoss(64, 2, 1)(tape, out, data.Batch{}); got != out {
		t.Error("loss on a failed tape")
	}
	nan := *v
	nan.scale.Mean = float32(math.NaN())
	if err := nan.Save(filepath.Join(t.TempDir(), "v.model")); err == nil {
		t.Error("a scale that is not a number")
	}
}

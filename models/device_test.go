package models

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// TestDevice trains networks of all kinds for a few steps on the CPU and on a
// device and compares the losses, all weights and the predictions.
func TestDevice(t *testing.T) {
	cfg := TransformerConfig{Width: 8, Heads: 2, Blocks: 1}
	for name, c := range map[string]struct {
		input  []int
		tokens int
		layers func() []nn.Layer
	}{
		"dense":  {input: []int{6}, layers: func() []nn.Layer { return []nn.Layer{nn.Dense(8), nn.Tanh(), nn.Dropout(0.2), nn.Dense(3)} }},
		"CNN":    {input: []int{1, 12, 12}, layers: func() []nn.Layer { return CNN(3) }},
		"ResNet": {input: []int{2, 8, 8}, layers: func() []nn.Layer { return ResNet(3, 1, 4) }},
		// The whole network is so sensitive that the CPU alone gives other gradients
		// after a change of the input by 1e-7.
		"MobileNet block": {input: []int{3, 9, 9}, layers: func() []nn.Layer {
			return []nn.Layer{nn.Conv(6, 3, nn.Stride(2), nn.Padding(1), nn.NoBias()), nn.BatchNorm(), nn.ReLU6(), nn.Conv(6, 3, nn.Groups(6), nn.Padding(1)), nn.BatchNorm(), nn.Conv(3, 1), nn.GlobalAvgPool()}
		}},
		"video":  {input: []int{1, 4, 8, 8}, layers: func() []nn.Layer { return Video(3, 4) }},
		"GRU":    {input: []int{5, 3}, layers: func() []nn.Layer { return GRU(3, 4) }},
		"TCN":    {input: []int{8, 2}, layers: func() []nn.Layer { return TCN(3, 4, 2) }},
		"text":   {input: []int{6}, tokens: 9, layers: func() []nn.Layer { return TextTransformer(9, 3, cfg) }},
		"vision": {input: []int{1, 8, 8}, layers: func() []nn.Layer { return VisionTransformer(3, 4, cfg) }},
		"group norm": {input: []int{2, 6, 6}, layers: func() []nn.Layer {
			return []nn.Layer{nn.Conv(4, 3, nn.Padding(1)), nn.GroupNorm(2), nn.SiLU(), nn.Upsample(2), nn.ConvTranspose(2, 3), nn.GlobalAvgPool(), nn.Dense(3)}
		}},
		"average pool": {input: []int{2, 6, 6}, layers: func() []nn.Layer {
			return []nn.Layer{nn.Conv(4, 3), nn.AvgPool(3, nn.Stride(1), nn.Padding(1)), nn.Flatten(), nn.Dense(3)}
		}},
	} {
		t.Run(name, func(t *testing.T) {
			const samples = 4
			rng := rand.New(rand.NewPCG(1, 2))
			x, err := tensor.New(append([]int{samples}, c.input...)...)
			if err != nil {
				t.Fatal(err)
			}
			for i := range x.Data() {
				x.Data()[i] = float32(rng.NormFloat64())
				if c.tokens > 0 {
					x.Data()[i] = float32(rng.IntN(c.tokens))
				}
			}
			train := func(d grad.Device) (*nn.Network, []float64) {
				n, err := nn.New(nn.Config{Input: c.input, Layers: c.layers(), Rand: rand.New(rand.NewPCG(3, 3))})
				if err != nil {
					t.Fatal(err)
				}
				tr, err := nn.NewTrainer(n, nn.FitConfig{Optimizer: nn.SGD(), LearningRate: 0.01, Shards: 1, Device: d, Rand: rand.New(rand.NewPCG(5, 5))})
				if err != nil {
					t.Fatal(err)
				}
				var losses []float64
				for range 3 {
					s, err := tr.Step(func(tp *grad.Tape) *grad.Var {
						return tp.CrossEntropy(tr.Forward(tp, tp.Const(x)), []int{0, 2, 1, 2})
					})
					if err != nil {
						t.Fatal(err)
					}
					losses = append(losses, s.Loss)
				}
				return n, losses
			}
			near := func(what string, a, b float64) bool {
				if d := math.Abs(a - b); !(d < 2e-3*max(1, math.Abs(b))) {
					t.Errorf("%s: %v on the device, %v on the CPU", what, a, b)
					return false
				}
				return true
			}
			on, off := &device.Reference{}, (*nn.Network)(nil)
			n, losses := train(on)
			off, want := train(nil)
			for i, l := range losses {
				near("loss", l, want[i])
			}
			for i, p := range n.Params() {
				for k, v := range p.Value.Data() {
					if !near(p.Name, float64(v), float64(off.Params()[i].Value.Data()[k])) {
						break
					}
				}
			}
			y, err := n.PredictorOn(on).PredictBatch(x)
			if err != nil {
				t.Fatal(err)
			}
			z, err := n.PredictBatch(x)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range y.Data() {
				near("prediction", float64(v), float64(z.Data()[i]))
			}
			if !slices.Equal(y.Shape(), z.Shape()) || on.Calls[device.MatMul]+on.Calls[device.Conv] == 0 {
				t.Errorf("shapes %v and %v, calls %v", y.Shape(), z.Shape(), on.Calls)
			}
		})
	}
}

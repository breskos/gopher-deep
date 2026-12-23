package models

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// reference holds values computed by PyTorch, see testdata/pytorch.py.
type reference struct {
	*testing.T
	f *safetensors.File
}

func (r reference) read(name string) *tensor.Tensor {
	r.Helper()
	v, shape, err := r.f.Float32(name)
	if err != nil {
		r.Fatal(err)
	}
	x, err := tensor.FromSlice(v, shape...)
	if err != nil {
		r.Fatal(err)
	}
	return x
}

// load sets the parameters of a network to the reference values.
func (r reference) load(n *nn.Network, prefix string) {
	r.Helper()
	params := 0
	for _, t := range r.f.Tensors() {
		if strings.HasPrefix(t.Name, prefix) {
			params++
		}
	}
	if len(n.Params()) != params {
		r.Fatalf("%d parameters, PyTorch has %d", len(n.Params()), params)
	}
	for _, p := range n.Params() {
		v := r.read(prefix + p.Name)
		if v.Len() != p.Value.Len() {
			r.Fatalf("%s: shape %v, PyTorch has %v", p.Name, p.Value.Shape(), v.Shape())
		}
		copy(p.Value.Data(), v.Data())
	}
}

// compare checks values against the reference. The tolerance is relative to
// the largest value, because small ones are often differences of large ones.
func (r reference) compare(name string, got []float32) {
	r.Helper()
	want := r.read(name).Data()
	if len(got) != len(want) {
		r.Errorf("%s: %d values, PyTorch has %d", name, len(got), len(want))
		return
	}
	var top, worst float64
	for i, w := range want {
		top = max(top, math.Abs(float64(w)))
		worst = max(worst, math.Abs(float64(got[i])-float64(w)))
	}
	if !(worst <= 2e-6*max(top, 1)) {
		r.Errorf("%s: differs from PyTorch by up to %.2g, largest value %.2g", name, worst, top)
	}
}

func openReference(t *testing.T) *safetensors.File {
	t.Helper()
	f, err := safetensors.Open("testdata/pytorch.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = f.Close() })
	return f
}

// TestPyTorch compares outputs and gradients of the layers with PyTorch.
func TestPyTorch(t *testing.T) {
	f := openReference(t)
	for name, layers := range map[string][]nn.Layer{
		"relu":               {nn.Dense(4), nn.ReLU()},
		"gelu":               {nn.Dense(4), nn.GELU()},
		"sigmoid":            {nn.Dense(4), nn.Sigmoid()},
		"tanh":               {nn.Dense(4), nn.Tanh()},
		"conv":               {nn.Conv(4, 3)},
		"conv_stride":        {nn.Conv(4, 5, nn.Stride(2), nn.Padding(1), nn.NoBias())},
		"maxpool":            {nn.MaxPool(3, nn.Stride(2), nn.Padding(1))},
		"avgpool":            {nn.AvgPool(2)},
		"avgpool_stride":     {nn.AvgPool(3, nn.Stride(2), nn.Padding(1))},
		"globalavgpool":      {nn.GlobalAvgPool()},
		"batchnorm":          {nn.BatchNorm()},
		"batchnorm_predict":  {nn.BatchNorm()},
		"gru":                {nn.GRU(5)},
		"lstm":               {nn.LSTM(5)},
		"conv1d":             {nn.Conv1D(5, 3, nn.Stride(2))},
		"embedding":          {nn.Embedding(7, 4), nn.Positions()},
		"layernorm":          {nn.LayerNorm()},
		"transformer":        {TransformerBlock(8, 2, 0)},
		"silu":               {nn.Dense(4), nn.SiLU()},
		"leakyrelu":          {nn.Dense(4), nn.LeakyReLU(0.1)},
		"groupnorm":          {nn.GroupNorm(2)},
		"conv_groups":        {nn.Conv(6, 3, nn.Stride(2), nn.Groups(2))},
		"convtranspose":      {nn.ConvTranspose(4, 4, nn.Stride(2))},
		"upsample":           {nn.Upsample(2)},
		"gru_both":           {nn.GRU(5, nn.Bidirectional())},
		"lstm_both":          {nn.LSTM(5, nn.Bidirectional())},
		"transformer_causal": {TransformerBlock(8, 2, 0, nn.Causal())},
	} {
		t.Run(name, func(t *testing.T) {
			r := reference{t, f}
			x := grad.NewParam("x", r.read(name+"/x"))
			n, err := nn.New(nn.Config{Input: x.Value.Shape()[1:], Layers: layers, Rand: synth.Rand(1)})
			if err != nil {
				t.Fatal(err)
			}
			r.load(n, name+"/param/")
			var opts []grad.Option
			if name != "batchnorm_predict" {
				opts = append(opts, grad.Training(synth.Rand(1)))
			}
			tape := grad.NewTape(opts...)
			var in *grad.Var
			if name == "embedding" { // token numbers have no gradient
				in = tape.Const(x.Value)
			} else {
				in = tape.Param(x)
			}
			y := n.Forward(tape, in)
			if err := tape.Backward(tape.Sum(tape.Mul(y, tape.Const(r.read(name+"/c"))))); err != nil {
				t.Fatal(err)
			}
			r.compare(name+"/y", y.Data())
			if name != "embedding" {
				r.compare(name+"/grad/x", x.Grad.Data())
			}
			for _, p := range n.Params() {
				if p.Buffer {
					r.compare(name+"/after/"+p.Name, p.Value.Data())
				} else {
					r.compare(name+"/grad/"+p.Name, p.Grad.Data())
				}
			}
		})
	}
}

// TestPyTorchTraining compares losses and weights of five training steps.
func TestPyTorchTraining(t *testing.T) {
	f := openReference(t)
	for name, cfg := range map[string]nn.FitConfig{
		"sgd":      {Optimizer: nn.SGD(), LearningRate: 0.1},
		"momentum": {Optimizer: nn.Momentum(0.9), LearningRate: 0.1},
		"adam":     {Optimizer: nn.DefaultAdam(), LearningRate: 0.01},
		"adamw":    {Optimizer: nn.DefaultAdam(), LearningRate: 0.01, WeightDecay: 0.1},
		"clip":     {Optimizer: nn.SGD(), LearningRate: 0.1, ClipNorm: 0.1},
		"mse":      {Optimizer: nn.SGD(), LearningRate: 0.1},
	} {
		t.Run(name, func(t *testing.T) {
			r := reference{t, f}
			x := r.read("train/x")
			n, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Dense(6), nn.Tanh(), nn.Dense(3)}, Rand: synth.Rand(1)})
			if err != nil {
				t.Fatal(err)
			}
			r.load(n, "train/param/")
			var classes []int
			for _, c := range r.read("train/classes").Data() {
				classes = append(classes, int(c))
			}
			set, err := data.Classification(x, classes)
			if name == "mse" {
				set, err = data.Regression(x, r.read("train/values"))
			}
			if err != nil {
				t.Fatal(err)
			}
			cfg.Epochs, cfg.BatchSize, cfg.Rand = 5, x.Dim(0), synth.Rand(1)
			h, err := nn.Fit(context.Background(), n, set, nil, cfg)
			if err != nil {
				t.Fatal(err)
			}
			var losses []float32
			for _, e := range h.Epochs {
				losses = append(losses, float32(e.TrainLoss))
			}
			r.compare("train/"+name+"/loss", losses)
			for _, p := range n.Params() {
				r.compare("train/"+name+"/"+p.Name, p.Value.Data())
			}
		})
	}
}

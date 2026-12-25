package onnx

import (
	"bytes"
	"errors"
	"flag"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var keep = flag.String("keep", "", "write all test models with inputs and outputs to this folder, for testdata/runtime.py")

type example struct {
	input  []int
	tokens int // number of different tokens, or 0 for other values
	layers []nn.Layer
}

func examples() map[string]example {
	return map[string]example{
		"conditional": {input: []int{18 + 3}, layers: []nn.Layer{
			nn.Conditional(nn.Input{Shape: []int{2, 3, 3}, Layers: []nn.Layer{nn.Conv(4, 3), nn.Residual(nn.GroupNorm(2), nn.Modulate(), nn.Conv(4, 3))}},
				nn.Input{Shape: []int{3}, Layers: []nn.Layer{nn.Dense(5), nn.SiLU()}}),
			nn.Flatten(), nn.Dense(4), nn.Variational(),
			nn.Conditional(nn.Input{Shape: []int{2, 2}, Layers: []nn.Layer{nn.Dense(3), nn.Modulate()}}, nn.Input{Shape: []int{2}}),
			nn.Flatten(), nn.Conditional(nn.Input{Shape: []int{4}, Layers: []nn.Layer{nn.Modulate()}}, nn.Input{Shape: []int{2}}),
		}},
		"dense": {input: []int{4}, layers: []nn.Layer{
			nn.Normalize([]float32{1, 2, 3, 4}, []float32{1, 2, 1, 2}), nn.Dense(5), nn.ReLU(), nn.LayerNorm(), nn.Dense(6), nn.GELU(), nn.BatchNorm(),
			nn.Dense(4), nn.Sigmoid(), nn.Dropout(0.5), nn.Residual(nn.Dense(3), nn.Tanh()), nn.Dense(2),
		}},
		"activations": {input: []int{2, 5, 4}, layers: []nn.Layer{
			nn.PReLU(), nn.Conv(4, 3), nn.Mish(), nn.Conv(3, 3), nn.PReLU(), nn.HardSwish(), nn.Flatten(), nn.Dense(6), nn.PReLU(), nn.Dense(6), nn.Softplus(),
			nn.Graph(nn.Node{Op: "softplus", In: []int{0}}, nn.Node{Op: "mish", In: []int{0}}, nn.Node{Op: "hardswish", In: []int{0}},
				nn.Node{Op: "add", In: []int{1, 2}}, nn.Node{Op: "multiply", In: []int{3, 4}}), nn.Dense(3),
		}},
		"rounded": {input: []int{8}, layers: []nn.Layer{
			nn.Dense(10), nn.Graph(nn.Node{Op: "quantize", In: []int{0}, Args: []float64{0.05, 128, 0, 255}},
				nn.Node{Op: "quantize", In: []int{0}, Args: []float64{0.1, -3, -128, 127}},
				nn.Node{Op: "quantize", In: []int{0}, Args: []float64{0.02, 5, -40, 40}},
				nn.Node{Op: "topk", In: []int{2}, Dims: []int{4}}, nn.Node{Op: "topk", In: []int{3}, Dims: []int{4}, Args: []float64{1}},
				nn.Node{Op: "concat", In: []int{4, 5}, Dims: []int{-1}}), nn.Dense(3),
		}},
		"image": {input: []int{2, 9, 8}, layers: []nn.Layer{
			nn.Normalize([]float32{0.1, 0.2}, []float32{2, 0.5}), nn.Conv(2, 3, nn.Dilation(2)), nn.Conv(4, 3, nn.Stride(2), nn.Padding(2)), nn.BatchNorm(), nn.SiLU(),
			nn.Conv(6, 3, nn.Groups(2), nn.NoBias()), nn.GroupNorm(3), nn.LeakyReLU(0.1), nn.Residual(nn.Conv(4, 3, nn.Stride(2)), nn.ReLU6()),
			nn.MaxPool(3, nn.Stride(1), nn.Padding(1)), nn.AvgPool(3, nn.Stride(1), nn.Padding(1)), nn.GlobalAvgPool(), nn.Dense(3),
		}},
		"pixels": {input: []int{1, 8, 8}, layers: []nn.Layer{
			nn.Skip(nn.MaxPool(2), nn.Conv(3, 3), nn.Upsample(2)), nn.Parallel(nn.Conv(2, 1), nn.Conv(3, 5)), nn.AvgPool(2),
			nn.ConvTranspose(4, 4, nn.Stride(2)), nn.ConvTranspose(2, 3, nn.NoBias()), nn.ChannelsLast(),
		}},
		"volume": {input: []int{2, 4, 6, 6}, layers: []nn.Layer{
			nn.Normalize([]float32{0.1, 0.2}, []float32{2, 0.5}), nn.Conv(4, 3), nn.BatchNorm(), nn.ReLU(),
			nn.Skip(nn.MaxPool(2), nn.Conv(3, 3, nn.Flat()), nn.ConvTranspose(3, 2, nn.Stride(2))), nn.GroupNorm(1),
			nn.Residual(nn.Conv(3, 3, nn.Flat(), nn.Stride(2))), nn.Residual(nn.Conv(4, 3, nn.Stride(2))), nn.Upsample(2), nn.AvgPool(2, nn.Flat()),
			nn.ConvTranspose(2, 2, nn.Stride(2), nn.Flat()), nn.MaxPool(3, nn.Stride(1), nn.Padding(1)), nn.AvgPool(2),
			nn.Parallel(nn.ChannelsLast(), nn.Sequential(nn.ChannelsLast(), nn.Tanh())), nn.Flatten(), nn.Dense(8), nn.Reshape(2, 2, 2, 1), nn.PixelSteps(), nn.Flatten(), nn.Reshape(2, 2, 2, 1),
			nn.GlobalAvgPool(),
		}},
		"reshape": {input: []int{6}, layers: []nn.Layer{nn.Dense(12), nn.Reshape(3, 2, 2), nn.Conv(2, 1), nn.Flatten()}},
		"steps": {input: []int{7, 3}, layers: []nn.Layer{
			nn.Normalize([]float32{1, 2, 3}, []float32{1, 2, 1}), nn.GRU(4), nn.LSTM(5), nn.Conv1D(4, 3, nn.Stride(2)), nn.Conv1D(4, 3, nn.PastOnly(), nn.Dilation(2)), nn.Parallel(nn.LastStep(), nn.MeanSteps(), nn.MaxSteps()), nn.Dense(2),
		}},
		"both": {input: []int{5, 3}, layers: []nn.Layer{nn.GRU(4, nn.Bidirectional()), nn.LSTM(3, nn.Bidirectional()), nn.Steps(1, 4), nn.Flatten()}},
		"text": {input: []int{6}, tokens: 5, layers: []nn.Layer{
			nn.Embedding(5, 8, nn.MarkPadding(0)), nn.Positions(),
			nn.Residual(nn.LayerNorm(), nn.Attention(2, nn.IgnorePadding(), nn.Causal())), nn.Residual(nn.Attention(2, nn.IgnorePadding(), nn.Rotary())),
			nn.Part(1, 5, nn.Residual(nn.Attention(4, nn.IgnorePadding()))), nn.Residual(nn.CrossAttention(2, 3, nn.IgnorePadding())),
			nn.Part(0, 3, nn.LayerNorm()), nn.Steps(1, 0), nn.MeanTokens(), nn.Dense(3),
		}},
		"causal": {input: []int{5}, tokens: 9, layers: []nn.Layer{nn.Embedding(9, 8), nn.Residual(nn.Attention(2, nn.Causal(), nn.Rotary())), nn.Dense(9)}},
		"inputs": {input: []int{4 + 3 + 2}, tokens: 4, layers: []nn.Layer{
			nn.Inputs(nn.Input{Shape: []int{1, 2, 2}, Layers: []nn.Layer{nn.Conv(2, 1), nn.Flatten()}},
				nn.Input{Shape: []int{3}, Layers: []nn.Layer{nn.Embedding(4, 3), nn.Sequential(nn.MeanSteps())}}, nn.Input{Shape: []int{2}}),
			nn.Dense(2),
		}},
		"listen": {input: []int{9, 4}, layers: append([]nn.Layer{nn.Dense(6), nn.BatchNorm(nn.OverSteps())}, models.Transcriber(5, 8)...)},
		"vision": {input: []int{2, 8, 12}, layers: models.VisionTransformer(3, 4, models.TransformerConfig{Width: 16})},
		"resnet": {input: []int{1, 16, 16}, layers: models.ResNet(3, 1, 8)},
		"modern": {input: []int{5, 8}, layers: []nn.Layer{
			nn.RMSNorm(), nn.Residual(nn.RMSNorm(), nn.SwiGLU(12)), nn.Residual(nn.RMSNorm(), nn.Attention(2, nn.Causal(), nn.Rotary())),
			nn.RMSNorm(), nn.UnitLength(), nn.MeanSteps(), nn.Dense(3),
		}},
		"towers": {input: []int{2, 6}, layers: []nn.Layer{nn.Dense(4), nn.UnitLength(), nn.Dot()}},
		"extras": {input: []int{4, 3}, layers: []nn.Layer{
			nn.Recompute(nn.Dense(3)), nn.Part(0, 0, nn.LayerNorm()),
			nn.Graph(nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(3)}, nn.Node{Op: "mean", In: []int{1}, Dims: []int{0}},
				nn.Node{Op: "add", In: []int{1, 2}}, nn.Node{Op: "parameter", Dims: []int{3}, Values: []float32{1, 2, 3}},
				nn.Node{Op: "constant", Dims: []int{3}, Values: []float32{0.5, -1, 2}}, nn.Node{Op: "multiply", In: []int{3, 4}},
				nn.Node{Op: "add", In: []int{6, 5}}),
			nn.Flatten(), nn.Dense(2),
		}},
	}
}

// The exported model computes the same as the network.
func TestExport(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for name, e := range examples() {
		n, err := nn.New(nn.Config{Input: e.input, Layers: e.layers, Rand: rng})
		if err != nil {
			t.Fatal(name, err)
		}
		sample := func(count int) *tensor.Tensor {
			x, err := tensor.New(append([]int{count}, e.input...)...)
			if err != nil {
				t.Fatal(err)
			}
			for i := range x.Data() {
				x.Data()[i] = float32(2 * rng.NormFloat64())
				if e.tokens > 0 {
					x.Data()[i] = float32(rng.IntN(e.tokens))
				}
			}
			return x
		}
		// Give BatchNorm interesting averages.
		tape := grad.NewTape(grad.Training(rng))
		if n.Forward(tape, tape.Const(sample(8))); tape.Err() != nil {
			t.Fatal(name, tape.Err())
		}
		var b bytes.Buffer
		if err := Write(&b, n); err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		x := sample(3)
		if name == "text" {
			clear(x.Data()[:6])   // only padding
			clear(x.Data()[6:8])  // padding at the start
			clear(x.Data()[9:12]) // and at the end
		}
		want, err := n.PredictBatch(x)
		if err != nil {
			t.Fatal(name, err)
		}
		keepModel(t, name, b.Bytes(), x, want)
		in := slowArray{shape: x.Shape()}
		for _, v := range x.Data() {
			in.v = append(in.v, float64(v))
		}
		got := decode(t, b.Bytes()).run(t, in)
		if !slices.Equal(got.shape, want.Shape()) {
			t.Errorf("%s: shape %v, want %v", name, got.shape, want.Shape())
			continue
		}
		var worst float64
		for i, v := range want.Data() {
			worst = max(worst, math.Abs(got.v[i]-float64(v))/max(1, math.Abs(float64(v))))
		}
		if !(worst < 2e-5) {
			t.Errorf("%s: difference %g", name, worst)
		}
	}
}

func TestSaveAndMetadata(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}, Labels: []string{"no", "\"yes\""}})
	if err != nil {
		t.Fatal(err)
	}
	if err := n.SetTemperature(1.5); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := Save(path, n); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if m := decode(t, b).metadata; m["labels"] != `["no","\"yes\""]` || m["temperature"] != "1.5" {
		t.Errorf("metadata %v", m)
	}
	if err := Save(filepath.Join(path, "x"), n); err == nil {
		t.Error("no error for an impossible path")
	}
	if err := Write(&bytes.Buffer{}, nil); err == nil {
		t.Error("no error without a network")
	}
	if err := n.AddLoRA(1, nil); err != nil {
		t.Fatal(err)
	}
	if err := Write(&bytes.Buffer{}, n); !errors.Is(err, nn.ErrLoRA) {
		t.Errorf("LoRA: %v", err)
	}
}

package persist

import (
	"encoding/json"
	"flag"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var add = flag.Bool("add", false, "write model files that do not exist yet")

// TestOldFiles loads files written by earlier versions. Never replace a file
// in testdata: programs in use have written files like it. Add new layers and
// options as a new file with: go test ./persist -run OldFiles -add
func TestOldFiles(t *testing.T) {
	networks := map[string]struct {
		input   []int
		tokens  bool // whole numbers as input
		compact bool
		x       []float32 // the input, if any values do not do
		layers  []nn.Layer
	}{
		"v1-image": {input: []int{2, 9, 8}, layers: []nn.Layer{
			nn.Normalize([]float32{0.1, 0.2}, []float32{2, 0.5}), nn.Conv(3, 3, nn.Stride(2), nn.Padding(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
			nn.MaxPool(3, nn.Stride(1), nn.Padding(1)), nn.Residual(nn.Conv(4, 3), nn.GELU()), nn.AvgPool(3, nn.Stride(2), nn.Padding(1)),
			nn.MaxPool(1), nn.AvgPool(1), nn.GlobalAvgPool(), nn.Dense(2),
		}},
		"v1-sequence": {input: []int{6, 3}, layers: []nn.Layer{
			nn.GRU(4), nn.LSTM(3), nn.Conv1D(4, 3, nn.Stride(2)), nn.Tanh(), nn.Flatten(), nn.Dropout(0.2), nn.Sigmoid(), nn.Dense(2),
		}},
		"v1-text": {input: []int{5}, tokens: true, compact: true, layers: []nn.Layer{
			nn.Embedding(12, 8), nn.Positions(),
			nn.Sequential(nn.Residual(nn.LayerNorm(), nn.Attention(2)), nn.Residual(nn.LayerNorm(), nn.Attention(4, nn.Causal()))),
			nn.MeanSteps(), nn.Dense(2),
		}},
		"v1-images2": {input: []int{4, 8, 8}, layers: []nn.Layer{
			nn.Conv(4, 3, nn.Groups(2)), nn.GroupNorm(2), nn.SiLU(), nn.Skip(nn.MaxPool(2), nn.Upsample(2), nn.LeakyReLU(0.1)),
			nn.Parallel(nn.Conv(2, 1), nn.Conv(2, 3)), nn.ConvTranspose(3, 4, nn.Stride(2), nn.NoBias()), nn.ReLU6(), nn.ChannelsLast(),
			nn.Flatten(), nn.Dense(6), nn.Reshape(2, 3), nn.Flatten(), nn.Dense(2),
		}},
		"v1-text2": {input: []int{7}, tokens: true, layers: []nn.Layer{
			nn.Embedding(12, 8, nn.MarkPadding(7)), nn.Part(0, 4, nn.Residual(nn.Attention(2, nn.IgnorePadding(), nn.Rotary()))),
			nn.Residual(nn.CrossAttention(2, 4, nn.IgnorePadding())), nn.Steps(3, 7), nn.GRU(3, nn.Bidirectional()), nn.LSTM(4, nn.Bidirectional()),
			nn.MeanTokens(), nn.Dense(2),
		}},
		"v1-inputs": {input: []int{20}, layers: []nn.Layer{
			nn.Inputs(nn.Input{Shape: []int{1, 4, 4}, Layers: []nn.Layer{nn.Conv(2, 3), nn.GlobalAvgPool()}}, nn.Input{Shape: []int{4}}), nn.Dense(2),
		}},
		"v1.3-graph": {input: []int{2, 3}, compact: true, layers: []nn.Layer{
			nn.Graph(
				nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(4)}, nn.Node{Op: "parameter", Dims: []int{2, 4}}, nn.Node{Op: "add", In: []int{1, 2}},
				nn.Node{Op: "constant", Dims: []int{4}, Values: []float32{1, 0.1, 0, 2}}, nn.Node{Op: "multiply", In: []int{3, 4}}, nn.Node{Op: "scale", In: []int{5}, Args: []float64{0.5}},
				nn.Node{Op: "layer", In: []int{6}, Layer: nn.LayerNorm()}, nn.Node{Op: "concat", In: []int{7, 3}, Dims: []int{-1}},
			), nn.Flatten(), nn.Dense(2),
		}},
		"v1.14-language": {input: []int{6}, tokens: true, compact: true, layers: []nn.Layer{
			nn.Embedding(12, 8), nn.Residual(nn.RMSNorm(), nn.Attention(4, nn.Causal(), nn.Rotary(), nn.KeyHeads(2))), nn.Residual(nn.RMSNorm(), nn.SwiGLU(12)), nn.LastStep(), nn.Dense(2),
		}},
		"v1.16-activations": {input: []int{2, 4, 3}, x: []float32{-2, 1, -0.5, 3, -4, 0, 1, -1, 2, -3, 0.5, -0.1, 4, -1, 2, -2, 0.3, 1, -5, 3, -0.7, 0, 1, -1}, layers: []nn.Layer{
			nn.PReLU(), nn.Conv(3, 3), nn.Mish(), nn.Flatten(), nn.Dense(6), nn.HardSwish(), nn.Dense(4), nn.PReLU(), nn.Dense(4), nn.Softplus(),
			nn.Graph(nn.Node{Op: "softplus", In: []int{0}}, nn.Node{Op: "mish", In: []int{1}}, nn.Node{Op: "hardswish", In: []int{2}}), nn.Dense(2),
		}},
		"v1.19-gaps-and-rounding": {input: []int{2, 5, 5}, layers: []nn.Layer{
			nn.Conv(3, 3, nn.Dilation(2)), nn.ReLU(), nn.Flatten(), nn.Dense(6),
			nn.Graph(nn.Node{Op: "quantize", In: []int{0}, Args: []float64{0.05, 128, 0, 255}}, nn.Node{Op: "topk", In: []int{1}, Dims: []int{3}},
				nn.Node{Op: "topk", In: []int{1}, Dims: []int{3}, Args: []float64{1}}, nn.Node{Op: "concat", In: []int{2, 3}, Dims: []int{-1}}), nn.Dense(2),
		}},
		"v1.4-past": {input: []int{8, 3}, layers: []nn.Layer{nn.Conv1D(4, 3, nn.PastOnly(), nn.Dilation(2)), nn.ReLU(), nn.Conv1D(4, 3, nn.Dilation(2), nn.Stride(2)), nn.LastStep(), nn.Dense(2)}},
		"v1.10-volume": {input: []int{1, 4, 6, 6}, layers: []nn.Layer{
			nn.Conv(2, 3, nn.Flat()), nn.ReLU(), nn.MaxPool(2, nn.Flat()), nn.Conv(2, 3), nn.GlobalAvgPool(), nn.Dense(2),
		}},
		"v1.10-links": {input: []int{4, 6}, x: []float32{1, 2, 2, 0, 0.5, 0, 3, 1, 1, 3, 0.5, 2, 0, 1, 2, 0, 1, 0, 0, 0, -1, 0, 0, 0}, layers: []nn.Layer{
			nn.Linked(2, 1, nn.Dense(4), nn.Message(4), nn.Message(4, nn.SumLinks()), nn.Message(4, nn.MaxLinks()), nn.Residual(nn.LinkAttention(2)), nn.MeanSteps()), nn.Dense(2),
		}},
		"v1.9-conditional": {input: []int{12}, layers: []nn.Layer{
			nn.Conditional(nn.Input{Shape: []int{1, 3, 3}, Layers: []nn.Layer{nn.Conv(2, 3), nn.Modulate(), nn.Flatten()}}, nn.Input{Shape: []int{3}, Layers: []nn.Layer{nn.Dense(4)}}),
			nn.Dense(4), nn.Variational(), nn.Dense(2),
		}},
		"v1.8-oversteps":  {input: []int{4, 3}, layers: []nn.Layer{nn.Dense(4), nn.BatchNorm(nn.OverSteps()), nn.MeanSteps(), nn.Dense(2)}},
		"v1.7-pixelsteps": {input: []int{1, 4, 4}, layers: []nn.Layer{nn.Conv(4, 2, nn.Stride(2), nn.Padding(0)), nn.PixelSteps(), nn.MeanSteps(), nn.Dense(2)}},
		"v1.6-towers":     {input: []int{5}, layers: []nn.Layer{nn.Towers(nn.Input{Shape: []int{3}, Layers: []nn.Layer{nn.Dense(4), nn.UnitLength()}}, nn.Input{Shape: []int{2}, Layers: []nn.Layer{nn.Recompute(nn.Dense(4), nn.Tanh())}}), nn.Dot(), nn.Dense(2)}},
		"v1.6-twins":      {input: []int{2, 3}, layers: []nn.Layer{nn.Twins(nn.Dense(4), nn.UnitLength()), nn.Flatten(), nn.Dense(2)}},
		"v1.3-epsilon":    {input: []int{3, 4}, layers: []nn.Layer{nn.LayerNorm(nn.Epsilon(1e-12)), nn.LayerNorm(), nn.MeanSteps(), nn.Dense(2)}},
		"v1-maxsteps":     {input: []int{6, 3}, layers: []nn.Layer{nn.MaxSteps(), nn.Dense(2)}},
		"v1-laststep":     {input: []int{6, 3}, layers: []nn.Layer{nn.LastStep(), nn.Dense(2)}},
	}

	var architectures strings.Builder
	for name, c := range networks {
		path, wantPath := filepath.Join("testdata", name+".safetensors"), filepath.Join("testdata", name+".json")
		x, err := tensor.New(c.input...)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = float32(i*7%12) / 8
			if c.tokens {
				x.Data()[i] = float32(i * 7 % 12)
			}
		}
		if c.x != nil {
			copy(x.Data(), c.x)
		}
		if _, err := os.Stat(path); *add && os.IsNotExist(err) {
			n, err := nn.New(nn.Config{Input: c.input, Layers: c.layers, Labels: []string{"no", "yes"}, Rand: rand.New(rand.NewPCG(1, 2))})
			if err != nil {
				t.Fatal(err)
			}
			save := SaveNetwork
			if c.compact {
				save = SaveCompact
			}
			if err := save(path, n); err != nil {
				t.Fatal(err)
			}
			if n, err = LoadNetwork(path); err != nil {
				t.Fatal(err)
			}
			y, err := n.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			b, err := json.Marshal(y)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(wantPath, b, 0o600); err != nil {
				t.Fatal(err)
			}
		}
		n, err := LoadNetwork(path)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		arch, err := n.Architecture()
		if err != nil {
			t.Fatal(err)
		}
		architectures.Write(arch)
		b, err := os.ReadFile(wantPath)
		if err != nil {
			t.Fatal(err)
		}
		var want []float32
		if err := json.Unmarshal(b, &want); err != nil {
			t.Fatal(err)
		}
		y, err := n.Predict(x)
		if err != nil || len(y) != len(want) {
			t.Errorf("%s: %v %v", name, y, err)
			continue
		}
		for i := range y {
			if math.Abs(float64(y[i]-want[i])) > 1e-5 {
				t.Errorf("%s: predicts %v, was %v", name, y, want)
				break
			}
		}
		if n.Labels()[1] != "yes" {
			t.Errorf("%s: labels %v", name, n.Labels())
		}
	}

	// Every type of layer needs a file.
	source, err := os.ReadFile("../nn/architecture.go")
	if err != nil {
		t.Fatal(err)
	}
	types := 0
	for _, c := range regexp.MustCompile(`(?m)^\t\tcase (".*"):$`).FindAllStringSubmatch(string(source), -1) {
		for _, name := range strings.Split(c[1], ", ") {
			types++
			if !strings.Contains(architectures.String(), `"type":`+name) {
				t.Errorf("no file in testdata has a layer of the type %s", name)
			}
		}
	}
	if types < 20 {
		t.Errorf("found only %d layer types", types)
	}
}

package onnx

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// samples returns random inputs for an example.
func (e example) samples(t *testing.T, rng *rand.Rand, count int) *tensor.Tensor {
	t.Helper()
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

func difference(t *testing.T, name string, got, want *tensor.Tensor) {
	t.Helper()
	if !slices.Equal(got.Shape(), want.Shape()) {
		t.Errorf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		return
	}
	var worst float64
	for i, v := range want.Data() {
		worst = max(worst, math.Abs(float64(got.Data()[i]-v))/max(1, math.Abs(float64(v))))
	}
	if !(worst < 2e-5) {
		t.Errorf("%s: difference %g", name, worst)
	}
}

// Everything that this package writes, it can read, and the result is the same.
func TestReadOwnFiles(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 2))
	for name, e := range examples() {
		n, err := nn.New(nn.Config{Input: e.input, Layers: e.layers, Rand: rng})
		if err != nil {
			t.Fatal(name, err)
		}
		var b bytes.Buffer
		if err := Write(&b, n); err != nil {
			t.Fatal(name, err)
		}
		m, err := Read(&b, Config{})
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		x := e.samples(t, rng, 3)
		want, err := n.PredictBatch(x)
		if err != nil {
			t.Fatal(name, err)
		}
		got, err := m.PredictBatch(x)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		difference(t, name, got, want)
		if testing.Verbose() {
			t.Log(name, m)
		}
	}
}

// operatorCase is a model in testdata/operators.json with the results of ONNX
// Runtime.
type operatorCase struct {
	Name    string    `json:"name"`
	Model   []byte    `json:"model"`
	Refused string    `json:"refused"`
	Input   []float32 `json:"input"`
	Shape   []int     `json:"shape"`
	Output  []float32 `json:"output"`
	Samples int       `json:"samples"`
}

func operatorCases(t testing.TB) []operatorCase {
	t.Helper()
	js, err := os.ReadFile("testdata/operators.json")
	if err != nil {
		t.Fatal(err)
	}
	var all []operatorCase
	if err := json.Unmarshal(js, &all); err != nil {
		t.Fatal(err)
	}
	return all
}

// Every operator gives the same result as in ONNX Runtime.
func TestOperators(t *testing.T) {
	for _, c := range operatorCases(t) {
		t.Run(c.Name, func(t *testing.T) {
			n, err := Read(bytes.NewReader(c.Model), Config{})
			if c.Refused != "" {
				if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.Refused) {
					t.Fatalf("got %v, want a message with %q", err, c.Refused)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			x, err := tensor.FromSlice(c.Input, append([]int{c.Samples}, n.Input()...)...)
			if err != nil {
				t.Fatal(err)
			}
			got, err := n.PredictBatch(x)
			if err != nil {
				t.Fatal(err)
			}
			if len(c.Shape) == 1 { // one number per sample
				c.Shape = append(c.Shape, 1)
			}
			want, err := tensor.FromSlice(c.Output, c.Shape...)
			if err != nil {
				t.Fatal(err)
			}
			difference(t, c.Name, got, want)

			// The network can be written and read again.
			var b bytes.Buffer
			if err := Write(&b, n); err != nil {
				t.Fatal(err)
			}
			file := "op-" + strings.NewReplacer(" ", "-", ",", "").Replace(c.Name)
			keepModel(t, file, b.Bytes(), x, got)
			again, err := Read(&b, Config{})
			if err != nil {
				t.Fatalf("second time: %v", err)
			}
			if got, err = again.PredictBatch(x); err != nil {
				t.Fatalf("second time: %v", err)
			}
			difference(t, "second time", got, want)

			// It can be saved.
			arch, err := n.Architecture()
			if err != nil {
				t.Fatal(err)
			}
			params := map[string][]float32{}
			for _, p := range n.Params() {
				params[p.Name] = p.Value.Data()
			}
			restored, err := nn.Restore(arch, func(name string, _ []int) ([]float32, error) { return params[name], nil })
			if err != nil {
				t.Fatalf("restored: %v", err)
			}
			if got, err = restored.PredictBatch(x); err != nil {
				t.Fatalf("restored: %v", err)
			}
			difference(t, "restored", got, want)
		})
	}
}

// keepModel writes a model with an input and its output for testdata/runtime.py.
func keepModel(t *testing.T, name string, model []byte, x, y *tensor.Tensor) {
	t.Helper()
	if *keep == "" {
		return
	}
	js, err := json.Marshal(map[string]any{"input": x.Data(), "shape": x.Shape(), "output": y.Data()})
	if err != nil {
		t.Fatal(err)
	}
	for end, content := range map[string][]byte{".onnx": model, ".json": js} {
		if err := os.WriteFile(filepath.Join(*keep, name+end), content, 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

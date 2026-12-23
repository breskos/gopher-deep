package onnx

import (
	"errors"
	"flag"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

var official = flag.String("official", "", "folder of the test models in the Python package onnx: onnx/backend/test/data")

// TestOfficialModels runs the models that the ONNX project tests programs with.
// Many come from PyTorch, others are well-known architectures for photos. It
// counts those that are refused; a wrong result is an error.
func TestOfficialModels(t *testing.T) {
	if *official == "" {
		t.Skip("needs -official")
	}
	right, refused := 0, 0
	check := func(name, model string, inputs []string, output string) {
		load := func(path string) *tensor.Tensor {
			b, err := os.ReadFile(path)
			if err != nil {
				return nil
			}
			_, a, err := decodeArray(b, nil)
			if err != nil || len(a.shape) == 0 {
				return nil
			}
			x, err := tensor.FromSlice(a.convert(false).floats, a.shape...)
			if err != nil {
				return nil
			}
			return x
		}
		n, err := Load(model, Config{})
		if errors.Is(err, ErrUnsupported) {
			t.Logf("refused  %-40s %v", name, err)
			refused++
			return
		}
		if err != nil {
			t.Logf("no       %-40s %v", name, err)
			return
		}
		want := load(output)
		if want == nil {
			t.Logf("no data  %s", name)
			return
		}
		x, err := tensor.New(append([]int{want.Dim(0)}, n.Input()...)...)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = float32(i%255) / 255
		}
		at, width := 0, x.Len()/x.Dim(0) // several inputs stand next to each other
		for _, path := range inputs {
			v := load(path)
			if v == nil || v.Dim(0) != x.Dim(0) || at+v.Len()/v.Dim(0) > width {
				t.Logf("no data  %s", name)
				return
			}
			size := v.Len() / v.Dim(0)
			for i := range v.Dim(0) {
				copy(x.Data()[i*width+at:], v.Data()[i*size:(i+1)*size])
			}
			at += size
		}
		if len(inputs) > 0 && at != width {
			t.Logf("no data  %s", name)
			return
		}
		got, err := n.PredictBatch(x)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			return
		}
		if got.Len() == want.Len() {
			if want, err = tensor.FromSlice(want.Data(), got.Shape()...); err != nil {
				t.Fatal(err)
			}
		}
		for i, v := range want.Data() {
			if v != v && got.Data()[i] != got.Data()[i] { // both are not numbers
				got.Data()[i], want.Data()[i] = 0, 0
			}
		}
		difference(t, name, got, want)
		right++
		t.Logf("computed %-40s %v", name, n)
	}
	for _, group := range []string{"pytorch-converted", "pytorch-operator", "simple", "node"} {
		all, _ := filepath.Glob(filepath.Join(*official, group, "*", "model.onnx"))
		for _, path := range all {
			dir := filepath.Join(filepath.Dir(path), "test_data_set_0")
			inputs, _ := filepath.Glob(filepath.Join(dir, "input_*.pb"))
			check(filepath.Base(filepath.Dir(path)), path, inputs, filepath.Join(dir, "output_0.pb"))
		}
	}
	all, _ := filepath.Glob(filepath.Join(*official, "light", "*.onnx"))
	for _, path := range all {
		check(filepath.Base(path), path, nil, path[:len(path)-5]+"_output_0.pb")
	}
	t.Logf("%d right or reported, %d refused", right, refused)
}

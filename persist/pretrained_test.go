package persist

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestLoadPretrained(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.safetensors")
	source := network(t, 1, 5, nil)
	if err := SaveNetwork(path, source); err != nil {
		t.Fatal(err)
	}
	list, err := Tensors(path)
	if err != nil || len(list) != 4 || list[0].Name != "1.bias" || list[0].DType != "F32" || !slices.Equal(list[1].Shape, []int{5, 4}) {
		t.Errorf("tensors %v, %v", list, err)
	}

	n := network(t, 2, 5, nil)
	missing, err := LoadPretrained(path, n, func(name string) string {
		if strings.HasPrefix(name, "4.") {
			return "" // a new last layer
		}
		return name
	})
	if err != nil || !slices.Equal(missing, []string{"4.weight", "4.bias"}) {
		t.Fatalf("missing %v, %v", missing, err)
	}
	for i, p := range n.Params() {
		same := slices.Equal(p.Value.Data(), source.Params()[i].Value.Data())
		if want := i < 2 || p.Name == "4.bias"; same != want { // all biases start with zero
			t.Errorf("%s: loaded %v, want %v", p.Name, same, want)
		}
	}
	if missing, err := LoadPretrained(path, n, nil); err != nil || missing != nil || !slices.Equal(predict(t, n), predict(t, source)) {
		t.Errorf("same names: missing %v, %v", missing, err)
	}

	other := network(t, 3, 6, nil)
	before := predict(t, other)
	if _, err := LoadPretrained(path, other, nil); !errors.Is(err, ErrMismatch) || !slices.Equal(predict(t, other), before) {
		t.Errorf("other shape: %v", err)
	}
	if _, err := LoadPretrained(path, n, func(string) string { return "x" }); !errors.Is(err, ErrMismatch) {
		t.Errorf("no common names: %v", err)
	}
	for _, f := range []func(string) error{
		func(p string) error { _, err := LoadPretrained(p, n, nil); return err },
		func(p string) error { _, err := Tensors(p); return err },
	} {
		if err := f(path + "x"); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("no file: %v", err)
		}
	}
}

// Files of other programs often hold float16 values and have no metadata of
// this library.
func TestLoadPretrainedHalf(t *testing.T) {
	path := filepath.Join(t.TempDir(), "half.safetensors")
	header := `{"fc.bias":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}`
	b := append([]byte{byte(len(header)), 0, 0, 0, 0, 0, 0, 0}, header...)
	if err := os.WriteFile(path, append(b, 0x00, 0xC0, 0x00, 0x3C), 0o644); err != nil {
		t.Fatal(err)
	}
	n := network(t, 1, 5, nil)
	missing, err := LoadPretrained(path, n, func(name string) string { return strings.Replace(name, "4.", "fc.", 1) })
	if err != nil || len(missing) != 3 || !slices.Equal(n.Params()[3].Value.Data(), []float32{-2, 1}) {
		t.Errorf("missing %v, bias %v, %v", missing, n.Params()[3].Value.Data(), err)
	}
}

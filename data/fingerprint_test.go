package data

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestFingerprint(t *testing.T) {
	seen := map[string]string{}
	add := func(name string, set Dataset, err error) string {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		f, err := Fingerprint(set)
		if err != nil || len(f) != 16 {
			t.Fatalf("%s: %q %v", name, f, err)
		}
		if other, ok := seen[f]; ok {
			t.Errorf("%s has the fingerprint of %s", name, other)
		}
		seen[f] = name
		return f
	}
	x := func(v ...float32) *tensor.Tensor {
		r, err := tensor.FromSlice(v, 2, len(v)/2)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	set, err := Classification(x(1, 2, 3, 4), []int{0, 1})
	first := add("set", set, err)
	if f, _ := Fingerprint(set); f != first {
		t.Error("the fingerprint changes")
	}
	swapped, err := Subset(set, []int{1, 0})
	add("other order", swapped, err)
	set, err = Classification(x(1, 2, 3, 5), []int{0, 1})
	add("other value", set, err)
	set, err = Classification(x(1, 2, 3, 4), []int{0, 0})
	add("other class", set, err)
	set, err = Regression(x(1, 2, 3, 4), x(0, 1))
	add("values as targets", set, err)
	if _, err := Fingerprint(nil); !errors.Is(err, ErrData) {
		t.Error(err)
	}
	failing := Func(3, func(int) (Sample, error) { return Sample{}, errors.New("no file") })
	if _, err := Fingerprint(failing); err == nil {
		t.Error("no error for a failing set")
	}
}

package data

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func rows(t *testing.T, n, width int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(n, width)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i)
	}
	return x
}

func TestInvalid(t *testing.T) {
	x, flat := rows(t, 3, 2), rows(t, 3, 2)
	flat, _ = flat.Reshape(6)
	for name, f := range map[string]func() (Dataset, error){
		"nil x":           func() (Dataset, error) { return Classification(nil, nil) },
		"one dimension":   func() (Dataset, error) { return Classification(flat, []int{1}) },
		"missing classes": func() (Dataset, error) { return Classification(x, []int{1, 2}) },
		"nil y":           func() (Dataset, error) { return Regression(x, nil) },
		"different sizes": func() (Dataset, error) { return Regression(x, rows(t, 2, 1)) },
	} {
		if _, err := f(); !errors.Is(err, ErrData) {
			t.Errorf("%s: got %v", name, err)
		}
	}
}

func TestBatch(t *testing.T) {
	x := rows(t, 3, 2)
	c, err := Classification(x, []int{5, 6, 7})
	if err != nil {
		t.Fatal(err)
	}
	b, err := c.Batch([]int{2, 0})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(b.X.Data(), []float32{4, 5, 0, 1}) || !slices.Equal(b.Classes, []int{7, 5}) || b.Y != nil {
		t.Errorf("classification: %v %v", b.X.Data(), b.Classes)
	}
	r, err := Regression(x, rows(t, 3, 1))
	if err != nil {
		t.Fatal(err)
	}
	if b, err = r.Batch([]int{1}); err != nil || !slices.Equal(b.Y.Data(), []float32{1}) {
		t.Errorf("regression: %v %v", b.Y, err)
	}
	perStep, err := Classification(x, []int{0, 1, 2, 3, 4, 5})
	if err != nil {
		t.Fatal(err)
	}
	if b, _ = perStep.Batch([]int{1}); !slices.Equal(b.Classes, []int{2, 3}) {
		t.Errorf("two classes per sample: %v", b.Classes)
	}
	for _, bad := range [][]int{{3}, {-1}, {}} {
		if _, err := c.Batch(bad); err == nil {
			t.Errorf("Batch(%v): no error", bad)
		}
	}
}

func TestSplitAndSubset(t *testing.T) {
	set, _ := Classification(rows(t, 10, 1), []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9})
	train, val, err := Split(set, 0.3, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	var seen []int
	for _, part := range []Dataset{train, val} {
		for i := range part.Len() {
			b, err := part.Batch([]int{i})
			if err != nil {
				t.Fatal(err)
			}
			seen = append(seen, b.Classes[0])
		}
	}
	slices.Sort(seen)
	if train.Len() != 7 || val.Len() != 3 || !slices.Equal(seen, []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		t.Errorf("split into %d and %d: %v", train.Len(), val.Len(), seen)
	}
	if a, b, err := Split(set, 0.001, nil); err != nil || a.Len() != 9 || b.Len() != 1 {
		t.Error("both parts need at least one sample")
	}
	for _, ratio := range []float64{0, 1, -1} {
		if _, _, err := Split(set, ratio, nil); !errors.Is(err, ErrData) {
			t.Errorf("ratio %v: %v", ratio, err)
		}
	}
	if _, err := Subset(set, []int{10}); !errors.Is(err, ErrData) {
		t.Errorf("Subset: %v", err)
	}
	s, err := Subset(set, []int{4, 2})
	if err != nil {
		t.Fatal(err)
	}
	if b, err := s.Batch([]int{1}); err != nil || b.Classes[0] != 2 {
		t.Errorf("subset: %v %v", b.Classes, err)
	}
	if _, err := s.Batch([]int{2}); !errors.Is(err, ErrData) {
		t.Errorf("index outside the subset: %v", err)
	}
}

func ExampleClasses() {
	classes, labels := Classes([]string{"dog", "cat", "dog", "bird"})
	fmt.Println(classes, labels)
	// Output: [2 1 2 0] [bird cat dog]
}

func TestNoDataset(t *testing.T) {
	_, err1 := Subset(nil, nil)
	_, _, err2 := Split(nil, 0.5, nil)
	_, _, err3 := Cut(nil, 0.5)
	_, err4 := InMemory(nil)
	for i, err := range []error{err1, err2, err3, err4} {
		if !errors.Is(err, ErrData) {
			t.Errorf("%d: %v", i, err)
		}
	}
}

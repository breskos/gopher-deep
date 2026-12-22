package tensor

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestInvalidShapes(t *testing.T) {
	for _, shape := range [][]int{{0}, {-1}, {2, 0, 3}, {math.MaxInt, 2}, {1 << 20, 1 << 20, 1 << 30}} {
		if _, err := New(shape...); !errors.Is(err, ErrShape) {
			t.Errorf("New(%v): got %v, want ErrShape", shape, err)
		}
		if _, err := FromSlice(nil, shape...); !errors.Is(err, ErrShape) {
			t.Errorf("FromSlice(%v): got %v, want ErrShape", shape, err)
		}
	}
	if _, err := FromSlice(make([]float32, 5), 2, 3); !errors.Is(err, ErrShape) {
		t.Errorf("wrong length: got %v", err)
	}
	for _, rows := range [][][]float64{nil, {{}}, {{1, 2}, {3}}} {
		if _, err := FromRows(rows); !errors.Is(err, ErrShape) {
			t.Errorf("FromRows(%v): got %v", rows, err)
		}
	}
}

func TestSharingAndCopying(t *testing.T) {
	x, err := FromRows([][]float64{{1, 2, 3}, {4, 5, 6}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := x.Reshape(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	c := x.Clone()
	r.Data()[0] = 9
	if x.Data()[0] != 9 || c.Data()[0] != 1 {
		t.Errorf("Reshape must share and Clone must copy: %v, %v", x.Data(), c.Data())
	}
	x.Shape()[0] = 7
	if x.Dim(0) != 2 {
		t.Error("Shape must return a copy")
	}
	if _, err := x.Reshape(4); !errors.Is(err, ErrShape) {
		t.Errorf("Reshape: got %v", err)
	}
	if x.SameShape(r) || !x.SameShape(c) {
		t.Error("SameShape is wrong")
	}
}

func TestDimsAndRows(t *testing.T) {
	x, err := New(2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	if x.Dims() != 3 || x.Len() != 24 || x.Dim(-1) != 4 || x.Dim(3) != 0 || x.Dim(-4) != 0 {
		t.Errorf("wrong dimensions: %d %d %d", x.Dims(), x.Len(), x.Dim(-1))
	}
	row, err := x.Row(1)
	if err != nil {
		t.Fatal(err)
	}
	row.Data()[0] = 5
	if !slices.Equal(row.Shape(), []int{3, 4}) || x.Data()[12] != 5 {
		t.Errorf("row: %v %v", row, x.Data())
	}
	for _, i := range []int{-1, 2} {
		if _, err := x.Row(i); !errors.Is(err, ErrShape) {
			t.Errorf("Row(%d): got %v", i, err)
		}
	}
	s, err := New()
	if err != nil || s.Len() != 1 {
		t.Errorf("scalar: %v %v", s, err)
	}
	if _, err := s.Row(0); err == nil {
		t.Error("a scalar has no rows")
	}
}

func ExampleFromSlice() {
	x, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		panic(err)
	}
	row, _ := x.Row(1)
	fmt.Println(x, row.Data())
	// Output: tensor[2 3] [4 5 6]
}

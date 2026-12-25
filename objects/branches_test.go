package objects

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

func TestErrShapeIsAShapeError(t *testing.T) {
	if !errors.Is(ErrShape, tensor.ErrShape) {
		t.Error("ErrShape does not match tensor.ErrShape alone")
	}
}

// always answers every request with one image, even with none asked for.
type always struct{ x *tensor.Tensor }

func (always) Len() int                          { return 1 }
func (a always) Batch([]int) (data.Batch, error) { return data.Batch{X: a.x}, nil }

func TestBatchOfNoImages(t *testing.T) {
	x, _ := tensor.New(1, 3, 2*Stride, 2*Stride)
	set, err := NewSet(always{x}, [][]Box{nil}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := set.Batch(nil); err == nil {
		t.Errorf("%v for no images", b)
	}
}

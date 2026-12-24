package tensor_test

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/objects"
	"github.com/breskos/gopher-deep/tensor"
)

// One check finds the shape errors of every package.
func TestShapeErrors(t *testing.T) {
	for _, err := range []error{grad.ErrShape, nn.ErrShape, objects.ErrShape, tensor.ErrShape} {
		if !errors.Is(err, tensor.ErrShape) || err.Error() == "" {
			t.Errorf("%v does not match tensor.ErrShape", err)
		}
	}
	if errors.Is(grad.ErrValue, tensor.ErrShape) {
		t.Error("ErrValue matches")
	}
}

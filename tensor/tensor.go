// Package tensor holds the data that networks work on: a shape and float32
// values.
//
// A Tensor is a container. Arithmetic lives in package grad, so there is one
// place to look for an operation. Values are always contiguous and row-major:
// the last dimension changes fastest.
package tensor

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// ErrShape is returned when a shape is invalid or does not fit the data. The shape errors of
// the other packages, such as grad.ErrShape and nn.ErrShape, match it with errors.Is, so one
// check finds them all.
var ErrShape = errors.New("tensor: invalid shape")

// Tensor is a dense, row-major array of float32 values. Create it with New,
// FromSlice or FromRows; the zero value is not usable.
type Tensor struct {
	shape []int
	data  []float32
}

// Size returns the number of values of a shape. Every dimension must be
// positive; an empty shape is a scalar with one value.
func Size(shape []int) (int, error) {
	n := 1
	for _, d := range shape {
		if d <= 0 {
			return 0, fmt.Errorf("%w: %v has a dimension that is not positive", ErrShape, shape)
		}
		if n > math.MaxInt/4/d {
			return 0, fmt.Errorf("%w: %v is too large", ErrShape, shape)
		}
		n *= d
	}
	return n, nil
}

// New returns a tensor of zeros.
func New(shape ...int) (*Tensor, error) {
	n, err := Size(shape)
	if err != nil {
		return nil, err
	}
	return &Tensor{shape: slices.Clone(shape), data: make([]float32, n)}, nil
}

// FromSlice returns a tensor that shares data with the caller. The product of
// the shape must equal len(data).
func FromSlice(data []float32, shape ...int) (*Tensor, error) {
	n, err := Size(shape)
	if err != nil {
		return nil, err
	}
	if n != len(data) {
		return nil, fmt.Errorf("%w: %v needs %d values, got %d", ErrShape, shape, n, len(data))
	}
	return &Tensor{shape: slices.Clone(shape), data: data}, nil
}

// FromRows copies rows of equal length into a tensor of shape
// [len(rows), len(rows[0])]. It takes float64 values, the type most Go code
// and gopher-learn use.
func FromRows(rows [][]float64) (*Tensor, error) {
	if len(rows) == 0 || len(rows[0]) == 0 {
		return nil, fmt.Errorf("%w: no values", ErrShape)
	}
	width := len(rows[0])
	data := make([]float32, 0, len(rows)*width)
	for i, r := range rows {
		if len(r) != width {
			return nil, fmt.Errorf("%w: row %d has %d values, row 0 has %d", ErrShape, i, len(r), width)
		}
		for _, v := range r {
			data = append(data, float32(v))
		}
	}
	return &Tensor{shape: []int{len(rows), width}, data: data}, nil
}

// Shape returns a copy of the shape.
func (t *Tensor) Shape() []int { return slices.Clone(t.shape) }

// Dims returns the number of dimensions.
func (t *Tensor) Dims() int { return len(t.shape) }

// Dim returns the size of dimension i. Negative values count from the end.
// It returns 0 if there is no such dimension.
func (t *Tensor) Dim(i int) int {
	if i < 0 {
		i += len(t.shape)
	}
	if i < 0 || i >= len(t.shape) {
		return 0
	}
	return t.shape[i]
}

// Len returns the number of values.
func (t *Tensor) Len() int { return len(t.data) }

// Data returns the values in row-major order. It is not a copy: writing to the
// slice changes the tensor.
func (t *Tensor) Data() []float32 { return t.data }

// SameShape reports whether t and o have the same shape.
func (t *Tensor) SameShape(o *Tensor) bool { return slices.Equal(t.shape, o.shape) }

// Reshape returns a tensor with a new shape that shares the data of t.
func (t *Tensor) Reshape(shape ...int) (*Tensor, error) { return FromSlice(t.data, shape...) }

// Clone returns a copy that shares nothing with t.
func (t *Tensor) Clone() *Tensor {
	return &Tensor{shape: slices.Clone(t.shape), data: slices.Clone(t.data)}
}

// Row returns entry i of the first dimension, for example one sample of a
// batch. It shares the data of t.
func (t *Tensor) Row(i int) (*Tensor, error) {
	if len(t.shape) == 0 || i < 0 || i >= t.shape[0] {
		return nil, fmt.Errorf("%w: no row %d in %v", ErrShape, i, t.shape)
	}
	n := len(t.data) / t.shape[0]
	return &Tensor{shape: slices.Clone(t.shape[1:]), data: t.data[i*n : (i+1)*n : (i+1)*n]}, nil
}

// String describes the tensor by its shape, for example "tensor[32 784]".
func (t *Tensor) String() string {
	if t == nil {
		return "nil tensor"
	}
	return fmt.Sprintf("tensor%v", t.shape)
}

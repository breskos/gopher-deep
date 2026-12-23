package persist

import (
	"fmt"
	"io"
	"slices"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

// Tensor describes one entry of a safetensors file.
type Tensor struct {
	Name  string // as in the file, e.g. "layer1.0.conv1.weight"
	DType string // such as "F32", "F16" or "BF16"
	Shape []int  // empty for a single value
}

// Tensors lists the content of a safetensors file from any source, sorted by
// name. It helps to write the names function of LoadPretrained.
func Tensors(path string) ([]Tensor, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, formatError(err)
	}
	defer func() { _ = f.Close() }()
	var out []Tensor
	for _, t := range f.Tensors() {
		out = append(out, Tensor{Name: t.Name, DType: t.DType, Shape: slices.Clone(t.Shape)})
	}
	return out, nil
}

// LoadPretrained reads those parameters of a network that a safetensors file
// contains; the others keep their values. Use it to continue with the weights
// of another network, also from other programs. float16 and bfloat16 values are
// converted to float32.
//
// names returns the name in the file for a parameter of the network, or "" to
// leave it out, for example for a new last layer. Nil uses the same names. The
// result lists the parameters that were left out or are not in the file; check
// it, because a wrong name is not an error. A different shape is an error. If
// it returns an error, the network is unchanged.
func LoadPretrained(path string, n *nn.Network, names func(param string) string) (missing []string, err error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, formatError(err)
	}
	defer func() { _ = f.Close() }()
	return readPretrained(f, n, names)
}

// ReadPretrained is LoadPretrained for a file of the given size in r, for
// example a bytes.Reader over an embedded file.
func ReadPretrained(r io.ReaderAt, size int64, n *nn.Network, names func(param string) string) (missing []string, err error) {
	f, err := safetensors.Read(r, size)
	if err != nil {
		return nil, formatError(err)
	}
	return readPretrained(f, n, names)
}

func readPretrained(f *safetensors.File, n *nn.Network, names func(string) string) (missing []string, err error) {
	params := n.Params()
	loaded := make([][]float32, len(params))
	for i, p := range params {
		name := p.Name
		if names != nil {
			name = names(name)
		}
		if _, ok := f.Tensor(name); !ok {
			missing = append(missing, p.Name)
			continue
		}
		if loaded[i], err = values(f, name, p.Value.Shape()); err != nil {
			return nil, fmt.Errorf("%w: %s: %w", ErrMismatch, p.Name, err)
		}
	}
	if len(missing) == len(params) {
		return nil, fmt.Errorf("%w: the file contains none of the parameters", ErrMismatch)
	}
	for i, p := range params {
		if loaded[i] != nil {
			copy(p.Value.Data(), loaded[i])
		}
	}
	return missing, nil
}

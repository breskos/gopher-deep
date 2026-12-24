// Package weights opens the weights of a model in a folder of the Hugging Face hub, in the
// format safetensors or, if there is none, in pytorch_model.bin of PyTorch.
package weights

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/internal/torchfile"
)

// File gives the tensors of a file of weights.
type File interface {
	// Float32 returns the values of a tensor and its shape.
	Float32(name string) ([]float32, []int, error)
	// Has reports whether there is a tensor of that name.
	Has(name string) bool
	Close() error
}

type safe struct{ *safetensors.File }

func (s safe) Has(name string) bool {
	_, ok := s.Tensor(name)
	return ok
}

// Open opens model.safetensors in dir, or pytorch_model.bin if that is missing.
func Open(dir string) (File, error) {
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err == nil {
		return safe{f}, nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	bin := filepath.Join(dir, "pytorch_model.bin")
	if _, statErr := os.Stat(bin); statErr != nil {
		return nil, fmt.Errorf("neither model.safetensors nor pytorch_model.bin: %w", err)
	}
	t, err := torchfile.Open(bin)
	if err != nil {
		return nil, err
	}
	return t, nil
}

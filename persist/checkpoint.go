package persist

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

type checkpoint struct{ path string }

// Checkpoint stores the state of a training run in a file, for
// nn.FitConfig.Checkpoint. If the file exists, Fit continues from there;
// delete it to start again. It is about four times as large as the weights,
// because it also holds the best weights and the state of the optimizer. An
// existing file is replaced only after the new one is complete, so a crash
// never damages it.
func Checkpoint(path string) nn.Checkpoint { return checkpoint{path} }

func (c checkpoint) Save(s *nn.TrainingState) error {
	names := make([]string, 0, len(s.Values))
	for name := range s.Values {
		names = append(names, name)
	}
	slices.Sort(names)
	entries := make([]safetensors.Entry, len(names))
	for i, name := range names {
		entries[i] = safetensors.Entry{Name: name, Shape: []int{len(s.Values[name])}, Data: s.Values[name]}
	}
	metadata := header(map[string]string{"training": string(s.Info)})
	return save(c.path, func(w io.Writer) error { return safetensors.Write(w, metadata, entries) })
}

func (c checkpoint) Load() (*nn.TrainingState, error) {
	f, err := safetensors.Open(c.path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, formatError(err)
	}
	defer func() { _ = f.Close() }()
	if f.Metadata["format"] != "gopher-deep" || f.Metadata["version"] != formatVersion || f.Metadata["training"] == "" {
		return nil, fmt.Errorf("%w: %s is not a checkpoint of a training run", ErrFormat, c.path)
	}
	s := &nn.TrainingState{Values: map[string][]float32{}, Info: []byte(f.Metadata["training"])}
	for _, t := range f.Tensors() {
		v, err := values(f, t.Name, t.Shape)
		if err != nil {
			return nil, formatError(err)
		}
		s.Values[t.Name] = v
	}
	return s, nil
}

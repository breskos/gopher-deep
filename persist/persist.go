// Package persist saves and loads networks.
//
// A model is one file in the safetensors format, which many tools can read,
// including the Python package of the same name. The architecture and the
// labels are stored as JSON in the metadata of the file.
//
// Networks made of the layers of package nn are saved with SaveNetwork and
// loaded with LoadNetwork. For networks with layers of your own, use
// SaveWeights, create the network in code and call LoadWeights.
//
// Loading validates everything it reads. A damaged or malicious file gives an
// error; it neither crashes the program nor makes it allocate much more memory
// than the size of the file, or four times that for int8 weights.
package persist

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

// formatVersion is increased when old programs cannot read new files.
const formatVersion = "1"

var (
	// ErrFormat is returned for files that are damaged, not written by this
	// package or written by a newer version.
	ErrFormat = errors.New("persist: invalid model file")
	// ErrMismatch is returned by LoadWeights if the file does not fit the
	// network.
	ErrMismatch = errors.New("persist: weights do not fit the network")
)

// SaveNetwork writes a network to a file. An existing file is replaced only
// after the new one is complete.
func SaveNetwork(path string, n *nn.Network) error {
	return save(path, func(w io.Writer) error { return WriteNetwork(w, n) })
}

// WriteNetwork writes a network to w. It fails with nn.ErrCustomLayer if the
// network contains layers that are not part of package nn.
func WriteNetwork(w io.Writer, n *nn.Network) error {
	arch, err := n.Architecture()
	if err != nil {
		return fmt.Errorf("persist: %w (or save it with SaveWeights)", err)
	}
	return write(w, n, map[string]string{"architecture": string(arch)})
}

// SaveWeights writes only the parameters of a network to a file, with their
// names. It works for every network.
func SaveWeights(path string, n *nn.Network) error {
	return save(path, func(w io.Writer) error { return WriteWeights(w, n) })
}

// WriteWeights writes the content of SaveWeights to w.
func WriteWeights(w io.Writer, n *nn.Network) error { return write(w, n, map[string]string{}) }

// header adds the entries that every file has.
func header(metadata map[string]string) map[string]string {
	metadata["format"], metadata["version"] = "gopher-deep", formatVersion
	return metadata
}

func write(w io.Writer, n *nn.Network, metadata map[string]string) error {
	var entries []safetensors.Entry
	for _, p := range n.Params() {
		entries = append(entries, safetensors.Entry{Name: p.Name, Shape: p.Value.Shape(), Data: p.Value.Data()})
	}
	return safetensors.Write(w, header(metadata), entries)
}

// save writes a file under a temporary name and renames it at the end.
func save(path string, write func(io.Writer) error) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			_ = f.Close()
			_ = os.Remove(f.Name())
		}
	}()
	if err = write(f); err != nil {
		return err
	}
	if err = f.Chmod(0o644); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

// LoadNetwork reads a network from a file written by SaveNetwork.
func LoadNetwork(path string) (*nn.Network, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, formatError(err)
	}
	defer func() { _ = f.Close() }()
	return restore(f)
}

// ReadNetwork reads a network of the given size from r, for example from a
// bytes.Reader over an embedded file.
func ReadNetwork(r io.ReaderAt, size int64) (*nn.Network, error) {
	f, err := safetensors.Read(r, size)
	if err != nil {
		return nil, formatError(err)
	}
	return restore(f)
}

// formatError marks everything but errors of the file system as ErrFormat.
func formatError(err error) error {
	var pathErr *os.PathError
	if errors.As(err, &pathErr) {
		return err
	}
	return fmt.Errorf("%w: %w", ErrFormat, err)
}

func restore(f *safetensors.File) (*nn.Network, error) {
	switch m := f.Metadata; {
	case m["format"] != "gopher-deep":
		return nil, fmt.Errorf("%w: not written by gopher-deep", ErrFormat)
	case m["version"] != formatVersion:
		return nil, fmt.Errorf("%w: format version %q, this program reads %s", ErrFormat, m["version"], formatVersion)
	case m["architecture"] == "":
		return nil, fmt.Errorf("%w: the file contains only weights; create the network and use LoadWeights", ErrFormat)
	}
	used := 0
	n, err := nn.Restore([]byte(f.Metadata["architecture"]), func(name string, shape []int) ([]float32, error) {
		used++
		return values(f, name, shape)
	})
	if err != nil {
		return nil, formatError(err)
	}
	if have := count(f); used != have {
		return nil, fmt.Errorf("%w: %d tensors, the network has %d", ErrFormat, have, used)
	}
	return n, nil
}

// count returns the number of parameters in a file, without the scales of int8
// tensors.
func count(f *safetensors.File) int {
	n := 0
	for _, t := range f.Tensors() {
		if owner, ok := strings.CutSuffix(t.Name, scaleSuffix); ok {
			if o, ok := f.Tensor(owner); ok && o.DType == "I8" {
				continue
			}
		}
		n++
	}
	return n
}

// values reads a tensor after checking its shape.
func values(f *safetensors.File, name string, shape []int) ([]float32, error) {
	t, ok := f.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("tensor %q is missing", name)
	}
	if !slices.Equal(t.Shape, shape) {
		return nil, fmt.Errorf("tensor %q has shape %v, the network needs %v", name, t.Shape, shape)
	}
	v, _, err := f.Float32(name)
	if err != nil {
		return nil, err
	}
	if t.DType == "I8" {
		if err := scaled(f, t, v); err != nil {
			return nil, err
		}
	}
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return nil, fmt.Errorf("tensor %q contains NaN or infinite values", name)
		}
	}
	return v, nil
}

// LoadWeights reads the parameters of a network from a file written by
// SaveWeights or SaveNetwork. Names and shapes must match exactly. If it
// returns an error, the network is unchanged.
func LoadWeights(path string, n *nn.Network) error {
	f, err := safetensors.Open(path)
	if err != nil {
		return formatError(err)
	}
	defer func() { _ = f.Close() }()
	return readWeights(f, n)
}

// ReadWeights is LoadWeights for a file of the given size in r, for example a
// bytes.Reader over an embedded file.
func ReadWeights(r io.ReaderAt, size int64, n *nn.Network) error {
	f, err := safetensors.Read(r, size)
	if err != nil {
		return formatError(err)
	}
	return readWeights(f, n)
}

func readWeights(f *safetensors.File, n *nn.Network) (err error) {
	params := n.Params()
	if have := count(f); len(params) != have {
		return fmt.Errorf("%w: the file has %d tensors, the network %d", ErrMismatch, have, len(params))
	}
	loaded := make([][]float32, len(params))
	for i, p := range params {
		if loaded[i], err = values(f, p.Name, p.Value.Shape()); err != nil {
			return fmt.Errorf("%w: %w", ErrMismatch, err)
		}
	}
	for i, p := range params {
		copy(p.Value.Data(), loaded[i])
	}
	return nil
}

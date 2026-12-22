package persist

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func network(t testing.TB, seed uint64, hidden int, wrap func(nn.Layer) nn.Layer) *nn.Network {
	t.Helper()
	act := nn.Tanh()
	if wrap != nil {
		act = wrap(act)
	}
	n, err := nn.New(nn.Config{
		Input:  []int{2, 2},
		Layers: []nn.Layer{nn.Flatten(), nn.Dense(hidden), act, nn.Dropout(0.1), nn.Dense(2)},
		Labels: []string{"no", "yes"},
		Rand:   rand.New(rand.NewPCG(seed, 1)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

type custom struct{ nn.Layer }

func wrapCustom(l nn.Layer) nn.Layer { return custom{l} }

func predict(t testing.TB, n *nn.Network) []float32 {
	t.Helper()
	x, _ := tensor.FromSlice([]float32{1, -2, 0.5, 3}, 2, 2)
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func TestNetworkRoundTrip(t *testing.T) {
	n := network(t, 1, 5, nil)
	path := filepath.Join(t.TempDir(), "model.safetensors")
	for range 2 { // the second time replaces the file
		if err := SaveNetwork(path, n); err != nil {
			t.Fatal(err)
		}
	}
	m, err := LoadNetwork(path)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(predict(t, n), predict(t, m)) || !slices.Equal(n.Labels(), m.Labels()) {
		t.Error("the loaded network differs")
	}
	files, _ := os.ReadDir(filepath.Dir(path))
	if len(files) != 1 {
		t.Errorf("temporary files left behind: %v", files)
	}
	b, _ := os.ReadFile(path)
	if m, err = ReadNetwork(bytes.NewReader(b), int64(len(b))); err != nil || !slices.Equal(predict(t, n), predict(t, m)) {
		t.Errorf("ReadNetwork: %v", err)
	}
}

func TestWeightsRoundTrip(t *testing.T) {
	a, b := network(t, 1, 5, wrapCustom), network(t, 2, 5, wrapCustom)
	path := filepath.Join(t.TempDir(), "weights.safetensors")
	if err := SaveNetwork(path, a); !errors.Is(err, nn.ErrCustomLayer) {
		t.Errorf("SaveNetwork with a custom layer: %v", err)
	}
	if err := SaveWeights(path, a); err != nil {
		t.Fatal(err)
	}
	if err := LoadWeights(path, b); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(predict(t, a), predict(t, b)) {
		t.Error("the networks differ")
	}
	if _, err := LoadNetwork(path); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "LoadWeights") {
		t.Errorf("LoadNetwork on weights: %v", err)
	}
	other := network(t, 3, 6, nil)
	before := predict(t, other)
	if err := LoadWeights(path, other); !errors.Is(err, ErrMismatch) {
		t.Errorf("other size: %v", err)
	}
	if !slices.Equal(before, predict(t, other)) {
		t.Error("a failed LoadWeights changed the network")
	}
	small, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(1)}})
	if err != nil {
		t.Fatal(err)
	}
	if err := LoadWeights(path, small); !errors.Is(err, ErrMismatch) {
		t.Errorf("other number of layers: %v", err)
	}
}

func TestLoadErrors(t *testing.T) {
	dir := t.TempDir()
	missing := filepath.Join(dir, "missing")
	if _, err := LoadNetwork(missing); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
	if err := LoadWeights(missing, network(t, 1, 2, nil)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
	if err := SaveNetwork(filepath.Join(missing, "x"), network(t, 1, 2, nil)); err == nil {
		t.Error("missing folder: no error")
	}
	if _, err := ReadNetwork(strings.NewReader("no"), 2); !errors.Is(err, ErrFormat) {
		t.Errorf("garbage: %v", err)
	}

	dense := `{"input":[1],"layers":[{"type":"dense","size":1}]}`
	w := safetensors.Entry{Name: "0.weight", Shape: []int{1, 1}, Data: []float32{1}}
	b := safetensors.Entry{Name: "0.bias", Shape: []int{1}, Data: []float32{1}}
	nan := safetensors.Entry{Name: "0.bias", Shape: []int{1}, Data: []float32{float32(math.NaN())}}
	extra := safetensors.Entry{Name: "more", Data: []float32{1}}
	for name, c := range map[string]struct {
		format, version, arch string
		entries               []safetensors.Entry
		ok                    bool
	}{
		"valid":          {"gopher-deep", "1", dense, []safetensors.Entry{w, b}, true},
		"foreign":        {"pt", "1", dense, []safetensors.Entry{w, b}, false},
		"newer":          {"gopher-deep", "2", dense, []safetensors.Entry{w, b}, false},
		"bad JSON":       {"gopher-deep", "1", "{", []safetensors.Entry{w, b}, false},
		"missing tensor": {"gopher-deep", "1", dense, []safetensors.Entry{w}, false},
		"NaN":            {"gopher-deep", "1", dense, []safetensors.Entry{w, nan}, false},
		"extra tensor":   {"gopher-deep", "1", dense, []safetensors.Entry{w, b, extra}, false},
		// must fail before it allocates terabytes
		"huge layer": {"gopher-deep", "1", `{"input":[1000000],"layers":[{"type":"dense","size":1000000}]}`, []safetensors.Entry{w, b}, false},
	} {
		var buf bytes.Buffer
		meta := map[string]string{"format": c.format, "version": c.version, "architecture": c.arch}
		if err := safetensors.Write(&buf, meta, c.entries); err != nil {
			t.Fatal(err)
		}
		_, err := ReadNetwork(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if c.ok != (err == nil) || err != nil && !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func FuzzReadNetwork(f *testing.F) {
	var buf bytes.Buffer
	if err := WriteNetwork(&buf, network(f, 1, 2, nil)); err != nil {
		f.Fatal(err)
	}
	f.Add(bytes.Clone(buf.Bytes()))
	buf.Reset()
	if err := WriteCompact(&buf, network(f, 1, 9, nil)); err != nil {
		f.Fatal(err)
	}
	f.Add(buf.Bytes())
	f.Fuzz(func(t *testing.T, b []byte) {
		n, err := ReadNetwork(bytes.NewReader(b), int64(len(b)))
		if err != nil {
			return
		}
		if err := WriteNetwork(io.Discard, n); err != nil {
			t.Errorf("a loaded network cannot be saved: %v", err)
		}
	})
}

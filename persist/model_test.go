package persist

import (
	"bytes"
	"errors"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func sample(t testing.TB, v ...float32) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice(v, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func TestModel(t *testing.T) {
	n := network(t, 1, 8, nil)
	created := time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC)
	m := &Model{Network: n, Version: "v7", Created: created, Data: "abc", Notes: "first try", Metrics: map[string]float64{"loss": 0.5, "accuracy": 0.97},
		Samples: []*tensor.Tensor{sample(t, 1, 2, 3, 4), sample(t, 0, 0, -1, 1)}}
	path := filepath.Join(t.TempDir(), "m.safetensors")
	if err := SaveModel(path, m); err != nil {
		t.Fatal(err)
	}
	got, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Version != "v7" || !got.Created.Equal(created) || got.Data != "abc" || got.Notes != "first try" || got.Metrics["accuracy"] != 0.97 || len(got.Samples) != 2 {
		t.Errorf("%+v", got)
	}
	if !slices.Equal(predict(t, got.Network), predict(t, n)) {
		t.Error("other predictions")
	}
	var b strings.Builder
	if err := got.WriteSummary(&b); err != nil || !strings.Contains(b.String(), "version  v7\n") || !strings.Contains(b.String(), "accuracy 0.97\nloss     0.5\n") {
		t.Errorf("%s %v", b.String(), err)
	}
	// Both kinds of files can be read by the other function.
	if _, err := LoadNetwork(path); err != nil {
		t.Error(err)
	}
	if err := SaveNetwork(path, n); err != nil {
		t.Fatal(err)
	}
	if got, err := LoadModel(path); err != nil || got.Network == nil || got.Version != "" {
		t.Errorf("%+v %v", got, err)
	}
	// Without a date, the file gets the current one.
	var buf bytes.Buffer
	if err := WriteModel(&buf, &Model{Network: n}); err != nil {
		t.Fatal(err)
	}
	if got, err := ReadModel(bytes.NewReader(buf.Bytes()), int64(buf.Len())); err != nil || time.Since(got.Created) > time.Minute {
		t.Errorf("%+v %v", got, err)
	}
}

func TestModelErrors(t *testing.T) {
	n := network(t, 1, 8, nil)
	var b bytes.Buffer
	if err := WriteModel(&b, &Model{Network: n, Version: "v7", Samples: []*tensor.Tensor{sample(t, 1, 2, 3, 4)}}); err != nil {
		t.Fatal(err)
	}
	read := func(file []byte) error {
		_, err := ReadModel(bytes.NewReader(file), int64(len(file)))
		return err
	}
	// One flipped bit in the weights, and another version.
	broken := bytes.Clone(b.Bytes())
	broken[len(broken)-3] ^= 1
	if err := read(broken); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "checksum") {
		t.Errorf("flipped bit: %v", err)
	}
	if err := read(bytes.Replace(b.Bytes(), []byte(`v7`), []byte(`v8`), 1)); !errors.Is(err, ErrFormat) {
		t.Errorf("changed version: %v", err)
	}
	if err := read(b.Bytes()[:20]); !errors.Is(err, ErrFormat) {
		t.Errorf("short file: %v", err)
	}
	if _, err := LoadModel(filepath.Join(t.TempDir(), "none")); err == nil || errors.Is(err, ErrFormat) {
		t.Errorf("no file: %v", err)
	}

	// Right checksums, but wrong content.
	arch, _ := n.Architecture()
	forge := func(about string) error {
		var b bytes.Buffer
		if err := write(&b, n, map[string]string{"architecture": string(arch), "model": about, "sha256": checksum(string(arch), about, n)}); err != nil {
			t.Fatal(err)
		}
		return read(b.Bytes())
	}
	if err := forge(`{"tests":[{"input":"AACAPwAAgD8AAIA/AACAPw==","output":"AACAPwAAgD8="}]}`); !errors.Is(err, ErrSelfTest) {
		t.Errorf("other outputs: %v", err)
	}
	if err := forge(`{"tests":[{"input":"AACAPwAAgD8AAIA/AACAPw==","output":""}]}`); !errors.Is(err, ErrSelfTest) {
		t.Errorf("no outputs: %v", err)
	}
	if err := forge(`{"tests":[{"input":"AACAPw=="}]}`); !errors.Is(err, ErrFormat) {
		t.Errorf("short input: %v", err)
	}
	if err := forge(`[]`); !errors.Is(err, ErrFormat) {
		t.Errorf("no object: %v", err)
	}

	nan := float32(math.NaN())
	for name, m := range map[string]*Model{
		"no model": nil, "no network": {}, "NaN": {Network: n, Samples: []*tensor.Tensor{sample(t, nan, 0, 0, 0)}},
		"no sample": {Network: n, Samples: []*tensor.Tensor{nil}}, "metric": {Network: n, Metrics: map[string]float64{"x": math.NaN()}},
		"own layer": {Network: network(t, 1, 8, wrapCustom)},
	} {
		if err := WriteModel(&b, m); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	n.Params()[0].Value.Data()[0] = nan
	if err := WriteModel(&b, &Model{Network: n}); err == nil {
		t.Error("NaN in the weights: no error")
	}
	big, err := nn.New(nn.Config{Input: []int{maxSamples}, Layers: []nn.Layer{nn.ReLU()}})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.New(maxSamples)
	if err := WriteModel(&b, &Model{Network: big, Samples: []*tensor.Tensor{x}}); err == nil {
		t.Error("too many samples: no error")
	}
}

// Files of version 1.2 can be read forever, on every type of processor. The file
// was written on arm64 with updateModel.
func TestOldModel(t *testing.T) {
	path := filepath.Join("testdata", "model-v1.2.safetensors")
	if updateModel {
		m := &Model{Network: network(t, 1, 8, nil), Version: "v1", Metrics: map[string]float64{"accuracy": 0.5}, Samples: []*tensor.Tensor{sample(t, 1, 2, 3, 4)}}
		if err := SaveModel(path, m); err != nil {
			t.Fatal(err)
		}
	}
	m, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	if m.Version != "v1" || m.Metrics["accuracy"] != 0.5 || len(m.Samples) != 1 {
		t.Errorf("%+v", m)
	}
}

const updateModel = false

// Damaged and malicious files give errors, never panics.
func FuzzReadModel(f *testing.F) {
	n := network(f, 1, 2, nil)
	var b bytes.Buffer
	if err := WriteModel(&b, &Model{Network: n, Version: "v1", Samples: []*tensor.Tensor{sample(f, 1, 2, 3, 4)}}); err != nil {
		f.Fatal(err)
	}
	f.Add(b.Bytes(), `{"tests":[{"input":"AACAPw==","output":""}]}`)
	f.Add([]byte("nonsense"), `{"created":"x"}`)
	arch, _ := n.Architecture()
	f.Fuzz(func(t *testing.T, file []byte, about string) {
		if _, err := ReadModel(bytes.NewReader(file), int64(len(file))); err != nil && !errors.Is(err, ErrFormat) && !errors.Is(err, ErrSelfTest) {
			t.Errorf("unexpected error %v", err)
		}
		// With the right checksum, the description itself is read.
		var b bytes.Buffer
		if err := write(&b, n, map[string]string{"architecture": string(arch), "model": about, "sha256": checksum(string(arch), about, n)}); err != nil {
			t.Skip()
		}
		if _, err := ReadModel(bytes.NewReader(b.Bytes()), int64(b.Len())); err != nil && !errors.Is(err, ErrFormat) && !errors.Is(err, ErrSelfTest) {
			t.Errorf("unexpected error %v", err)
		}
	})
}

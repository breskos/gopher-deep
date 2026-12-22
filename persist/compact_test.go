package persist

import (
	"bytes"
	"errors"
	"io"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

func TestCompact(t *testing.T) {
	// Layer 1 has 4 inputs and stays float32; layer 4 has 40 and becomes int8.
	n := network(t, 1, 40, nil)
	w := n.Params()[2].Value.Data()
	clear(w[:40]) // a row of zeros has no scale
	path := filepath.Join(t.TempDir(), "compact.safetensors")
	if err := SaveCompact(path, n); err != nil {
		t.Fatal(err)
	}
	list, err := Tensors(path)
	if err != nil {
		t.Fatal(err)
	}
	types := map[string]string{}
	for _, e := range list {
		types[e.Name] = e.DType
	}
	if len(types) != 5 || types["1.weight"] != "F32" || types["4.weight"] != "I8" || types["4.bias"] != "F32" || types["4.weight"+scaleSuffix] != "F32" {
		t.Errorf("types %v", types)
	}

	loaded, err := LoadNetwork(path)
	if err != nil {
		t.Fatal(err)
	}
	other, partial := network(t, 2, 40, nil), network(t, 3, 40, nil)
	if err := LoadWeights(path, other); err != nil {
		t.Fatal(err)
	}
	if missing, err := LoadPretrained(path, partial, nil); err != nil || missing != nil {
		t.Fatal(missing, err)
	}
	for _, m := range []*nn.Network{loaded, other, partial} {
		for i, p := range m.Params() {
			want := n.Params()[i].Value.Data()
			if p.Name != "4.weight" {
				if !slices.Equal(p.Value.Data(), want) {
					t.Errorf("%s changed", p.Name)
				}
				continue
			}
			top := slices.Max(want)
			top = max(top, -slices.Min(want))
			for k, v := range p.Value.Data() {
				if d := math.Abs(float64(v - want[k])); d > float64(top)/127*0.501 {
					t.Errorf("weight %d: %v, want %v", k, v, want[k])
				}
			}
		}
	}
	// Storing a loaded network again must not lose anything more.
	var a, b bytes.Buffer
	if err := WriteCompact(&a, loaded); err != nil {
		t.Fatal(err)
	}
	again, err := ReadNetwork(bytes.NewReader(a.Bytes()), int64(a.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if err := WriteCompact(&b, again); err != nil || a.Len() != b.Len() {
		t.Errorf("%d and %d bytes, %v", a.Len(), b.Len(), err)
	}
	if err := WriteCompact(io.Discard, network(t, 1, 5, wrapCustom)); !errors.Is(err, nn.ErrCustomLayer) {
		t.Errorf("custom layer: %v", err)
	}
}

func TestCompactScales(t *testing.T) {
	w := safetensors.Entry{Name: "4.weight", Shape: []int{2, 5}, Int8: make([]int8, 10)}
	bias := safetensors.Entry{Name: "4.bias", Shape: []int{2}, Data: make([]float32, 2)}
	scale := func(v ...float32) safetensors.Entry {
		return safetensors.Entry{Name: "4.weight" + scaleSuffix, Shape: []int{len(v)}, Data: v}
	}
	w.Int8[7] = -3
	for name, tc := range map[string]struct {
		entries []safetensors.Entry
		ok      bool
	}{
		"valid":     {[]safetensors.Entry{w, bias, scale(1, 0.5)}, true},
		"no scales": {[]safetensors.Entry{w, bias}, false},
		"too few":   {[]safetensors.Entry{w, bias, scale(1)}, false},
		"infinite":  {[]safetensors.Entry{w, bias, scale(1, float32(math.Inf(1)))}, false},
	} {
		var buf bytes.Buffer
		if err := safetensors.Write(&buf, nil, tc.entries); err != nil {
			t.Fatal(err)
		}
		f, err := safetensors.Read(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		if got := count(f); got != 2 && name != "no scales" {
			t.Errorf("%s: %d parameters", name, got)
		}
		v, err := values(f, "4.weight", []int{2, 5})
		if (err == nil) != tc.ok || tc.ok && v[7] != -1.5 {
			t.Errorf("%s: %v %v", name, v, err)
		}
	}
}

func TestReadWeights(t *testing.T) {
	n := network(t, 1, 5, wrapCustom)
	var buf bytes.Buffer
	if err := WriteWeights(&buf, n); err != nil {
		t.Fatal(err)
	}
	size := int64(buf.Len())
	a, b := network(t, 2, 5, wrapCustom), network(t, 3, 5, wrapCustom)
	if err := ReadWeights(bytes.NewReader(buf.Bytes()), size, a); err != nil {
		t.Fatal(err)
	}
	if missing, err := ReadPretrained(bytes.NewReader(buf.Bytes()), size, b, nil); err != nil || missing != nil {
		t.Fatal(missing, err)
	}
	for i, p := range n.Params() {
		if !slices.Equal(a.Params()[i].Value.Data(), p.Value.Data()) || !slices.Equal(b.Params()[i].Value.Data(), p.Value.Data()) {
			t.Errorf("%s differs", p.Name)
		}
	}
	if err := ReadWeights(bytes.NewReader(nil), 0, a); !errors.Is(err, ErrFormat) {
		t.Errorf("empty file: %v", err)
	}
	if _, err := ReadPretrained(bytes.NewReader(nil), 0, a, nil); !errors.Is(err, ErrFormat) {
		t.Errorf("empty file: %v", err)
	}
}

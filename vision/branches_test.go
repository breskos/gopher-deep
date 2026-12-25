package vision

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestUnitOfZeros(t *testing.T) {
	if v := unit(make([]float32, 3)); v[0] != 0 || v[1] != 0 || v[2] != 0 {
		t.Errorf("unit of zeros: %v", v)
	}
}

func TestMoreTokensThanTheModel(t *testing.T) {
	dir := newTiny("gelu").write(t, nil)
	path := filepath.Join(dir, "tokenizer.json")
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	extra := `"added_tokens":[{"content":"\u003cextra\u003e","id":500,"special":true},`
	b = []byte(strings.Replace(string(b), `"added_tokens":[`, extra, 1))
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir, Config{}); !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), "tokens in tokenizer.json") {
		t.Errorf("a tokenizer larger than the model: %v", err)
	}
}

func TestWeightsWithOtherDimensions(t *testing.T) {
	n := newTiny("gelu")
	name := "text_projection.weight"
	n.shapes[name] = []int{len(n.weights[name])}
	if _, err := Load(n.write(t, nil), Config{}); !errors.Is(err, ErrModel) {
		t.Errorf("a flat projection: %v", err)
	}
}

func TestClassifyWithABrokenTextTower(t *testing.T) {
	m, err := Load(newTiny("gelu").write(t, nil), Config{Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.textProject, _ = tensor.New(3, 3)
	if _, err := m.Classify(context.Background(), photo(1, 16, 16), []string{"a dog"}); err == nil {
		t.Error("no error")
	}
}

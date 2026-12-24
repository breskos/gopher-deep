package data

import (
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestWindows(t *testing.T) {
	series, err := tensor.FromRows([][]float64{{0, 10}, {1, 11}, {2, 12}, {3, 13}, {4, 14}, {5, 15}})
	if err != nil {
		t.Fatal(err)
	}
	set, err := Windows(series, 3, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{1, 0})
	if err != nil {
		t.Fatal(err)
	}
	if set.Len() != 2 || !slices.Equal(b.X.Shape(), []int{2, 3, 2}) || !slices.Equal(b.Y.Data(), []float32{15, 14}) ||
		!slices.Equal(b.X.Data(), []float32{1, 11, 2, 12, 3, 13, 0, 10, 1, 11, 2, 12}) {
		t.Errorf("%d samples, x %v %v, y %v", set.Len(), b.X.Shape(), b.X.Data(), b.Y.Data())
	}
	all, err := Windows(series, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, val, err := Cut(all, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	b, err = val.Batch([]int{0, 1})
	if err != nil || train.Len() != 3 || val.Len() != 2 || !slices.Equal(b.Y.Data(), []float32{4, 14, 5, 15}) {
		t.Errorf("%d and %d samples, y %v, %v", train.Len(), val.Len(), b.Y, err)
	}
	if _, err := set.Batch([]int{2}); !errors.Is(err, ErrData) {
		t.Errorf("sample outside: %v", err)
	}
	row, _ := tensor.New(3)
	for name, f := range map[string]func() error{
		"nil":       func() error { _, err := Windows(nil, 1, 1); return err },
		"one row":   func() error { _, err := Windows(row, 1, 1); return err },
		"too long":  func() error { _, err := Windows(series, 5, 2); return err },
		"no steps":  func() error { _, err := Windows(series, 0, 1); return err },
		"not ahead": func() error { _, err := Windows(series, 1, 0); return err },
		"column":    func() error { _, err := Windows(series, 1, 1, 2); return err },
		"cut":       func() error { _, _, err := Cut(all, 1); return err },
	} {
		if err := f(); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestVocabulary(t *testing.T) {
	v, err := NewVocabulary(Words, []string{"Der Hund bellt.", "der  Bär, der schläft"}, 5)
	if err != nil {
		t.Fatal(err)
	}
	// "der" is the most frequent one; the others follow in alphabetical order.
	if got := v.EncodeSpecial("Der HUND bellt, "); !slices.Equal(got, []int{2, UnknownToken, UnknownToken, 3}) {
		t.Errorf("tokens %v", got)
	}
	if v.Len() != 5 || v.Decode([]int{0, 2, 1, 3, 99}) != "der � , �" {
		t.Errorf("%d tokens, text %q", v.Len(), v.Decode([]int{0, 2, 1, 3, 99}))
	}
	c, err := NewVocabulary(Characters, []string{"grüße\n"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := c.Decode(c.EncodeSpecial("grüße\n")); got != "grüße\n" || c.Len() != 8 {
		t.Errorf("characters: %q, %d tokens", got, c.Len())
	}

	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var w Vocabulary
	if err := json.Unmarshal(b, &w); err != nil || !slices.Equal(w.EncodeSpecial("der , x"), []int{2, 3, 1}) {
		t.Errorf("read vocabulary: %v %v", w.EncodeSpecial("der , x"), err)
	}
	for _, s := range []string{`{"tokenizer":"words","tokens":["a","a"]}`, `{"tokenizer":"x"}`, `[]`} {
		if err := json.Unmarshal([]byte(s), new(Vocabulary)); err == nil {
			t.Errorf("%s was accepted", s)
		}
	}
	if _, err := json.Marshal(new(Vocabulary)); err == nil {
		t.Error("an empty vocabulary was written")
	}
	for _, max := range []int{-1, 1, 2} {
		if _, err := NewVocabulary(Words, nil, max); !errors.Is(err, ErrData) {
			t.Errorf("size %d: %v", max, err)
		}
	}
	if _, err := NewVocabulary("syllables", []string{"a"}, 0); !errors.Is(err, ErrData) {
		t.Errorf("unknown tokenizer: %v", err)
	}
}

func TestTexts(t *testing.T) {
	v, err := NewVocabulary(Characters, []string{"aaabbc"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	set, err := v.Texts([]string{"ab", "", "abca"}, []int{1, 0, 1}, 3)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{0, 1, 2})
	if err != nil || !slices.Equal(b.X.Data(), []float32{0, 2, 3, 0, 0, 0, 2, 3, 4}) || !slices.Equal(b.Classes, []int{1, 0, 1}) {
		t.Errorf("%v %v %v", b.X, b.Classes, err)
	}
	if x, err := v.Input("c", 2); err != nil || !slices.Equal(x.Data(), []float32{0, 4}) {
		t.Errorf("%v %v", x, err)
	}
	if _, err := v.Input("c", 0); err == nil {
		t.Error("an input without steps was accepted")
	}
	if _, err := v.Texts([]string{"a"}, nil, 3); !errors.Is(err, ErrData) {
		t.Errorf("no classes: %v", err)
	}
	if _, err := v.Texts([]string{"a"}, []int{0}, 0); err == nil {
		t.Error("texts without steps were accepted")
	}
}

func TestNextTokens(t *testing.T) {
	set, err := NextTokens([]int{5, 6, 7, 8, 9, 10}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{1, 0})
	if err != nil || set.Len() != 2 || !slices.Equal(b.X.Data(), []float32{8, 9, 5, 6}) || !slices.Equal(b.Classes, []int{9, 10, 6, 7}) {
		t.Errorf("%d samples, %v %v %v", set.Len(), b.X, b.Classes, err)
	}
	if _, err := set.Batch([]int{2}); !errors.Is(err, ErrData) {
		t.Errorf("sample outside: %v", err)
	}
	if _, err := NextTokens([]int{1, 2}, 2, 1); !errors.Is(err, ErrData) {
		t.Errorf("too few tokens: %v", err)
	}
}

package evaluation

import (
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

func TestErrorRates(t *testing.T) {
	for _, c := range []struct {
		got, want string
		edits     int
	}{{"kitten", "sitting", 3}, {"", "abc", 3}, {"abc", "", 3}, {"flaw", "lawn", 2}, {"same", "same", 0}} {
		if e := Edits([]rune(c.got), []rune(c.want)); e != c.edits {
			t.Errorf("%q and %q: %d, want %d", c.got, c.want, e, c.edits)
		}
	}
	if e, err := WordErrors([]string{"the cat sat", "a"}, []string{"the cat sat down", "b"}); err != nil || e != 0.4 {
		t.Errorf("%v %v", e, err)
	}
	if e, err := CharacterErrors([]string{"abx"}, []string{"abcd"}); err != nil || e != 0.5 {
		t.Errorf("%v %v", e, err)
	}
	if _, err := WordErrors(nil, []string{"a"}); err == nil {
		t.Error("missing texts")
	}
	if _, err := WordErrors([]string{"a"}, []string{""}); err == nil {
		t.Error("empty texts")
	}
	// Reads 1 1 2 with a pause between the first two; the text is 1 1.
	out, err := tensor.FromSlice([]float32{0, 9, 0, 9, 0, 0, 0, 9, 0, 0, 9, 0, 0, 0, 9}, 1, 5, 3)
	if err != nil {
		t.Fatal(err)
	}
	if e, err := TokenErrors.Value(out, data.Batch{Classes: []int{1, 1, -1}}); err != nil || e != 0.5 {
		t.Errorf("%v %v", e, err)
	}
	if _, err := TokenErrors.Value(nil, data.Batch{}); err == nil {
		t.Error("no outputs")
	}
}

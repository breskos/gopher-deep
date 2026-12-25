package gguf

import (
	"bytes"
	"errors"
	"testing"
)

// The second of three texts in a list is longer than the file.
func TestListThatBreaksOff(t *testing.T) {
	b := file(3, uint64(0), uint64(1), "a", 9, 8, uint64(3), "x", uint64(1<<40), make([]byte, 16))
	if _, err := Read(bytes.NewReader(b), int64(len(b))); !errors.Is(err, ErrCorrupt) {
		t.Errorf("%v", err)
	}
}

// Zeros have no largest value to scale by.
func TestEncodeZeros(t *testing.T) {
	for _, typ := range []Type{Q8_0, Q4_0} {
		b, err := Encode(typ, make([]float32, 32))
		if err != nil {
			t.Fatal(err)
		}
		y := make([]float32, 32)
		typ.Decode(y, b)
		for _, v := range y {
			if v != 0 {
				t.Fatalf("%v: %v", typ, y)
			}
		}
	}
}

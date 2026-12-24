package kernels

import (
	"errors"
	"testing"
)

func TestBlocksOnDevice(t *testing.T) {
	if (&Blocks{}).Words() != nil {
		t.Error("words of nothing")
	}
	b := NewBlocks(16, 32, 4, 4)
	fail := errors.New("no")
	if _, err := b.CopyOn(1, func() (any, error) { return nil, fail }); err != fail {
		t.Errorf("failed copy: %v", err)
	}
	made := 0
	for range 2 {
		v, err := b.CopyOn(1, func() (any, error) { made++; return made, nil })
		if err != nil || v != 1 {
			t.Errorf("%v, %v", v, err)
		}
	}
	if made != 1 {
		t.Errorf("made %d times", made)
	}
}

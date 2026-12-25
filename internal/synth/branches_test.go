package synth

import (
	"slices"
	"testing"
)

func TestNoSamples(t *testing.T) {
	if _, _, err := Scenes(0, 8, 1, 1); err == nil {
		t.Error("Scenes")
	}
	if _, _, err := Friedman1(0, 1); err == nil {
		t.Error("Friedman1")
	}
	if _, _, _, err := Volumes(0, 8, 1); err == nil {
		t.Error("Volumes")
	}
	if _, _, err := Movements(1, 0, 8, 1); err == nil {
		t.Error("Movements")
	}
}

// A word longer than the recording is cut.
func TestShortRecording(t *testing.T) {
	x := make([]float64, 100)
	speak(x, wordPhones[0], Rand(1))
	loud := false
	for _, v := range x {
		loud = loud || v != 0
	}
	if !loud {
		t.Error("nothing was said")
	}
}

// The other generators give what they promise; the packages that train on them
// check that they can be learned.
func TestGenerators(t *testing.T) {
	x, shapes, err := Scenes(3, 32, 3, 1)
	if err != nil || x.Dim(0) != 3 || len(shapes) != 3 {
		t.Fatalf("scenes %v, %v", x, err)
	}
	for _, list := range shapes {
		if len(list) < 1 || len(list) > 3 {
			t.Errorf("%d shapes", len(list))
		}
	}
	v, kinds, parts, err := Volumes(12, 8, 1)
	if err != nil || v.Len() != 12*8*8*8 || len(kinds) != 12 || !slices.Contains(kinds, 0) || !slices.Contains(kinds, 1) || !slices.Contains(kinds, 2) || len(parts) != v.Len() {
		t.Fatalf("volumes %v, %d kinds, %d parts, %v", v, len(kinds), len(parts), err)
	}
	m, moves, err := Movements(4, 3, 8, 1)
	if err != nil || m.Len() != 4*3*8*8 || len(moves) != 4 {
		t.Fatalf("movements %v, %v", m, err)
	}
	for _, mol := range Molecules(6, 1) {
		if len(mol.Bonds) != len(mol.Kinds) || len(mol.Atoms) < 2 {
			t.Errorf("molecule %+v", mol)
		}
	}
	people, links, group := Community(20, 2, 3, 1)
	if len(people) != 20 || len(group) != 20 || len(links) == 0 || len(people[0]) != 3 {
		t.Errorf("community of %d with %d links", len(people), len(links))
	}
	people, links = Friends(20, 1)
	if len(people) != 20 || len(links) == 0 {
		t.Errorf("friends: %d with %d links", len(people), len(links))
	}
	clips, texts := Sentences(2, KnownWords, 1)
	if len(clips) != 2 || len(texts) != 2 || len(clips[0]) != 4*WordRate || texts[0] == "" {
		t.Errorf("%d sentences: %q", len(clips), texts)
	}
}

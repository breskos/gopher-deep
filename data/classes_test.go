package data

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

type plain struct{ Dataset } // hides the classes

func TestClassTools(t *testing.T) {
	x, err := tensor.New(6, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i)
	}
	set, err := Classification(x, []int{0, 0, 0, 0, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []Dataset{set, plain{set}, Apply(set, nil)} {
		w, err := ClassWeights(s, 3)
		if err != nil {
			t.Fatal(err)
		}
		if w[0] != 0.75 || w[1] != 1.5 || w[2] != 0 {
			t.Errorf("weights %v", w)
		}
		b, err := Balance(s, rand.New(rand.NewPCG(1, 1)))
		if err != nil {
			t.Fatal(err)
		}
		classes, err := SampleClasses(b)
		if err != nil || b.Len() != 8 {
			t.Fatalf("%d samples, %v", b.Len(), err)
		}
		n, _ := count(classes, 2)
		if n[0] != 4 || n[1] != 4 {
			t.Errorf("balanced classes %v", n)
		}
	}
	values, _ := Regression(x, x)
	if _, err := SampleClasses(plain{values}); err == nil {
		t.Error("values as targets: no error")
	}
	if _, err := ClassWeights(set, 1); err == nil {
		t.Error("too few classes: no error")
	}
	if _, err := Balance(nil, nil); err == nil {
		t.Error("no data: no error")
	}
}

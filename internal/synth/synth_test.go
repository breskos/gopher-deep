package synth

import (
	"math"
	"reflect"
	"slices"
	"testing"
)

// The examples and guides promise that every data set is the same each time, has
// all classes and contains only finite values.
func TestDataSets(t *testing.T) {
	finite := func(name string, v []float32) {
		for _, x := range v {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatalf("%s: value %v", name, x)
			}
		}
	}

	digits, err := Digits(50, 3)
	if err != nil || digits.Len() != 50 {
		t.Fatal(digits, err)
	}
	one, err := digits.Batch([]int{0, 7, 49})
	if err != nil || !slices.Equal(one.X.Shape(), []int{3, 1, DigitSize, DigitSize}) {
		t.Fatal(one, err)
	}
	finite("digits", one.X.Data())
	again, _ := Digits(50, 3)
	if two, err := again.Batch([]int{0, 7, 49}); err != nil || !reflect.DeepEqual(one, two) {
		t.Error("digits differ", err)
	}

	demand, err := Demand(500, 1)
	if err != nil || demand.Dim(0) != 500 {
		t.Fatal(demand, err)
	}
	finite("demand", demand.Data())
	if other, _ := Demand(500, 2); slices.Equal(other.Data(), demand.Data()) {
		t.Error("the seed changes nothing")
	}

	texts, classes := Reviews(200, 1)
	if len(texts) != 200 || len(classes) != 200 || !slices.Contains(classes, 0) || !slices.Contains(classes, 1) || slices.Contains(texts, "") {
		t.Errorf("%d reviews", len(texts))
	}

	clips, words := Words(30, 1)
	if len(clips) != 30 || slices.Min(words) != 0 || slices.Max(words) != len(WordNames)-1 {
		t.Errorf("%d clips of %v", len(clips), words)
	}
	for _, c := range clips {
		finite("words", c)
		if slices.Max(c) > 1 || slices.Min(c) < -1 || slices.Max(c) < 0.01 {
			t.Errorf("a clip from %v to %v", slices.Min(c), slices.Max(c))
		}
	}
	if same, _ := Words(30, 1); !reflect.DeepEqual(same, clips) {
		t.Error("words differ")
	}
}

func TestErrors(t *testing.T) {
	if _, err := Digits(-1, 1); err == nil {
		t.Error("Digits: no error")
	}
	if _, err := Demand(-1, 1); err == nil {
		t.Error("Demand: no error")
	}
	if _, err := SpiralSet(-3, 3, 1); err == nil {
		t.Error("SpiralSet: no error")
	}
	if _, _, err := Friedman1(-1, 1); err == nil {
		t.Error("Friedman1: no error")
	}
}

func TestDescribe(t *testing.T) {
	at := func(kind, color int, x, y float64) Shape {
		s := Shape{}
		s.Kind, s.Color, s.X, s.Y, s.Width, s.Height = kind, color, x, y, 2, 2
		return s
	}
	a, b := "a "+ColorNames[0]+" "+ShapeNames[0], "a "+ColorNames[1]+" "+ShapeNames[1]
	for _, c := range []struct {
		scene []Shape
		want  string
	}{
		{nil, "nothing"},
		{[]Shape{at(0, 0, 1, 1)}, a},
		{[]Shape{at(0, 0, 1, 1), at(1, 1, 9, 2)}, a + " left of " + b},
		{[]Shape{at(0, 0, 9, 1), at(1, 1, 1, 2)}, b + " left of " + a},
		{[]Shape{at(0, 0, 1, 1), at(1, 1, 2, 9)}, a + " above " + b},
	} {
		if got := Describe(c.scene); got != c.want {
			t.Errorf("%q, want %q", got, c.want)
		}
	}
}

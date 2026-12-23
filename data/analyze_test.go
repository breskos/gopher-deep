package data

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestAnalyze(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 3))
	x := ramp(t, 200, 3)
	classes := make([]int, 200)
	for i := range 200 {
		row := x.Data()[i*3 : (i+1)*3]
		row[0], row[1], row[2] = float32(r.NormFloat64()), float32(5000*r.NormFloat64()), 7
		if i < 5 {
			classes[i] = 1
		}
	}
	copy(x.Data()[3*150:3*151], x.Data()[3*10:3*11]) // a copy with the same class
	copy(x.Data()[3*160:3*161], x.Data()[0:3])       // and one with another
	x.Data()[3*50] = 100                             // an outlier
	x.Data()[3*70+1] = float32(math.NaN())
	set, err := Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	a, err := Analyze(set)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.Classes, []int{195, 5}) || len(a.Duplicates) != 2 || !slices.Equal(a.Duplicates[0], []int{0, 160}) || !slices.Equal(a.Duplicates[1], []int{10, 150}) {
		t.Errorf("classes %v, duplicates %v", a.Classes, a.Duplicates)
	}
	if len(a.Conflicts) != 1 || a.Conflicts[0][0] != 0 || !slices.Equal(a.Outliers, []int{50, 70}) {
		t.Errorf("conflicts %v, outliers %v", a.Conflicts, a.Outliers)
	}
	if c := a.Columns; c[0].Outliers != 1 || c[0].High != 100 || c[1].Invalid != 1 || c[2].Deviation != 0 || c[2].Mean != 7 {
		t.Errorf("columns %+v", c)
	}
	all := strings.Join(a.Findings(), "\n")
	for _, want := range []string{"1 values are NaN", "1 of 3 columns always", "different or large scales", "1 values are more than 6", "2 samples are copies", "1 groups of equal", "Class 1 has only 5"} {
		if !strings.Contains(all, want) {
			t.Errorf("no finding %q in\n%s", want, all)
		}
	}
	var b bytes.Buffer
	if err := a.WriteSummary(&b, []string{"good", "bad"}); err != nil || !strings.Contains(b.String(), "bad    5        2.5 %") {
		t.Errorf("summary %v:\n%s", err, b.String())
	}
}

func TestAnalyzeCleanData(t *testing.T) {
	r := rand.New(rand.NewPCG(4, 4))
	x := ramp(t, 100, 3, 4, 4)
	for i := range x.Data() {
		x.Data()[i] = float32(r.NormFloat64())
	}
	set, _ := Regression(x, ramp(t, 100, 1))
	a, err := Analyze(set)
	if err != nil || len(a.Columns) != 3 || a.Classes != nil || len(a.Findings()) != 0 {
		t.Errorf("%+v %v", a, err)
	}
	if _, err := Analyze(nil); !errors.Is(err, ErrData) {
		t.Errorf("nil: %v", err)
	}
	if _, err := Analyze(Func(0, nil)); !errors.Is(err, ErrData) {
		t.Errorf("empty: %v", err)
	}
}

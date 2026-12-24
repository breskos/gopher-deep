package data

import (
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func ramp(t *testing.T, shape ...int) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i)
	}
	return x
}

func rng() *rand.Rand { return rand.New(rand.NewPCG(1, 2)) }

func TestGeometry(t *testing.T) {
	x := ramp(t, 2, 5, 4)
	want := slices.Clone(x.Data())
	Rotate(0)(rng(), x)
	Crop(1)(rng(), x)
	Light(0)(rng(), x)
	Color(0)(rng(), x)
	for i, v := range x.Data() {
		if math.Abs(float64(v-want[i])) > 1e-4 {
			t.Fatalf("changes of size zero turn %v into %v", want, x.Data())
		}
	}
	// A quarter turn, in the direction that sample implements.
	y := ramp(t, 1, 3, 3)
	sample(y, func(r, c float64) (float64, float64) { return 2 - c, r })
	if !slices.Equal(y.Data(), []float32{6, 3, 0, 7, 4, 1, 8, 5, 2}) {
		t.Errorf("quarter turn: %v", y.Data())
	}
	// Half a pixel to the right, with zeros beyond the border.
	z := ramp(t, 1, 1, 3)
	sample(z, func(r, c float64) (float64, float64) { return r, c + 0.5 })
	if !slices.Equal(z.Data(), []float32{0.5, 1.5, 1}) {
		t.Errorf("half a pixel: %v", z.Data())
	}
}

func TestAugmentationKeepsTheRange(t *testing.T) {
	r := rng()
	for name, f := range map[string]Transform{"rotate": Rotate(40), "crop": Crop(0.5), "light": Light(0.3), "color": Color(0.3)} {
		x := ramp(t, 3, 8, 8)
		before := slices.Clone(x.Data())
		f(r, x)
		if slices.Equal(x.Data(), before) {
			t.Errorf("%s changes nothing", name)
		}
		if name == "crop" && (slices.Min(x.Data()) < 0 || slices.Max(x.Data()) > 191 || x.Data()[0] == 0) {
			t.Errorf("crop: values from %v to %v", slices.Min(x.Data()), slices.Max(x.Data()))
		}
	}
	row := ramp(t, 4)
	Color(0.5)(r, row)
	if row.Data()[3] != 3 {
		t.Error("Color changed a row")
	}
}

func TestMix(t *testing.T) {
	x, _ := tensor.New(40, 1, 8, 8)
	classes := make([]int, 40)
	for i := range x.Data() { // the pixels of a sample are its class
		classes[i/64] = i / 64 % 2
		x.Data()[i] = float32(classes[i/64])
	}
	set, err := Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func(Dataset, int, float64, *rand.Rand) (Dataset, error){"MixUp": MixUp, "CutMix": CutMix} {
		m, err := f(set, 2, 1, rng())
		if err != nil {
			t.Fatal(err)
		}
		b, err := m.Batch([]int{0, 1, 2, 3, 4, 5, 6, 7})
		if err != nil {
			t.Fatal(err)
		}
		mixed := 0
		for i := range 8 {
			var mean float64
			for _, v := range b.X.Data()[i*64 : (i+1)*64] {
				mean += float64(v) / 64
			}
			p0, p1 := b.Y.Data()[2*i], b.Y.Data()[2*i+1]
			if math.Abs(float64(p1)-mean) > 1e-5 || math.Abs(float64(p0+p1-1)) > 1e-5 {
				t.Errorf("%s: sample %d has the mean %v and targets %v %v", name, i, mean, p0, p1)
			}
			if p0 > 0 && p1 > 0 {
				mixed++
			}
		}
		if mixed == 0 {
			t.Errorf("%s mixes nothing", name)
		}
		if c, err := SampleClasses(m); err != nil || !slices.Equal(c, classes) {
			t.Errorf("%s: classes %v %v", name, c, err)
		}
		if _, err := f(nil, 2, 1, nil); !errors.Is(err, ErrData) {
			t.Errorf("%s without data: %v", name, err)
		}
		if _, err := f(set, 2, 0, nil); !errors.Is(err, ErrData) {
			t.Errorf("%s with alpha 0: %v", name, err)
		}
		if few, _ := f(set, 1, 1, nil); few != nil {
			if _, err := few.Batch([]int{1}); !errors.Is(err, ErrData) {
				t.Errorf("%s with too few classes: %v", name, err)
			}
		}
	}
	values, _ := Regression(ramp(t, 3, 2), ramp(t, 3, 1))
	m, _ := MixUp(values, 2, 1, nil)
	if _, err := m.Batch([]int{0}); !errors.Is(err, ErrData) {
		t.Errorf("mixing without classes: %v", err)
	}
	rows, _ := Classification(ramp(t, 3, 2), []int{0, 1, 0})
	m, _ = CutMix(rows, 2, 1, nil)
	if _, err := m.Batch([]int{0}); !errors.Is(err, ErrData) {
		t.Errorf("CutMix of rows: %v", err)
	}
}

// Beta(a, a) has the mean 1/2 and the variance 1/(4(2a+1)).
func TestBeta(t *testing.T) {
	r := rng()
	for _, a := range []float64{0.2, 1, 3} {
		const n = 50000
		var sum, squares float64
		for range n {
			v := beta(r, a)
			sum, squares = sum+v, squares+(v-0.5)*(v-0.5)
		}
		if want := 1 / (4 * (2*a + 1)); math.Abs(sum/n-0.5) > 0.01 || math.Abs(squares/n-want) > 0.05*want {
			t.Errorf("alpha %v: mean %.4f, variance %.4f, want %.4f", a, sum/n, squares/n, want)
		}
	}
}

func TestParallelAndFunc(t *testing.T) {
	x := ramp(t, 20, 3)
	read := func(i int) (Sample, error) {
		if i == 19 {
			return Sample{}, os.ErrClosed
		}
		row, err := x.Row(i)
		return Sample{X: row, Class: i % 4}, err
	}
	set := Func(20, read)
	indices := []int{7, 3, 11, 0, 5}
	want, err := set.Batch(indices)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(want.Classes, []int{3, 3, 3, 0, 1}) || want.X.Data()[0] != 21 {
		t.Errorf("%v %v", want.X.Data(), want.Classes)
	}
	for _, workers := range []int{0, 1, 2, 9} {
		got, err := Parallel(set, workers).Batch(indices)
		if err != nil || !slices.Equal(got.X.Data(), want.X.Data()) || !slices.Equal(got.X.Shape(), want.X.Shape()) || !slices.Equal(got.Classes, want.Classes) {
			t.Errorf("%d workers: %v %v", workers, got, err)
		}
	}
	if _, err := Parallel(set, 3).Batch([]int{0, 1, 19}); !errors.Is(err, os.ErrClosed) {
		t.Errorf("error of the function: %v", err)
	}
	if _, err := set.Batch([]int{20}); !errors.Is(err, ErrData) {
		t.Errorf("index: %v", err)
	}
	uneven := Func(2, func(i int) (Sample, error) { return Sample{X: ramp(t, i+1), Y: []float32{1, 2}}, nil })
	if _, err := uneven.Batch([]int{0, 1}); !errors.Is(err, ErrData) {
		t.Errorf("shapes: %v", err)
	}
	if _, err := Parallel(uneven, 2).Batch([]int{0, 1}); !errors.Is(err, ErrData) {
		t.Errorf("shapes in parallel: %v", err)
	}
	if b, err := Parallel(uneven, 2).Batch([]int{1, 1}); err != nil || !slices.Equal(b.Y.Shape(), []int{2, 2}) || b.Classes != nil {
		t.Errorf("values: %v %v", b, err)
	}
	if c, err := SampleClasses(Parallel(Func(4, read), 2)); err != nil || !slices.Equal(c, []int{0, 1, 2, 3}) {
		t.Errorf("classes: %v %v", c, err)
	}
}

func TestJoin(t *testing.T) {
	a, _ := Classification(ramp(t, 3, 1, 2, 2), []int{2, 0, 1})
	b, _ := Regression(ramp(t, 3, 2), ramp(t, 3, 1))
	set, err := Join(a, b)
	if err != nil {
		t.Fatal(err)
	}
	batch, err := set.Batch([]int{2, 0})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{8, 9, 10, 11, 4, 5, 0, 1, 2, 3, 0, 1}; !slices.Equal(batch.X.Data(), want) || !slices.Equal(batch.Classes, []int{1, 2}) || batch.Y != nil {
		t.Errorf("%v %v", batch.X.Data(), batch.Classes)
	}
	if c, err := SampleClasses(set); err != nil || !slices.Equal(c, []int{2, 0, 1}) {
		t.Errorf("classes: %v %v", c, err)
	}
	short, _ := Regression(ramp(t, 2, 2), ramp(t, 2, 1))
	for _, sets := range [][]Dataset{{}, {a, nil}, {a, short}} {
		if _, err := Join(sets...); !errors.Is(err, ErrData) {
			t.Errorf("%v: %v", sets, err)
		}
	}
	if _, err := set.Batch([]int{3}); !errors.Is(err, ErrData) {
		t.Errorf("index: %v", err)
	}
}

func TestMoments(t *testing.T) {
	x, _ := tensor.FromSlice([]float32{1, 5, 3, 5, 5, 5, 7, 5}, 4, 2)
	rows, _ := Regression(x, ramp(t, 4, 1))
	mean, deviation, err := Moments(rows)
	if err != nil || !slices.Equal(mean, []float32{4, 5}) || math.Abs(float64(deviation[0])-math.Sqrt(5)) > 1e-6 || deviation[1] != 1 {
		t.Errorf("%v %v %v", mean, deviation, err)
	}
	images, _ := Regression(ramp(t, 100, 3, 2, 2), ramp(t, 100, 1))
	if mean, _, err = Moments(images); err != nil || len(mean) != 3 || math.Abs(float64(mean[1]-mean[0])-4) > 1e-3 {
		t.Errorf("images: %v %v", mean, err)
	}
	if _, _, err := Moments(nil); !errors.Is(err, ErrData) {
		t.Errorf("nil: %v", err)
	}
	if _, _, err := Moments(Func(0, nil)); !errors.Is(err, ErrData) {
		t.Errorf("empty: %v", err)
	}
	if _, _, err := Moments(Func(65, func(i int) (Sample, error) { return Sample{X: ramp(t, 1+i/64)}, nil })); !errors.Is(err, ErrData) {
		t.Errorf("shapes: %v", err)
	}
}

func TestReconstruction(t *testing.T) {
	set, _ := Classification(ramp(t, 3, 2), []int{0, 1, 0})
	b, err := Apply(Reconstruction(set), rng(), Noise(1)).Batch([]int{1})
	if err != nil || !slices.Equal(b.Y.Data(), []float32{2, 3}) || slices.Equal(b.X.Data(), b.Y.Data()) || b.Classes != nil {
		t.Errorf("%v %v %v", b.X, b.Y, err)
	}
}

func TestViews(t *testing.T) {
	set, _ := Classification(ramp(t, 3, 2), []int{0, 1, 0})
	v, err := Views(set, 3, rng(), Noise(1))
	if err != nil {
		t.Fatal(err)
	}
	b, err := v.Batch([]int{2, 0})
	if err != nil || !slices.Equal(b.X.Shape(), []int{2, 3, 2}) || b.Classes != nil || v.Len() != 3 {
		t.Fatalf("%v %v", b.X, err)
	}
	if x := b.X.Data(); slices.Equal(x[:2], x[2:4]) {
		t.Error("both views are the same")
	}
	plain, _ := Views(set, 2, nil)
	if b, err := plain.Batch([]int{1}); err != nil || !slices.Equal(b.X.Data(), []float32{2, 3, 2, 3}) {
		t.Errorf("%v %v", b.X, err)
	}
	if _, err := plain.Batch([]int{9}); err == nil {
		t.Error("unknown sample")
	}
	if _, err := Views(nil, 2, nil); err == nil {
		t.Error("nil")
	}
	if _, err := Views(set, 1, nil); err == nil {
		t.Error("one view")
	}
}

func TestUnlabeled(t *testing.T) {
	if _, err := Unlabeled(nil); err == nil {
		t.Error("nil")
	}
	set, err := Unlabeled(ramp(t, 3, 2))
	if err != nil {
		t.Fatal(err)
	}
	if set, err = InMemory(set); err != nil {
		t.Fatal(err)
	}
	if b, err := set.Batch([]int{1}); err != nil || b.Classes != nil || b.Y != nil || b.X.Dim(0) != 1 {
		t.Errorf("%v %v", b, err)
	}
	size := ImageSize{Width: 4, Height: 4}
	if _, err := ImageFiles(nil, size); err == nil {
		t.Error("no files")
	}
	if _, err := ImageFiles([]string{"a"}, ImageSize{}); err == nil {
		t.Error("no size")
	}
	files, err := ImageFiles([]string{"missing.png"}, size)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := files.Batch([]int{0}); err == nil {
		t.Error("missing file")
	}
}

func TestWithTokens(t *testing.T) {
	set, err := Unlabeled(ramp(t, 3, 2))
	if err != nil {
		t.Fatal(err)
	}
	s, err := WithTokens(set, [][]int{{3}, {1, 2}, nil})
	if err != nil {
		t.Fatal(err)
	}
	if b, err := s.Batch([]int{1, 0, 2}); err != nil || !slices.Equal(b.Classes, []int{1, 2, 3, -1, -1, -1}) {
		t.Errorf("%v %v", b.Classes, err)
	}
	if _, err := s.Batch([]int{7}); err == nil {
		t.Error("unknown sample")
	}
	if _, err := WithTokens(nil, nil); err == nil {
		t.Error("nil")
	}
	if _, err := WithTokens(set, [][]int{{1}}); err == nil {
		t.Error("missing texts")
	}
	if _, err := WithTokens(set, [][]int{{1}, {0}, {1}}); err == nil {
		t.Error("token 0")
	}
}

func writeFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "file.csv")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCSV(t *testing.T) {
	path := writeFile(t, "\uFEFFsize,note,kind,price\r\n1.5,\"a, \"\"b\"\"\nc\",flat, 10\r\n2,x,house,20\r\n\r\n-3e1,,flat,30")
	c, err := OpenCSV(path, CSVConfig{Inputs: []string{"price", "size"}, Class: "kind"})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	b, err := Parallel(c, 2).Batch([]int{2, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{30, -30, 10, 1.5, 20, 2}; !slices.Equal(b.X.Data(), want) || !slices.Equal(b.Classes, []int{0, 0, 1}) {
		t.Errorf("%v %v", b.X.Data(), b.Classes)
	}
	if !slices.Equal(c.Labels(), []string{"flat", "house"}) || !slices.Equal(c.Columns(), []string{"price", "size"}) || c.Len() != 3 {
		t.Errorf("%v %v %d", c.Labels(), c.Columns(), c.Len())
	}
	if classes, err := SampleClasses(c); err != nil || !slices.Equal(classes, []int{0, 1, 0}) {
		t.Errorf("classes %v %v", classes, err)
	}
	if _, err := c.Batch([]int{3}); !errors.Is(err, ErrData) {
		t.Errorf("index: %v", err)
	}

	r, err := OpenCSV(writeFile(t, "a;b;y\n1;2;3\n4;5;6\n"), CSVConfig{Targets: []string{"y"}, Comma: ';'})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Close() }()
	all, err := InMemory(r)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := all.Batch([]int{1}); err != nil || !slices.Equal(b.X.Data(), []float32{4, 5}) || b.Y.Data()[0] != 6 {
		t.Errorf("%v %v", b, err)
	}
	if _, err := SampleClasses(r); !errors.Is(err, ErrData) {
		t.Errorf("classes of a regression: %v", err)
	}
}

func TestCSVErrors(t *testing.T) {
	y := CSVConfig{Targets: []string{"y"}}
	for name, c := range map[string]struct {
		file string
		cfg  CSVConfig
		want string
	}{
		"empty":     {"", y, "names of the columns"},
		"no rows":   {"a,y\n", y, "no rows"},
		"text":      {"a,y\n1,2\nx,3\n", y, "line 3"},
		"missing":   {"a,y\n1,\n", y, "not a number"},
		"NaN":       {"a,y\nNaN,1\n", y, "not a number"},
		"short row": {"a,y\n1\n", y, "wrong number of fields"},
		"column":    {"a,b\n1,2\n", y, `no column "y"`},
		"input":     {"a,y\n1,2\n", CSVConfig{Targets: []string{"y"}, Inputs: []string{"z"}}, `no column "z"`},
		"class":     {"a,y\n1,2\n", CSVConfig{Class: "z"}, `no column "z"`},
		"no target": {"a,y\n1,2\n", CSVConfig{}, "either Class or Targets"},
		"no input":  {"y\n1\n", y, "no input columns"},
	} {
		if _, err := OpenCSV(writeFile(t, c.file), c.cfg); !errors.Is(err, ErrData) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", name, err, c.want)
		}
	}
	if _, err := OpenCSV("missing.csv", y); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
}

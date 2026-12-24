package objects

import (
	"bytes"
	"context"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func scenes(t *testing.T, n, size int, seed uint64) *Set {
	t.Helper()
	x, all, err := synth.Scenes(n, size, 4, seed)
	if err != nil {
		t.Fatal(err)
	}
	boxes := make([][]Box, n)
	for i, scene := range all {
		for _, s := range scene {
			boxes[i] = append(boxes[i], Box{s.X, s.Y, s.Width, s.Height, s.Kind})
		}
	}
	images, err := data.Unlabeled(x)
	if err != nil {
		t.Fatal(err)
	}
	set, err := NewSet(images, boxes, len(synth.ShapeNames))
	if err != nil {
		t.Fatal(err)
	}
	return set
}

// byColor is the simple method: neighboring pixels that differ clearly from the
// mean color are a thing, and the share of its box that they fill tells what it
// is.
func byColor(x *tensor.Tensor) (found []Object) {
	h, w := x.Dim(1), x.Dim(2)
	var mean [3]float64
	for i, v := range x.Data() {
		mean[i/(h*w)] += float64(v) / float64(h*w)
	}
	apart := make([]bool, h*w)
	for i := range apart {
		var d float64
		for c, m := range mean {
			d += math.Abs(float64(x.Data()[c*h*w+i]) - m)
		}
		apart[i] = d > 0.6
	}
	for i := range apart {
		if !apart[i] {
			continue
		}
		x0, x1, y0, y1, count := w, 0, h, 0, 0
		for next := []int{i}; len(next) > 0; {
			p := next[len(next)-1]
			next = next[:len(next)-1]
			if !apart[p] {
				continue
			}
			apart[p] = false
			count++
			px, py := p%w, p/w
			x0, x1, y0, y1 = min(x0, px), max(x1, px+1), min(y0, py), max(y1, py+1)
			if px > 0 {
				next = append(next, p-1)
			}
			if px < w-1 {
				next = append(next, p+1)
			}
			if py > 0 {
				next = append(next, p-w)
			}
			if py < h-1 {
				next = append(next, p+w)
			}
		}
		if count < 30 {
			continue
		}
		class, share := 0, float64(count)/float64((x1-x0)*(y1-y0))
		if share > 0.89 {
			class = 1
		} else if share < 0.65 {
			class = 2
		}
		found = append(found, Object{Box{float64(x0) / float64(w), float64(y0) / float64(h), float64(x1-x0) / float64(w), float64(y1-y0) / float64(h), class}, 0.5})
	}
	return found
}

func TestFindsShapes(t *testing.T) {
	train, test := scenes(t, 1500, 64, 1), scenes(t, 200, 64, 2)
	rng := synth.Rand(3)
	varied, err := train.Vary(rng, Changes{Flip: true, Zoom: 1.2})
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{3, 64, 64}, Layers: Detector(3, 8), Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	const epochs = 12
	history, err := nn.Fit(context.Background(), n, varied, test, nn.FitConfig{
		Epochs: epochs, BatchSize: 16, LearningRate: 0.004, Loss: Loss, Rand: rng, Schedule: nn.CosineDecay(epochs), Metrics: []nn.Metric{AP50},
	})
	if err != nil {
		t.Fatal(err)
	}
	e, err := Evaluate(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	found := make([][]Object, test.Len())
	for i := range found {
		b, err := test.Batch([]int{i})
		if err != nil {
			t.Fatal(err)
		}
		x, err := b.X.Row(0)
		if err != nil {
			t.Fatal(err)
		}
		found[i] = byColor(x)
	}
	simple, err := Compare(found, test.boxes, 3)
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := e.WriteSummary(&b, synth.ShapeNames[:2]); err != nil || !strings.Contains(b.String(), "square") {
		t.Errorf("%v", err)
	}
	t.Logf("AP50 %.3f, AP %.3f in %v; simple method %.3f, %.3f\n%s", e.AP50(), e.AP(), history.Epochs[0].Duration, simple.AP50(), simple.AP(), &b)
	if e.AP50() < 0.85 || e.AP50() < simple.AP50()+0.15 {
		t.Error("the network finds too little")
	}
	if last := history.Epochs[len(history.Epochs)-1]; math.Abs(last.Metrics["AP50"]-e.AP50()) > 0.03 {
		t.Errorf("the metric %v differs from the evaluation", last.Metrics)
	}
}

// What the set draws must lead back to the same boxes, also after changes.
func TestBoxesReturn(t *testing.T) {
	set := scenes(t, 60, 64, 4)
	varied, err := set.Vary(synth.Rand(1), Changes{Flip: true, Zoom: 1.5})
	if err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]*Set{"plain": set, "varied": varied} {
		missing, things := 0, 0
		for i := range s.Len() {
			b, err := s.Batch([]int{i})
			if err != nil {
				t.Fatal(err)
			}
			width := b.Y.Dim(3)
			raw := b.Y.Clone()
			for k, v := range raw.Data() {
				if k%width < width-4 {
					raw.Data()[k] = float32(math.Log(max(float64(v), 1e-9)/max(1-float64(v), 1e-3))) + rare
				}
			}
			found, err := Decode(raw.Data(), raw.Shape()[1:], 0.995)
			if err != nil {
				t.Fatal(err)
			}
			if name == "varied" {
				if len(found) > len(s.Boxes(i)) {
					t.Errorf("image %d: %v from %v", i, found, s.Boxes(i))
				}
				continue
			}
			for _, w := range s.Boxes(i) {
				things++
				ok := false
				for _, f := range found {
					ok = ok || f.Class == w.Class && f.Overlap(w) > 0.999
				}
				if !ok {
					missing++
				}
			}
		}
		if missing > things/50 {
			t.Errorf("%s: %d of %d boxes are lost", name, missing, things)
		}
	}
	// A white square on black shows where the box must be.
	x, _ := tensor.New(1, 1, 32, 32)
	for i := range x.Data() {
		if r, c := i/32, i%32; r >= 8 && r < 16 && c >= 4 && c < 16 {
			x.Data()[i] = 1
		}
	}
	images, _ := data.Unlabeled(x)
	one, err := NewSet(images, [][]Box{{{0.125, 0.25, 0.375, 0.25, 0}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if one, err = one.Vary(nil, Changes{Flip: true, Zoom: 1.4}); err != nil {
		t.Fatal(err)
	}
	for range 50 {
		b, err := one.Batch([]int{0})
		if err != nil {
			t.Fatal(err)
		}
		x0, x1, y0, y1 := 32, 0, 32, 0
		for i, v := range b.X.Data() {
			if r, c := i/32, i%32; v > 0.55 {
				x0, x1, y0, y1 = min(x0, c), max(x1, c+1), min(y0, r), max(y1, r+1)
			}
		}
		seen := Box{float64(x0) / 32, float64(y0) / 32, float64(x1-x0) / 32, float64(y1-y0) / 32, 0}
		raw := b.Y.Clone()
		for i, v := range raw.Data() {
			if i%5 == 0 && v == 1 {
				raw.Data()[i] = 20
			}
		}
		found, err := Decode(raw.Data(), []int{8, 8, 5}, 0.9)
		if err != nil || len(found) != 1 || found[0].Overlap(seen) < 0.75 {
			t.Errorf("found %v, the square is at %v, %v", found, seen, err)
		}
	}
}

func TestLossGradient(t *testing.T) {
	set := scenes(t, 2, 16, 5)
	b, err := set.Batch([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	rng := synth.Rand(1)
	x := b.Y.Clone()
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	p := &grad.Param{Name: "x", Value: x}
	loss := func() float64 {
		t := grad.NewTape()
		return Loss(t, t.Param(p), b).Item()
	}
	tape := grad.NewTape()
	if err := tape.Backward(Loss(tape, tape.Param(p), b)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < x.Len(); i += 3 {
		old := x.Data()[i]
		x.Data()[i] = old + 0.01
		up := loss()
		x.Data()[i] = old - 0.01
		down := loss()
		x.Data()[i] = old
		if want := (up - down) / 0.02; math.Abs(want-float64(p.Grad.Data()[i])) > 0.005*max(1, math.Abs(want)) {
			t.Fatalf("value %d: gradient %v, want %v", i, p.Grad.Data()[i], want)
		}
	}
	b.Y = nil
	bad := grad.NewTape()
	if Loss(bad, bad.Const(x), b); bad.Err() == nil {
		t.Error("no targets: no error")
	}
	if Loss(bad, bad.Const(x), b); bad.Err() == nil {
		t.Error("the error is gone")
	}
}

func TestCompare(t *testing.T) {
	a, b := Box{0.1, 0.1, 0.2, 0.2, 0}, Box{0.5, 0.5, 0.2, 0.2, 0}
	if o := a.Overlap(b); o != 0 {
		t.Error(o)
	}
	if o := a.Overlap(Box{0.2, 0.1, 0.2, 0.2, 0}); math.Abs(o-1.0/3) > 1e-9 {
		t.Error(o)
	}
	// Right, wrong, right: precision 1, 1/2, 2/3.
	e, err := Compare([][]Object{{{a, 0.9}, {Box{0.8, 0, 0.1, 0.1, 0}, 0.8}, {b, 0.2}}}, [][]Box{{a, b}}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if want := (51 + 50*2.0/3) / 101; math.Abs(e.AP50()-want) > 1e-9 || math.Abs(e.AP()-want) > 1e-9 {
		t.Errorf("%v, want %v", e, want)
	}
	if c := e.Classes[0]; c.Precision != 0.5 || c.Recall != 0.5 || e.Found != 2 || e.Things != 2 {
		t.Errorf("%+v", e)
	}
	// Finding the same thing twice is a mistake.
	e, _ = Compare([][]Object{{{a, 0.9}, {a, 0.8}}}, [][]Box{{a}}, 1)
	if e.Classes[0].Precision != 0.5 || e.AP50() != 1 {
		t.Errorf("%+v", e)
	}
	for _, c := range []struct {
		found [][]Object
		want  [][]Box
	}{{nil, [][]Box{{a}}}, {[][]Object{{{Box{Class: 3}, 1}}}, [][]Box{{a}}}, {[][]Object{{}}, [][]Box{{{Class: -1}}}}} {
		if _, err := Compare(c.found, c.want, 1); err == nil {
			t.Errorf("no error for %v", c)
		}
	}
}

func TestErrors(t *testing.T) {
	x, _ := tensor.New(1, 3, 30, 30)
	images, _ := data.Unlabeled(x)
	if _, err := NewSet(images, nil, 1); err == nil {
		t.Error("no boxes")
	}
	if _, err := NewSet(images, [][]Box{{{0, 0, 20, 20, 0}}}, 1); err == nil {
		t.Error("pixels instead of shares")
	}
	if _, err := NewSet(images, [][]Box{{{0, 0, math.NaN(), 1, 0}}}, 1); err == nil {
		t.Error("NaN")
	}
	set, err := NewSet(images, [][]Box{{{0, 0, 1, 1, 0}}}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := set.Batch([]int{0}); err == nil {
		t.Error("30 pixels")
	}
	if _, err := set.Batch([]int{4}); err == nil {
		t.Error("unknown image")
	}
	if _, err := set.Vary(nil, Changes{Zoom: 0.5}); err == nil {
		t.Error("zoom")
	}
	n, err := nn.New(nn.Config{Input: []int{3, 32, 32}, Layers: Detector(2, 4)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Find(nil, x, 0.5); err == nil {
		t.Error("no network")
	}
	if _, err := Find(n, x, 0.5); err == nil {
		t.Error("wrong image")
	}
	y, _ := tensor.New(3, 32, 32)
	if _, err := Find(n, y, 2); err == nil {
		t.Error("wrong score")
	}
	if found, err := Find(n, y, 0); err != nil || len(found) == 0 {
		t.Errorf("%v %v", found, err)
	}
	if _, err := Decode(nil, []int{1, 2}, 0.5); err == nil {
		t.Error("wrong shape")
	}
	ctx := context.Background()
	if _, err := Evaluate(ctx, n, nil); err == nil {
		t.Error("no set")
	}
	if _, err := Evaluate(ctx, n, set); err == nil {
		t.Error("wrong images")
	}
	z, _ := tensor.New(1, 3, 32, 32)
	images, _ = data.Unlabeled(z)
	if set, err = NewSet(images, make([][]Box, 1), 1); err != nil {
		t.Fatal(err)
	}
	if _, err := Evaluate(ctx, n, set); err == nil {
		t.Error("another number of classes")
	}
	if _, err := AP50.Value(nil, data.Batch{}); err == nil {
		t.Error("no outputs")
	}
	if e, err := Compare([][]Object{nil}, [][]Box{nil}, 1); err != nil || e.AP() != 0 {
		t.Errorf("%v %v", e, err)
	}
}

func TestPhotoDetector(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{3, 64, 64}, Layers: PhotoDetector(5)})
	if err != nil {
		t.Fatal(err)
	}
	if out := n.Output(); out[0] != 16 || out[1] != 16 || out[2] != 9 {
		t.Errorf("output %v", out)
	}
	var b bytes.Buffer
	if err := n.WriteSummary(&b); err != nil {
		t.Fatal(err)
	}
}

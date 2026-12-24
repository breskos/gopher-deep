package synth

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/tensor"
)

// ShapeNames and ColorNames are what Scenes draws.
var (
	ShapeNames = []string{"circle", "square", "triangle"}
	ColorNames = []string{"red", "green", "blue", "yellow"}
)

var inks = [][3]float64{{0.9, 0.2, 0.2}, {0.2, 0.75, 0.25}, {0.25, 0.35, 0.95}, {0.9, 0.85, 0.2}}

// Shape is a thing in a scene. The place of its upper left corner and its size
// are shares of the image.
type Shape struct {
	X, Y, Width, Height float64
	Kind, Color         int
}

// Scenes returns n color images [3, size, size] of one to most shapes and what
// they show. Backgrounds, light, sizes and places vary, shapes can touch.
func Scenes(n, size, most int, seed uint64) (*tensor.Tensor, [][]Shape, error) {
	x, err := tensor.New(n, 3, size, size)
	if err != nil {
		return nil, nil, err
	}
	rng := Rand(seed)
	between := func(a, b float64) float64 { return a + (b-a)*rng.Float64() }
	scenes := make([][]Shape, n)
	for i := range n {
		img := x.Data()[i*3*size*size : (i+1)*3*size*size]
		// Stripes of any color, brighter to one side.
		var base [3]float64
		for c := range base {
			base[c] = between(0.1, 0.8)
		}
		dx, dy, wave, phase := between(-0.4, 0.4), between(-0.4, 0.4), between(5, 30), between(0, 6)
		for p := range size * size {
			u, v := float64(p%size)/float64(size), float64(p/size)/float64(size)
			light := dx*(u-0.5) + dy*(v-0.5) + 0.06*math.Sin(phase+wave*(u+v*dx*3))
			for c := range base {
				img[c*size*size+p] = float32(base[c] + light + 0.04*rng.NormFloat64())
			}
		}
		for range 1 + rng.IntN(max(most, 1)) {
			for range 20 { // tries to find a free place
				w := between(0.15, 0.4)
				s := Shape{Width: w, Height: w * between(0.8, 1.25), Kind: rng.IntN(len(ShapeNames)), Color: rng.IntN(len(ColorNames))}
				s.X, s.Y = between(0, 1-s.Width), between(0, 1-s.Height)
				free := true
				for _, o := range scenes[i] {
					w := min(s.X+s.Width, o.X+o.Width) - max(s.X, o.X)
					h := min(s.Y+s.Height, o.Y+o.Height) - max(s.Y, o.Y)
					free = free && (w <= 0 || h <= 0 || w*h < 0.1*min(s.Width*s.Height, o.Width*o.Height))
				}
				if free {
					scenes[i] = append(scenes[i], s)
					paint(img, size, s, between(0.7, 1.05))
					break
				}
			}
		}
	}
	return x, scenes, nil
}

func paint(img []float32, size int, s Shape, light float64) {
	for y := range size {
		for x := range size {
			// The place within the shape, from -1 to 1.
			u := 2*((float64(x)+0.5)/float64(size)-s.X)/s.Width - 1
			v := 2*((float64(y)+0.5)/float64(size)-s.Y)/s.Height - 1
			inside := math.Abs(u) <= 1 && math.Abs(v) <= 1
			switch s.Kind {
			case 0:
				inside = u*u+v*v <= 1
			case 2:
				inside = inside && math.Abs(u) <= (v+1)/2
			}
			if inside {
				for c, ink := range inks[s.Color] {
					img[(c*size+y)*size+x] = float32(ink * light)
				}
			}
		}
	}
}

// Describe returns a sentence about the first two shapes of a scene. There is
// only one for every picture: the upper or left shape comes first.
func Describe(scene []Shape) string {
	name := func(s Shape) string { return fmt.Sprintf("a %s %s", ColorNames[s.Color], ShapeNames[s.Kind]) }
	switch len(scene) {
	case 0:
		return "nothing"
	case 1:
		return name(scene[0])
	}
	a, b := scene[0], scene[1]
	dx, dy := a.X+a.Width/2-b.X-b.Width/2, a.Y+a.Height/2-b.Y-b.Height/2
	where, before := "left of", dx < 0
	if math.Abs(dy) > math.Abs(dx) {
		where, before = "above", dy < 0
	}
	if !before {
		a, b = b, a
	}
	return name(a) + " " + where + " " + name(b)
}

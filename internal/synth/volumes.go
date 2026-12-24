package synth

import (
	"math"

	"github.com/breskos/gopher-deep/tensor"
)

// SolidNames are what Volumes shows.
var SolidNames = []string{"ball", "rod", "plate"}

// Volumes returns n noisy scans [1, size, size, size], each with a solid thing that
// lies in any direction, what it is, and the class of every value: 0 for nothing,
// otherwise 1 more than the kind. A single layer does not tell a rod from a plate.
func Volumes(n, size int, seed uint64) (x *tensor.Tensor, kinds, parts []int, err error) {
	if x, err = tensor.New(n, 1, size, size, size); err != nil {
		return nil, nil, nil, err
	}
	rng := Rand(seed)
	between := func(a, b float64) float64 { return a + (b-a)*rng.Float64() }
	all := size * size * size
	kinds, parts = make([]int, n), make([]int, n*all)
	for i := range n {
		kinds[i] = rng.IntN(len(SolidNames))
		// A random direction, and half the extent along it and across.
		var dir [3]float64
		var length float64
		for k := range dir {
			dir[k] = rng.NormFloat64()
			length += dir[k] * dir[k]
		}
		for k := range dir {
			dir[k] /= math.Sqrt(length)
		}
		r := between(0.2, 0.28) * float64(size)
		along, across := r, r
		switch kinds[i] {
		case 1:
			along, across = 1.5*r, 0.45*r
		case 2:
			along, across = 0.4*r, 1.4*r
		}
		var center [3]float64
		for k := range center {
			center[k] = between(0.38, 0.62) * float64(size)
		}
		ink := between(0.6, 1)
		for p := range all {
			at := [3]float64{float64(p / (size * size)), float64(p / size % size), float64(p % size)}
			var far, a float64
			for k := range at {
				d := at[k] - center[k]
				a += d * dir[k]
				far += d * d
			}
			v := 0.25 * rng.NormFloat64()
			if a*a/(along*along)+(far-a*a)/(across*across) <= 1 {
				v += ink
				parts[i*all+p] = kinds[i] + 1
			}
			x.Data()[i*all+p] = float32(v)
		}
	}
	return x, kinds, parts, nil
}

// MoveNames are the directions of Movements.
var MoveNames = []string{"left", "right", "up", "down"}

// Movements returns n videos [frames, 1, size, size] of a spot that moves in one of
// four directions, and the directions. No single image tells the direction.
func Movements(n, frames, size int, seed uint64) (x *tensor.Tensor, moves []int, err error) {
	if x, err = tensor.New(n, frames, 1, size, size); err != nil {
		return nil, nil, err
	}
	rng := Rand(seed)
	between := func(a, b float64) float64 { return a + (b-a)*rng.Float64() }
	moves = make([]int, n)
	plane := size * size
	for i := range n {
		moves[i] = rng.IntN(len(MoveNames))
		dir := [][2]float64{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}[moves[i]]
		// Where the spot is in the middle of the video does not depend on the direction.
		cx, cy := between(0.35, 0.65)*float64(size), between(0.35, 0.65)*float64(size)
		speed, r := between(0.5, 1)*float64(size)*0.6/float64(frames), between(0.08, 0.16)*float64(size)
		for f := range frames {
			at := (float64(f) - float64(frames-1)/2) * speed
			px, py := cx+dir[0]*at, cy+dir[1]*at
			img := x.Data()[(i*frames+f)*plane:][:plane]
			for p := range img {
				d := math.Hypot(float64(p%size)-px, float64(p/size)-py)
				img[p] = float32(min(max(r+0.5-d, 0), 1) + 0.15*rng.NormFloat64())
			}
		}
	}
	return x, moves, nil
}

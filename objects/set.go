package objects

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// Set is a data set of images and the boxes of the things in them.
type Set struct {
	images  data.Dataset
	boxes   [][]Box
	classes int
	rng     *rand.Rand // nil without Vary
	vary    Changes
}

// NewSet returns a data set for training. images are samples of the shape
// [channels, height, width], for example of data.ImageFiles or data.Unlabeled;
// boxes holds the things in every image, which can be none. classes is the number
// of classes.
func NewSet(images data.Dataset, boxes [][]Box, classes int) (*Set, error) {
	if images == nil || images.Len() != len(boxes) || classes < 1 {
		return nil, fmt.Errorf("%w: need images, a list of boxes for each, and at least one class", ErrShape)
	}
	for i, list := range boxes {
		for _, b := range list {
			if !b.valid(classes) {
				return nil, fmt.Errorf("objects: image %d: invalid box %+v; all values are shares of the image", i, b)
			}
		}
	}
	return &Set{images: images, boxes: boxes, classes: classes}, nil
}

// Changes describes how Vary changes images.
type Changes struct {
	// Flip mirrors half of the images from left to right.
	Flip bool
	// Zoom enlarges or shrinks images by up to this factor, for example 1.5, and
	// moves them. 0 and 1 leave the size and place as they are.
	Zoom float64
}

// Vary returns a data set whose images change at random every time they are read,
// together with their boxes. For changes that keep all things in their place, such
// as data.Light and data.Noise, use data.Apply on the result. A nil rng uses a
// randomly seeded source.
func (s *Set) Vary(rng *rand.Rand, c Changes) (*Set, error) {
	if c.Zoom != 0 && !(c.Zoom >= 1 && c.Zoom <= 10) {
		return nil, fmt.Errorf("objects: Zoom must be in [1, 10], got %v", c.Zoom)
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	v := *s
	v.rng, v.vary = rng, c
	return &v, nil
}

// Len returns the number of images.
func (s *Set) Len() int { return len(s.boxes) }

// Boxes returns the things in image i. Vary does not change them.
func (s *Set) Boxes(i int) []Box { return slices.Clone(s.boxes[i]) }

// Batch returns images and what a network should answer for each of them.
func (s *Set) Batch(indices []int) (data.Batch, error) {
	b, err := s.images.Batch(indices)
	if err != nil {
		return b, err
	}
	if b.X.Dims() != 4 || b.X.Dim(2)%Stride != 0 || b.X.Dim(3)%Stride != 0 {
		return data.Batch{}, fmt.Errorf("%w: images %v, need [channels, height, width] with multiples of %d", ErrShape, b.X.Shape()[1:], Stride)
	}
	h, w := b.X.Dim(2)/Stride, b.X.Dim(3)/Stride
	y, err := tensor.New(len(indices), h, w, s.classes+4)
	if err != nil {
		return data.Batch{}, err
	}
	x := b.X
	if s.rng != nil {
		if x, err = tensor.New(b.X.Shape()...); err != nil {
			return data.Batch{}, err
		}
	}
	for k, i := range indices {
		boxes := s.boxes[i]
		if s.rng != nil {
			size := x.Len() / len(indices)
			boxes = s.change(x.Data()[k*size:(k+1)*size], b.X.Data()[k*size:(k+1)*size], x.Dim(2), x.Dim(3), boxes)
		}
		size := h * w * (s.classes + 4)
		s.draw(y.Data()[k*size:(k+1)*size], h, w, boxes)
	}
	return data.Batch{X: x, Y: y}, nil
}

// draw writes the answer for one image: 1 for the square with the center of a
// thing, less for those around it, and the place and size at the center.
func (s *Set) draw(y []float32, h, w int, boxes []Box) {
	width := s.classes + 4
	// Small things last, so that large ones do not hide them.
	order := slices.Clone(boxes)
	slices.SortStableFunc(order, func(a, b Box) int {
		if a.Width*a.Height > b.Width*b.Height {
			return -1
		}
		return 1
	})
	for _, b := range order {
		cx, cy := (b.X+b.Width/2)*float64(w), (b.Y+b.Height/2)*float64(h)
		bw, bh := b.Width*float64(w), b.Height*float64(h)
		x0, y0 := min(max(int(cx), 0), w-1), min(max(int(cy), 0), h-1)
		// A center this far away still gives a box that overlaps well.
		sx, sy := max(bw/12, 0.4), max(bh/12, 0.4)
		rx, ry := int(3*sx), int(3*sy)
		for r := max(y0-ry, 0); r <= min(y0+ry, h-1); r++ {
			for c := max(x0-rx, 0); c <= min(x0+rx, w-1); c++ {
				dx, dy := float64(c-x0)/sx, float64(r-y0)/sy
				at := (r*w+c)*width + b.Class
				if v := float32(0.99 * math.Exp(-(dx*dx+dy*dy)/2)); y[at] < v {
					y[at] = v
				}
			}
		}
		row := y[(y0*w+x0)*width : (y0*w+x0+1)*width]
		row[b.Class] = 1
		place := row[s.classes:]
		place[0], place[1] = float32(cx-float64(x0)), float32(cy-float64(y0))
		place[2], place[3] = float32(math.Log(bw)), float32(math.Log(bh))
	}
}

// change writes a varied copy of an image to dst and returns its boxes.
func (s *Set) change(dst, src []float32, h, w int, boxes []Box) []Box {
	flip := s.vary.Flip && s.rng.IntN(2) == 0
	scale, left, top := 1.0, 0.0, 0.0
	if s.vary.Zoom > 1 {
		// The part of the image that is seen; more than 1 leaves a border.
		scale = math.Exp((2*s.rng.Float64() - 1) * math.Log(s.vary.Zoom))
		left, top = s.rng.Float64()*(1-scale), s.rng.Float64()*(1-scale)
	}
	plane := h * w
	for y := range h {
		v := (top+(float64(y)+0.5)/float64(h)*scale)*float64(h) - 0.5
		for x := range w {
			at := x
			if flip {
				at = w - 1 - x
			}
			u := (left+(float64(x)+0.5)/float64(w)*scale)*float64(w) - 0.5
			if u <= -0.5 || v <= -0.5 || u >= float64(w)-0.5 || v >= float64(h)-0.5 {
				for o := 0; o < len(dst); o += plane {
					dst[o+y*w+at] = 0.5
				}
				continue
			}
			u0, v0 := math.Floor(u), math.Floor(v)
			fu, fv := float32(u-u0), float32(v-v0)
			x0, x1 := max(int(u0), 0), min(int(u0)+1, w-1)
			y0, y1 := max(int(v0), 0), min(int(v0)+1, h-1)
			for o := 0; o < len(dst); o += plane {
				a, b := src[o+y0*w+x0], src[o+y0*w+x1]
				c, d := src[o+y1*w+x0], src[o+y1*w+x1]
				dst[o+y*w+at] = (a*(1-fu)+b*fu)*(1-fv) + (c*(1-fu)+d*fu)*fv
			}
		}
	}
	var out []Box
	for _, b := range boxes {
		n := Box{X: (b.X - left) / scale, Y: (b.Y - top) / scale, Width: b.Width / scale, Height: b.Height / scale, Class: b.Class}
		if flip {
			n.X = 1 - n.X - n.Width
		}
		// Forget things of which little is left.
		if seen := n.cut(); seen.Width > 0 && seen.Height > 0 && seen.Width*seen.Height > 0.3*n.Width*n.Height {
			out = append(out, seen)
		}
	}
	return out
}

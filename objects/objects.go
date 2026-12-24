// Package objects finds things in images: what they are, where they are and how
// large. It has the data sets, networks, the loss and the evaluation for it:
//
//	set, err := objects.NewSet(images, boxes, len(labels))
//	net, err := nn.New(nn.Config{
//		Input:  []int{3, 128, 128},
//		Layers: objects.Detector(len(labels), 16),
//	})
//	history, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{Loss: objects.Loss})
//	found, err := objects.Find(net, image, 0.3)
//
// The networks divide an image into squares of Stride×Stride pixels. For every
// square they tell how likely the center of a thing of every class lies there,
// where exactly, and how large the thing is.
package objects

import (
	"cmp"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrShape is returned when images, boxes and outputs do not fit together. It matches
// tensor.ErrShape with errors.Is.
var ErrShape error = shapeError("objects: wrong shape")

// Stride is the size of the squares of an image in pixels. If the centers of two
// things lie in the same square, only one of them can be found.
const Stride = 4

// Box is the place of a thing in an image. All values but the class are shares
// of the width or height of the image, so they stay right when it is scaled.
type Box struct {
	// X and Y are the upper left corner.
	X, Y float64
	// Width and Height are the size.
	Width, Height float64
	// Class is the number of the class.
	Class int
}

// Object is a thing that was found.
type Object struct {
	Box
	// Score tells how sure the network is, from 0 to 1.
	Score float64
}

// Overlap returns the area that both boxes share, divided by the area that they
// cover together: 1 for equal boxes, 0 if they do not touch.
func (b Box) Overlap(o Box) float64 {
	w := min(b.X+b.Width, o.X+o.Width) - max(b.X, o.X)
	h := min(b.Y+b.Height, o.Y+o.Height) - max(b.Y, o.Y)
	if w <= 0 || h <= 0 {
		return 0
	}
	return w * h / (b.Width*b.Height + o.Width*o.Height - w*h)
}

// cut returns the part of a box within the image.
func (b Box) cut() Box {
	right, bottom := min(b.X+b.Width, 1), min(b.Y+b.Height, 1)
	b.X, b.Y = max(b.X, 0), max(b.Y, 0)
	b.Width, b.Height = right-b.X, bottom-b.Y
	return b
}

func (b Box) valid(classes int) bool {
	for _, v := range []float64{b.X, b.Y, b.Width, b.Height} {
		if !(v >= -0.01 && v <= 1.01) {
			return false
		}
	}
	return b.Width > 0 && b.Height > 0 && b.Class >= 0 && b.Class < classes && b.X+b.Width <= 1.01 && b.Y+b.Height <= 1.01
}

// Detector returns a small network that finds things of the given number of
// classes. Width and height of the images must be multiples of 16. width is the
// number of channels at full size; 8 to 32 is a good start.
//
// Any other network with the output [height/Stride, width/Stride, classes+4]
// works with this package as well.
func Detector(classes, width int) []nn.Layer {
	block := func(channels, stride int) nn.Layer {
		return nn.Sequential(nn.Conv(channels, 3, nn.Stride(stride), nn.NoBias()), nn.BatchNorm(), nn.ReLU())
	}
	up := func(channels int) nn.Layer {
		return nn.Sequential(nn.ConvTranspose(channels, 4, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU())
	}
	// Large things need a look at a quarter of this size again.
	return append([]nn.Layer{
		block(width, 2), block(2*width, 2), block(2*width, 1),
		nn.Skip(
			block(4*width, 2), block(4*width, 1),
			nn.Skip(block(8*width, 2), block(8*width, 1), up(4*width)),
			block(4*width, 1), up(2*width),
		),
	}, head(classes, 4*width)...)
}

// PhotoDetector returns a detector for color photos that starts with the layers
// of models.ResNet18, so it can take over weights from ImageNet:
//
//	missing, err := persist.LoadPretrained("resnet18.safetensors", net, models.ResNet18Names(false))
//
// Width and height of the images must be multiples of 32. With pretrained
// weights, a few hundred photos can be enough.
func PhotoDetector(classes int) []nn.Layer {
	layers := models.ResNet18(1)
	layers = layers[:len(layers)-2] // without the classes for the whole image
	for _, channels := range []int{256, 128, 64} {
		layers = append(layers, nn.ConvTranspose(channels, 4, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU())
	}
	return append(layers, head(classes, 64)...)
}

func head(classes, width int) []nn.Layer {
	return []nn.Layer{nn.Conv(width, 3), nn.ReLU(), nn.Conv(classes+4, 1), nn.ChannelsLast()}
}

// rare is taken off the raw values of the classes, because almost all squares
// contain no center. Training then does not start with many false alarms.
const rare = 2.2

// Loss is the loss for the networks of this package. It adds how well the
// centers are found to the error of places and sizes.
func Loss(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	if t.Err() != nil {
		return out
	}
	if b.Y == nil || out.Dims() != 4 || !slices.Equal(out.Shape(), b.Y.Shape()) || out.Dim(3) < 5 {
		return t.Fail(fmt.Errorf("%w: a network with the output %v and targets %v; use the samples of NewSet", ErrShape, out.Shape(), b.Y))
	}
	width := out.Dim(3)
	classes := width - 4
	squares := max(out.Dim(0), 1) * out.Dim(1) * out.Dim(2)
	centers, others := newTensor(t, squares, classes, 1), newTensor(t, squares, classes, 1)
	places, inside := newTensor(t, squares, 4), newTensor(t, squares, 4)
	if t.Err() != nil {
		return out
	}
	count := 0
	for i := range squares {
		row := b.Y.Data()[i*width : (i+1)*width]
		center := false
		for c, v := range row[:classes] {
			if v == 1 {
				centers.Data()[i*classes+c] = 1
				center = true
				count++
			} else {
				// Squares next to a center are hardly wrong.
				rest := 1 - v
				others.Data()[i*classes+c] = rest * rest * rest * rest
			}
		}
		if center {
			copy(places.Data()[4*i:], row[classes:])
			for k := range 4 {
				inside.Data()[4*i+k] = 1
			}
		}
	}
	rows := t.Reshape(out, squares, width)
	raw := t.AddScalar(t.Reshape(t.Slice(rows, 1, 0, classes), squares, classes, 1), -rare)
	both := t.LogSoftmax(t.Concat(2, raw, t.Const(newTensor(t, squares, classes, 1))))
	yes, no := t.Slice(both, 2, 0, 1), t.Slice(both, 2, 1, 2)
	// What the network already gets right hardly counts.
	hit := t.Mul(t.Mul(t.Exp(t.Scale(no, 2)), yes), t.Const(centers))
	miss := t.Mul(t.Mul(t.Exp(t.Scale(yes, 2)), no), t.Const(others))
	off := t.Mul(t.Abs(t.Sub(t.Slice(rows, 1, classes, width), t.Const(places))), t.Const(inside))
	n := float64(max(count, 1))
	return t.Add(t.Scale(t.Add(t.Sum(hit), t.Sum(miss)), -1/n), t.Scale(t.Sum(off), 0.5/n))
}

func newTensor(t *grad.Tape, shape ...int) *tensor.Tensor {
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fail(err)
	}
	return x
}

// Find returns the things in an image [channels, height, width] that the network
// finds with at least the given score, the surest first. 0.3 is a good start:
// lower values find more and raise more false alarms.
func Find(net *nn.Network, image *tensor.Tensor, score float64) ([]Object, error) {
	if net == nil {
		return nil, errors.New("objects: no network")
	}
	out, err := net.Predict(image)
	if err != nil {
		return nil, err
	}
	return Decode(out, net.Output(), score)
}

// Decode turns the raw output of a network for one image into the things it has
// found, as Find does. It is meant for predictions from elsewhere, such as an
// nn.Predictor or a server. shape is [height, width, classes+4].
func Decode(out []float32, shape []int, score float64) ([]Object, error) {
	if size, err := tensor.Size(shape); err != nil || len(shape) != 3 || shape[2] < 5 || len(out) != size {
		return nil, fmt.Errorf("%w: %d values for %v, need [height, width, classes+4]", ErrShape, len(out), shape)
	}
	if !(score >= 0 && score <= 1) {
		return nil, fmt.Errorf("objects: the score must be in [0, 1], got %v", score)
	}
	h, w, width := shape[0], shape[1], shape[2]
	classes := width - 4
	var all []Object
	for i, v := range out {
		c := i % width
		if c >= classes {
			continue
		}
		s := 1 / (1 + math.Exp(rare-float64(v)))
		if !(s >= score) {
			continue
		}
		y, x := i/width/w, i/width%w
		// Only the highest value of its neighborhood is a center.
		peak := true
		for ny := max(y-1, 0); ny <= min(y+1, h-1); ny++ {
			for nx := max(x-1, 0); nx <= min(x+1, w-1); nx++ {
				o := out[(ny*w+nx)*width+c]
				peak = peak && (o < v || o == v && (ny*w+nx) >= y*w+x)
			}
		}
		if peak {
			if o := (Object{box(out[(y*w+x)*width+classes:], x, y, w, h, c), s}); o.Width > 0 && o.Height > 0 {
				all = append(all, o)
			}
		}
	}
	slices.SortStableFunc(all, func(a, b Object) int { return cmp.Compare(b.Score, a.Score) })
	// Boxes of the same class that overlap much are the same thing.
	found := all[:0]
	for _, o := range all {
		if !slices.ContainsFunc(found, func(f Object) bool { return f.Class == o.Class && f.Overlap(o.Box) > 0.5 }) {
			found = append(found, o)
		}
	}
	return found, nil
}

// box reads the box of square x, y from the four values of place and size.
func box(v []float32, x, y, w, h, class int) Box {
	cx, cy := (float64(x)+float64(v[0]))/float64(w), (float64(y)+float64(v[1]))/float64(h)
	bw, bh := math.Exp(min(float64(v[2]), 20))/float64(w), math.Exp(min(float64(v[3]), 20))/float64(h)
	return Box{X: cx - bw/2, Y: cy - bh/2, Width: bw, Height: bh, Class: class}.cut()
}

// Draw returns a copy of an image with a frame around every object. The colors
// belong to the classes; encode the result with image/png.
func Draw(img image.Image, found []Object) image.Image {
	b := img.Bounds()
	out := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(out, out.Bounds(), img, b.Min, draw.Src)
	w, h := float64(b.Dx()), float64(b.Dy())
	line := max(1, min(b.Dx(), b.Dy())/150)
	for _, o := range found {
		frame := image.Rect(int(o.X*w), int(o.Y*h), int(math.Ceil((o.X+o.Width)*w)), int(math.Ceil((o.Y+o.Height)*h)))
		ink := image.NewUniform(frames[max(o.Class, 0)%len(frames)])
		for _, side := range []image.Rectangle{
			{frame.Min, image.Pt(frame.Max.X, frame.Min.Y+line)}, {image.Pt(frame.Min.X, frame.Max.Y-line), frame.Max},
			{frame.Min, image.Pt(frame.Min.X+line, frame.Max.Y)}, {image.Pt(frame.Max.X-line, frame.Min.Y), frame.Max},
		} {
			draw.Draw(out, side.Intersect(out.Bounds()), ink, image.Point{}, draw.Src)
		}
	}
	return out
}

var frames = []color.RGBA{{230, 25, 75, 255}, {0, 130, 200, 255}, {245, 130, 48, 255}, {60, 180, 75, 255}, {145, 30, 180, 255}, {240, 50, 230, 255}, {128, 128, 0, 255}, {70, 240, 240, 255}}

// shapeError is a shape error that matches tensor.ErrShape with errors.Is.
type shapeError string

func (e shapeError) Error() string { return string(e) }

func (shapeError) Is(target error) bool { return target == tensor.ErrShape }

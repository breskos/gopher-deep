package vision

import (
	"image"
	"image/color"
	"math"
)

// pixels returns the image as CLIP learned to see it: scaled bicubically so that its shorter
// side has size pixels, cut to a square in the middle, as values from 0 to 1 in three planes.
// The scaling is that of the Python library Pillow, with which the models were trained, down
// to its rounding to bytes, so that the vectors are the same.
func pixels(img image.Image, size int) []float32 {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	nw, nh := size, size
	if w < h {
		nh = int(float64(size) * float64(h) / float64(w))
	} else {
		nw = int(float64(size) * float64(w) / float64(h))
	}
	nw, nh = max(nw, size), max(nh, size)
	rgb := bytesOf(img)
	if nw != w {
		rgb = resample(rgb, w, h, nw, true)
	}
	if nh != h {
		rgb = resample(rgb, nw, h, nh, false)
	}
	top, left := (nh-size)/2, (nw-size)/2
	out := make([]float32, 3*size*size)
	for c := range 3 {
		for y := range size {
			for x := range size {
				out[(c*size+y)*size+x] = float32(rgb[3*((top+y)*nw+left+x)+c]) / 255
			}
		}
	}
	return out
}

// precision is the number of bits of the fixed-point weights of Pillow.
const precision = 32 - 8 - 2

// cubic is the bicubic filter of Pillow, with a = -0.5.
func cubic(x float64) float64 {
	const a = -0.5
	x = math.Abs(x)
	switch {
	case x < 1:
		return ((a+2)*x-(a+3))*x*x + 1
	case x < 2:
		return ((a*x-5*a)*x+8*a)*x - 4*a
	}
	return 0
}

// resample scales an image of bytes [h, w, 3] along one axis, the width if horizontal is
// true, from n to out pixels, as Pillow does it.
func resample(in []uint8, w, h, out int, horizontal bool) []uint8 {
	n := h
	if horizontal {
		n = w
	}
	scale := float64(n) / float64(out)
	filterScale := max(scale, 1)
	support := 2 * filterScale
	type tap struct {
		first   int
		weights []int64
	}
	taps := make([]tap, out)
	for o := range taps {
		center := (float64(o) + 0.5) * scale
		lo := max(int(center-support+0.5), 0)
		hi := min(int(center+support+0.5), n)
		raw := make([]float64, hi-lo)
		sum := 0.0
		for i := range raw {
			raw[i] = cubic((float64(i+lo) - center + 0.5) / filterScale)
			sum += raw[i]
		}
		weights := make([]int64, len(raw))
		for i, k := range raw {
			if sum != 0 {
				k /= sum
			}
			if k < 0 {
				weights[i] = int64(-0.5 + k*(1<<precision))
			} else {
				weights[i] = int64(0.5 + k*(1<<precision))
			}
		}
		taps[o] = tap{lo, weights}
	}
	ow, oh := w, h
	if horizontal {
		ow = out
	} else {
		oh = out
	}
	result := make([]uint8, 3*ow*oh)
	for y := range oh {
		for x := range ow {
			o := y
			if horizontal {
				o = x
			}
			t := taps[o]
			for c := range 3 {
				sum := int64(1) << (precision - 1)
				for i, k := range t.weights {
					var v uint8
					if horizontal {
						v = in[3*(y*w+t.first+i)+c]
					} else {
						v = in[3*((t.first+i)*w+x)+c]
					}
					sum += k * int64(v)
				}
				result[3*(y*ow+x)+c] = uint8(min(max(sum>>precision, 0), 255))
			}
		}
	}
	return result
}

// bytesOf returns the red, green and blue bytes of every pixel, [h, w, 3], as Pillow's
// convert("RGB") gives them: transparency is dropped.
func bytesOf(img image.Image) []uint8 {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	rgb := make([]uint8, 3*w*h)
	switch m := img.(type) {
	case *image.NRGBA:
		for y := range h {
			row := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):]
			for x := range w {
				copy(rgb[3*(y*w+x):3*(y*w+x)+3], row[4*x:4*x+3])
			}
		}
	case *image.RGBA:
		for y := range h {
			row := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):]
			for x := range w {
				r, g, bl, a := row[4*x], row[4*x+1], row[4*x+2], row[4*x+3]
				if a != 255 && a != 0 { // undo the premultiplied alpha, as NRGBA does
					c := color.NRGBAModel.Convert(color.RGBA{r, g, bl, a}).(color.NRGBA)
					r, g, bl = c.R, c.G, c.B
				}
				i := 3 * (y*w + x)
				rgb[i], rgb[i+1], rgb[i+2] = r, g, bl
			}
		}
	case *image.YCbCr:
		for y := range h {
			for x := range w {
				c := m.YCbCrAt(b.Min.X+x, b.Min.Y+y)
				r, g, bl := color.YCbCrToRGB(c.Y, c.Cb, c.Cr)
				i := 3 * (y*w + x)
				rgb[i], rgb[i+1], rgb[i+2] = r, g, bl
			}
		}
	default:
		for y := range h {
			for x := range w {
				c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
				i := 3 * (y*w + x)
				rgb[i], rgb[i+1], rgb[i+2] = c.R, c.G, c.B
			}
		}
	}
	return rgb
}

package synth

import (
	"math"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// glyphs are the digits 0 to 9 with 5×7 dots, one row per 5 bits.
var glyphs = [10][7]uint8{
	{0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110},
	{0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110},
	{0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111},
	{0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110},
	{0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010},
	{0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110},
	{0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110},
	{0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000},
	{0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110},
	{0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100},
}

// DigitSize is the width and height of the images of Digits.
const DigitSize = 28

// Digits returns n gray images of the digits 0 to 9 with the shape
// [1, 28, 28] and values around 0 to 1. Size, slant, rotation, position,
// brightness and noise vary. They are drawn, not handwritten, and easier than
// MNIST.
func Digits(n int, seed uint64) (data.Dataset, error) {
	const size = DigitSize
	x, err := tensor.New(n, 1, size, size)
	if err != nil {
		return nil, err
	}
	rng := Rand(seed)
	between := func(a, b float64) float64 { return a + (b-a)*rng.Float64() }
	classes := make([]int, n)
	for i := range n {
		classes[i] = rng.IntN(10)
		glyph := glyphs[classes[i]]
		dot := func(row, col int) float64 {
			if row < 0 || row > 6 || col < 0 || col > 4 {
				return 0
			}
			return float64(glyph[row] >> (4 - col) & 1)
		}
		sin, cos := math.Sincos(between(-0.35, 0.35))
		shear, sx, sy := between(-0.3, 0.3), between(2.2, 3.6), between(2.2, 3.4)
		cx, cy := between(11, 16), between(11, 16)
		ink, noise := between(0.6, 1), between(0, 0.2)
		img := x.Data()[i*size*size : (i+1)*size*size]
		for p := range img {
			dx, dy := float64(p%size)-cx, float64(p/size)-cy
			// Back from the picture to the grid of dots.
			u, v := (cos*dx+sin*dy)/sx, (cos*dy-sin*dx)/sy
			u += shear*v + 2
			v += 3
			c, r := math.Floor(u), math.Floor(v)
			fc, fr := u-c, v-r
			col, row := int(c), int(r)
			value := (1-fr)*((1-fc)*dot(row, col)+fc*dot(row, col+1)) + fr*((1-fc)*dot(row+1, col)+fc*dot(row+1, col+1))
			img[p] = float32(ink*math.Min(1, 1.5*value) + noise*rng.NormFloat64())
		}
	}
	return data.Classification(x, classes)
}

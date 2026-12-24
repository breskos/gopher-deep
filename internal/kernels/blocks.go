package kernels

import (
	"math"
	"sync"
)

// Large language models have too many weights for float32. Here, 32 neighboring weights of
// an output share a scale and a smallest value: w = scale·q + least, where q has 4 or 8
// bits. The inputs are rounded to 8 bits for every product, again with a scale for every
// 32 values, so that single large values do not make the others inexact.
//
// 8 bits are stored as two planes of 4 bits: q = 16·high + low. So one kernel is enough,
// and the products of 4 and 8 bits fit in 16 bits even after a whole block.

const (
	// BlockSize is the number of weights with a common scale.
	BlockSize = 32
	planeSize = BlockSize * 16 / 2 // bytes for 16 outputs
	scaleSize = 2 * 2 * 16         // bytes for the scales and smallest values
)

// Blocks holds the weights [Out, In] of a dense layer with 4 or 8 bits each.
type Blocks struct {
	In, Out, Bits int
	// Of every row, in blocks.
	blocks int
	planes int
	unit   float32 // all scales and smallest values are multiples of it
	// For 16 outputs at a time, block after block: 16 scales and 16 smallest values as
	// float16, then the planes. A plane has the numbers of four inputs for every output,
	// then those of the next four inputs. The lower half of a byte belongs to outputs 0 to
	// 7, the upper one to outputs 8 to 15.
	data []byte
	// copies on devices, see CopyOn
	devices *blockCopies
}

// NewBlocks returns weights that are all zero. bits is 4 or 8, top the largest absolute
// value that Set will get as scale or least.
func NewBlocks(out, in, bits int, top float32) *Blocks {
	b := &Blocks{In: in, Out: out, Bits: bits, blocks: (in + BlockSize - 1) / BlockSize, planes: bits / 4, devices: &blockCopies{of: map[any]any{}}}
	_, exponent := math.Frexp(float64(top))
	b.unit = float32(math.Ldexp(1, max(exponent-15, -100)))
	b.data = make([]byte, (out+15)/16*b.panelSize())
	return b
}

// Bytes returns the size of the memory.
func (b *Blocks) Bytes() int { return len(b.data) }

func (b *Blocks) panelSize() int { return b.blocks * (scaleSize + b.planes*planeSize) }

// at returns the memory for a block of the 16 outputs around out.
func (b *Blocks) at(out, block int) []byte {
	size := scaleSize + b.planes*planeSize
	o := out/16*b.panelSize() + block*size
	return b.data[o : o+size]
}

// Set stores 32 weights scale·q + least. Goroutines may call it at the same time for outputs
// with another out/16.
func (b *Blocks) Set(out, block int, scale, least float32, q *[BlockSize]uint8) {
	d, o := b.at(out, block), out%16
	put16(d[2*o:], Half(scale/b.unit))
	put16(d[32+2*o:], Half(least/b.unit))
	d = d[scaleSize:]
	shift := uint(o / 8 * 4)
	for i, v := range q {
		k := i/4*32 + o%8*4 + i%4
		if b.planes == 2 {
			d[k] = d[k]&^(15<<shift) | v>>4<<shift
			k += planeSize
		}
		d[k] = d[k]&^(15<<shift) | v&15<<shift
	}
}

// SetRow rounds the weights of one output.
func (b *Blocks) SetRow(out int, w []float32) {
	var x [BlockSize]float32
	var q [BlockSize]uint8
	for i := range b.blocks {
		clear(x[copy(x[:], w[i*BlockSize:]):])
		scale, least := fit(&q, &x, float32(int(1)<<b.Bits-1))
		b.Set(out, i, scale, least, &q)
	}
}

// fit chooses the scale and the smallest value so that the sum of the squared errors is
// small. With few steps, it pays off to cut off the largest values.
func fit(q *[BlockSize]uint8, x *[BlockSize]float32, steps float32) (scale, least float32) {
	low, high := x[0], x[0]
	for _, v := range x[1:] {
		low, high = min(low, v), max(high, v)
	}
	if high-low < 1e-30 {
		*q = [BlockSize]uint8{}
		return 0, low
	}
	tries := 1
	if steps < 100 {
		tries = 9
	}
	best := float32(math.Inf(1))
	for try := range tries {
		cut := (high - low) * float32(try) * 0.0125
		from := low + cut
		size := (high - low - 2*cut) / steps
		var wrong float32
		var now [BlockSize]uint8
		for i, v := range x {
			n := min(max((v-from)/size, 0), steps)
			now[i] = uint8(n + 0.5)
			d := v - (from + size*float32(now[i]))
			wrong += d * d
		}
		if wrong < best {
			best, scale, least, *q = wrong, size, from, now
		}
	}
	return scale, least
}

// Row writes the weights of one output to w.
func (b *Blocks) Row(w []float32, out int) {
	o, shift := out%16, uint(out%16/8*4)
	for i := 0; i < b.In; i += BlockSize {
		d := b.at(out, i/BlockSize)
		scale, least := FromHalf(get16(d[2*o:]))*b.unit, FromHalf(get16(d[32+2*o:]))*b.unit
		d = d[scaleSize:]
		row := w[i:min(i+BlockSize, b.In)]
		for j := range row {
			k := j/4*32 + o%8*4 + j%4
			q := d[k] >> shift & 15
			if b.planes == 2 {
				q = q<<4 | d[planeSize+k]>>shift&15
			}
			row[j] = scale*float32(q) + least
		}
	}
}

func put16(b []byte, v uint16)  { b[0], b[1] = byte(v), byte(v>>8) }
func get16(b []byte) uint16     { return uint16(b[0]) | uint16(b[1])<<8 }
func (b *Blocks) cost() int     { return b.In * b.Out * (1 + b.planes) / 8 }
func (b *Blocks) groups() int   { return (b.Out + 15) / 16 }
func bytesOf(n, blocks int) int { return n * blocks * BlockSize }

// blockSpace is memory for the rounded inputs.
type blockSpace struct {
	a []int8
	f []float32
}

var blockSpaces = sync.Pool{New: func() any { return new(blockSpace) }}

// roundBlocks rounds rows of x to 8 bits. Four rows lie next to each other, block by block.
// f holds the scale of every block and the scale times the sum of its numbers.
func roundBlocks(a []int8, f, x []float32, rows, in, blocks int, unit float32) {
	whole := in / BlockSize
	for r := range rows {
		row := x[r*in : (r+1)*in]
		if whole > 0 && blockVector {
			round32(&a[r*BlockSize], &f[2*r], &row[0], whole, rows, unit)
		} else {
			for b := range whole {
				k := b*rows + r
				roundBlock(a[k*BlockSize:], f[2*k:], row[b*BlockSize:(b+1)*BlockSize], unit)
			}
		}
		if whole < blocks {
			k := whole*rows + r
			roundBlock(a[k*BlockSize:], f[2*k:], row[whole*BlockSize:], unit)
		}
	}
}

func roundBlock(a []int8, f, x []float32, unit float32) {
	var top, odd float32
	for _, v := range x {
		top = max(top, v, -v)
		odd += v - v // NaN if a value is not finite
	}
	clear(a[:BlockSize])
	if top < 1e-30 {
		f[0], f[1] = odd, odd
		return
	}
	scale, sum := top/127, int32(0)
	inverse := 1 / scale
	for i, v := range x {
		n := int8(float32(math.RoundToEven(float64(v * inverse))))
		a[i] = n
		sum += int32(n)
	}
	f[0] = scale*unit + odd
	f[1] = f[0] * float32(sum)
}

// LinearBlocks computes y = x·wᵀ + b for m rows. b may be nil.
func LinearBlocks(run Workers, y, x []float32, w *Blocks, b []float32, m int) {
	if m == 0 {
		return
	}
	s := blockSpaces.Get().(*blockSpace)
	defer blockSpaces.Put(s)
	if n := bytesOf(m, w.blocks); cap(s.a) < n {
		s.a, s.f = make([]int8, n), make([]float32, 2*m*w.blocks)
	}
	s.a, s.f = s.a[:bytesOf(m, w.blocks)], s.f[:2*m*w.blocks]
	groups := (m + 3) / 4
	if cost := 4 * w.In; run.Serial(groups, cost) {
		s.round(x, w, m, 0, groups)
	} else {
		run.DoSoon(groups, cost, func(lo, hi int) { s.round(x, w, m, lo, hi) })
	}
	if cost := m * w.cost() / w.groups(); run.Serial(w.groups(), cost) {
		w.panels(y, s, b, m, 0, w.groups())
	} else {
		run.DoSoon(w.groups(), cost, func(lo, hi int) { w.panels(y, s, b, m, lo, hi) })
	}
}

func (s *blockSpace) round(x []float32, w *Blocks, m, lo, hi int) {
	for g := lo; g < hi; g++ {
		from := 4 * g
		rows := min(4, m-from)
		roundBlocks(s.a[bytesOf(from, w.blocks):], s.f[2*from*w.blocks:], x[from*w.In:], rows, w.In, w.blocks, w.unit)
	}
}

// panels computes 16 outputs at a time.
func (b *Blocks) panels(y []float32, s *blockSpace, bias []float32, m, lo, hi int) {
	size := b.panelSize()
	for p := lo; p < hi; p++ {
		w, from, to := b.data[p*size:(p+1)*size], 16*p, min(16*p+16, b.Out)
		for i := 0; i < m; i += 4 {
			var sums [64]float32
			rows := min(4, m-i)
			b.tile(&sums, s.a[bytesOf(i, b.blocks):], s.f[2*i*b.blocks:], w, rows)
			for r := range rows {
				out, c := y[(i+r)*b.Out+from:(i+r)*b.Out+to], sums[16*r:]
				if bias == nil {
					copy(out, c)
					continue
				}
				for o := range out {
					out[o] = c[o] + bias[from+o]
				}
			}
		}
	}
}

// tile computes 16 outputs for up to four rows.
func (b *Blocks) tile(y *[64]float32, a []int8, f []float32, w []byte, rows int) {
	if blockVector {
		if rows == 4 {
			block4x16(&y[0], &a[0], &f[0], &w[0], b.blocks, b.planes)
			return
		}
		for r := range rows {
			block1x16(&y[16*r], &a[r*BlockSize], &f[2*r], &w[0], b.blocks, b.planes, rows)
		}
		return
	}
	b.slowTile(y, a, f, w, rows)
}

// slowTile is tile in Go.
func (b *Blocks) slowTile(y *[64]float32, a []int8, f []float32, w []byte, rows int) {
	size := scaleSize + b.planes*planeSize
	var scale, least [16]float32
	for i := range b.blocks {
		w := w[i*size : (i+1)*size]
		for o := range scale {
			scale[o], least[o] = FromHalf(get16(w[2*o:])), FromHalf(get16(w[32+2*o:]))
		}
		for r := range rows {
			var sums [16]int32
			k := i*rows + r
			x := a[k*BlockSize : (k+1)*BlockSize]
			for p := range b.planes {
				plane := w[scaleSize+p*planeSize:][:planeSize]
				for o := range sums {
					sums[o] <<= 4
				}
				for g := range BlockSize / 4 {
					x0, x1, x2, x3 := int32(x[4*g]), int32(x[4*g+1]), int32(x[4*g+2]), int32(x[4*g+3])
					for o := range 8 {
						v := plane[32*g+4*o : 32*g+4*o+4]
						sums[o] += x0*int32(v[0]&15) + x1*int32(v[1]&15) + x2*int32(v[2]&15) + x3*int32(v[3]&15)
						sums[o+8] += x0*int32(v[0]>>4) + x1*int32(v[1]>>4) + x2*int32(v[2]>>4) + x3*int32(v[3]>>4)
					}
				}
			}
			f0, f1 := f[2*k], f[2*k+1]
			for o, s := range sums {
				y[16*r+o] += float32(s)*scale[o]*f0 + least[o]*f1
			}
		}
	}
}

// LinearBlocksGrad adds the gradient of LinearBlocks for x: gx += gy·w. The weights are
// turned back into float32, 64 outputs at a time.
func LinearBlocksGrad(run Workers, gx, gy []float32, w *Blocks, m int) {
	const part = 64
	rows, some := make([]float32, part*w.In), make([]float32, m*part)
	for from := 0; from < w.Out; from += part {
		n := min(part, w.Out-from)
		run.Do(n, 4*w.In, func(lo, hi int) {
			for o := lo; o < hi; o++ {
				w.Row(rows[o*w.In:(o+1)*w.In], from+o)
			}
		})
		for r := range m {
			copy(some[r*n:(r+1)*n], gy[r*w.Out+from:])
		}
		run.Do(m, n*w.In, func(lo, hi int) {
			MatMul(gx[lo*w.In:hi*w.In], some[lo*n:hi*n], rows[:n*w.In], hi-lo, n, w.In)
		})
	}
}

// Half returns the nearest float16. Values that are too large become infinite.
func Half(f float32) uint16 {
	b := math.Float32bits(f)
	sign, b := uint16(b>>16&0x8000), b&0x7fffffff
	switch {
	case b > 0x7f800000:
		return sign | 0x7e00
	case b >= 0x477ff000: // rounds to 65536 or more
		return sign | 0x7c00
	case b < 0x38800000: // below the smallest normal number
		return sign | uint16(math.RoundToEven(float64(math.Float32frombits(b))*(1<<24)))
	}
	b -= 112 << 23
	n := b >> 13
	if rest := b & 0x1fff; rest > 0x1000 || rest == 0x1000 && n&1 == 1 {
		n++
	}
	return sign | uint16(n)
}

// FromHalf returns the value of a float16.
func FromHalf(h uint16) float32 {
	sign, e, m := uint32(h&0x8000)<<16, uint32(h>>10&31), uint32(h&0x3ff)
	switch e {
	case 0:
		return math.Float32frombits(sign | math.Float32bits(float32(m)/(1<<24)))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(sign | (e+112)<<23 | m<<13)
}

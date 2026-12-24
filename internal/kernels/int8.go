package kernels

import (
	"math"
	"sync"
)

// Predictions with small integers. The inputs of every row or image are rounded to 128
// steps between their smallest and largest value, the weights of every output to 255
// steps. The products are added up as integers, so all processors compute exactly the
// same sums. Then the result becomes float32 again.
//
// Inputs have 7 bits and not 8, because then the sum of two products always fits in 16
// bits: 2·127·127 < 1<<15. The instructions of AVX2 need that.

// Int8 holds the weights of a dense layer or convolution as integers.
type Int8 struct {
	In, Out int
	// panels holds the weights for 16 outputs at a time, and in them always four
	// weights of an output side by side.
	panels []int8
	groups int       // of four inputs
	scales []float32 // the size of one step for every output
	sums   []int32   // of the weights of every output
}

// Int8Fast reports whether this processor computes with small integers faster than with
// float32.
func Int8Fast() bool { return int8Vector }

// maxInt8In is the largest number of inputs whose products fit in 32 bits.
const maxInt8In = math.MaxInt32 / (127 * 127)

// NewInt8 rounds weights [out, in]. at returns the place of weight i of an output in its
// row. It returns nil if the numbers would not fit.
func NewInt8(w []float32, out, in int, at func(i int) int) *Int8 {
	if in > maxInt8In {
		return nil
	}
	q := &Int8{In: in, Out: out, groups: (in + 3) / 4, scales: make([]float32, (out+15)/16*16), sums: make([]int32, (out+15)/16*16)}
	q.panels = make([]int8, (out+15)/16*16*4*q.groups)
	for o := range out {
		row := w[o*in : (o+1)*in]
		var top float32
		for _, v := range row {
			top = max(top, v, -v)
		}
		if top-top != 0 {
			return nil
		}
		if top < 1e-30 {
			continue // zeros
		}
		q.scales[o] = top / 127
		panel := q.panels[o/16*64*q.groups:]
		for i := range in {
			v := int32(math.Round(float64(row[at(i)]) / float64(q.scales[o])))
			v = min(max(v, -127), 127)
			q.sums[o] += v
			panel[i/4*64+o%16*4+i%4] = int8(v)
		}
	}
	return q
}

// panel returns the weights of outputs 16·i to 16·i+15.
func (q *Int8) panel(i int) []int8 { return q.panels[i*64*q.groups : (i+1)*64*q.groups] }

// steps tells how values were rounded: x ≈ (v - zero)·size.
type steps struct {
	size  float32
	zero  int32
	valid bool // false if a value is not finite
}

// measure returns steps for the values x, so that 0 is hit exactly.
func measure(x []float32) steps {
	var low, high float32
	if n := len(x) / 16 * 16; int8Vector && n > 0 {
		var odd uint32
		if low, high, odd = measure16(&x[0], n); odd != 0 {
			return steps{}
		}
		x = x[n:]
	}
	for _, v := range x {
		low, high = min(low, v), max(high, v) // NaN stays NaN
	}
	size := (high - low) / 127
	if size-size != 0 {
		return steps{}
	}
	if size < 1e-30 {
		return steps{size: 1, valid: true}
	}
	return steps{size: size, zero: int32(-low/size + 0.5), valid: true}
}

// round writes x as integers to dst.
func (s steps) round(dst []uint8, x []float32) {
	inverse, zero := 1/s.size, float32(s.zero)+0.5
	dst = dst[:len(x)]
	if n := len(x) / 16 * 16; int8Vector && n > 0 {
		round16(&dst[0], &x[0], n, inverse, zero)
		dst, x = dst[n:], x[n:]
	}
	for i, v := range x {
		// The conversion keeps processors from rounding the product and the sum at once.
		n := int32(float32(v*inverse) + zero)
		dst[i] = uint8(min(max(n, 0), 127))
	}
}

// finish turns the sums of 16 outputs into values. add has 16 values too.
func (q *Int8) finish(y *[16]float32, c *[16]int32, panel int, s steps, add *[16]float32) {
	sums, scales := (*[16]int32)(q.sums[16*panel:]), (*[16]float32)(q.scales[16*panel:])
	if int8Vector {
		finish16(&y[0], &c[0], &sums[0], &scales[0], &add[0], s.zero, s.size)
		return
	}
	for o, v := range c {
		scale := s.size * scales[o]
		y[o] = float32(float32(v-s.zero*sums[o])*scale) + add[o]
	}
}

// bias returns the values for 16 outputs, or zeros.
func (q *Int8) bias(b []float32, panel int) (add [16]float32) {
	if b != nil {
		copy(add[:], b[16*panel:q.Out])
	}
	return add
}

// tile computes the sums for up to 4 rows of a and one panel.
func (q *Int8) tile(c *[64]int32, a []uint8, as, rows int, panel []int8) {
	if rows == 4 && int8Tile(&c[0], &a[0], as, &panel[0], q.groups, 4) {
		return
	}
	for r := range rows {
		c, a := (*[16]int32)(c[16*r:]), a[r*as:]
		if int8Tile(&c[0], &a[0], as, &panel[0], q.groups, 1) {
			continue
		}
		clear(c[:])
		for g := range q.groups {
			x := a[4*g : 4*g+4]
			x0, x1, x2, x3 := int32(x[0]), int32(x[1]), int32(x[2]), int32(x[3])
			w := panel[64*g : 64*g+64]
			for o := range c {
				v := w[4*o : 4*o+4]
				c[o] += x0*int32(v[0]) + x1*int32(v[1]) + x2*int32(v[2]) + x3*int32(v[3])
			}
		}
	}
}

// space is memory for the integers of one goroutine.
type space struct{ image, rows, line []uint8 }

var spaces = sync.Pool{New: func() any { return new(space) }}

func grow(b []uint8, n int) []uint8 {
	if cap(b) < n {
		return make([]uint8, n)
	}
	return b[:n]
}

// LinearInt8 is Linear with integers: y = x·wᵀ + b for m rows. b may be nil.
func LinearInt8(run Workers, y, x []float32, w *Int8, b []float32, m int) {
	cost := w.In * w.Out / 4
	if run.Serial(m, cost) {
		linearInt8(y, x, w, b, m)
		return
	}
	run.Do(m, cost, func(lo, hi int) {
		linearInt8(y[lo*w.Out:hi*w.Out], x[lo*w.In:hi*w.In], w, b, hi-lo)
	})
}

func linearInt8(y, x []float32, w *Int8, b []float32, m int) {
	s := spaces.Get().(*space)
	defer spaces.Put(s)
	wide := 4 * w.groups
	s.rows = grow(s.rows, 4*wide)
	clear(s.rows)
	var c [64]int32
	for i := 0; i < m; i += 4 {
		rows := min(4, m-i)
		var how [4]steps
		for r := range rows {
			in := x[(i+r)*w.In : (i+r+1)*w.In]
			if how[r] = measure(in); how[r].valid {
				how[r].round(s.rows[r*wide:], in)
			}
		}
		for p := 0; p*16 < w.Out; p++ {
			w.tile(&c, s.rows, wide, rows, w.panel(p))
			from, to, add := 16*p, min(16*p+16, w.Out), w.bias(b, p)
			for r := range rows {
				row, sums := y[(i+r)*w.Out+from:(i+r)*w.Out+to], (*[16]int32)(c[16*r:])
				switch {
				case !how[r].valid:
					fill(row, float32(math.NaN()))
				case len(row) == 16:
					w.finish((*[16]float32)(row), sums, p, how[r], &add)
				default:
					var all [16]float32
					w.finish(&all, sums, p, how[r], &add)
					copy(row, all[:])
				}
			}
		}
	}
}

func fill(x []float32, v float32) {
	for i := range x {
		x[i] = v
	}
}

// NewConvInt8 rounds the filters [OutC, InC, Size, Size] of a convolution.
func NewConvInt8(w []float32, outC, inC, size int) *Int8 {
	// All channels of a pixel lie side by side.
	return NewInt8(w, outC, inC*size*size, func(i int) int { return i%inC*size*size + i/inC })
}

// Conv2DInt8 is Conv2D with integers for one image.
func Conv2DInt8(run Workers, c Conv, y, x []float32, w *Int8, b []float32) {
	s := spaces.Get().(*space)
	defer spaces.Put(s)
	how := measure(x)
	if !how.valid {
		fill(y, float32(math.NaN()))
		return
	}
	// The image as integers with its border, all channels of a pixel side by side.
	height, width := c.H+2*c.Pad, (c.W+2*c.Pad)*c.InC
	s.image = grow(s.image, height*width)
	if c.Pad > 0 {
		zero := uint8(how.zero)
		for i := range s.image {
			s.image[i] = zero
		}
	}
	s.line = grow(s.line, c.W)
	for ch := range c.InC {
		for row := range c.H {
			how.round(s.line, x[(ch*c.H+row)*c.W:][:c.W])
			dst := s.image[(row+c.Pad)*width+c.Pad*c.InC+ch:]
			for i, v := range s.line {
				dst[i*c.InC] = v
			}
		}
	}
	outH, outW := c.OutH(), c.OutW()
	positions := outH * outW
	// As many positions at a time as fit in the second cache together with the filters.
	wide := 4 * w.groups
	block := min(max(32<<10/wide/4*4, 4), positions)
	blocks := (positions + block - 1) / block
	image := s.image
	work := func(lo, hi int) {
		s := spaces.Get().(*space)
		defer spaces.Put(s)
		s.rows = grow(s.rows, block*wide)
		clear(s.rows)
		for at := lo; at < hi; at++ {
			from, to := at*block, min((at+1)*block, positions)
			conv8(c, y, image, width, s.rows, w, b, how, from, to)
		}
	}
	if run.Serial(blocks, block*w.In*w.Out/4) {
		work(0, blocks)
		return
	}
	run.Do(blocks, block*w.In*w.Out/4, work)
}

// conv8 computes the positions from to to.
func conv8(c Conv, y []float32, image []uint8, width int, rows []uint8, w *Int8, b []float32, how steps, from, to int) {
	outW, wide, long := c.OutW(), 4*w.groups, c.Size*c.InC
	positions := c.OutH() * outW
	for p := from; p < to; p++ {
		dst := rows[(p-from)*wide:][:w.In]
		src := p/outW*c.Stride*width + p%outW*c.Stride*c.InC
		for k := range c.Size {
			copy(dst[k*long:(k+1)*long], image[src+k*width:])
		}
	}
	var sums [64]int32
	var done [4][16]float32
	for o := 0; o < w.Out; o += 16 {
		panel, outs, add := w.panel(o/16), min(16, w.Out-o), w.bias(b, o/16)
		for p := from; p < to; p += 4 {
			n := min(4, to-p)
			w.tile(&sums, rows[(p-from)*wide:], wide, n, panel)
			for r := range n {
				w.finish(&done[r], (*[16]int32)(sums[16*r:]), o/16, how, &add)
			}
			for q := range outs {
				dst := y[(o+q)*positions+p:][:n]
				for r := range dst {
					dst[r] = done[r][q]
				}
			}
		}
	}
}

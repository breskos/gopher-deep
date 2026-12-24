package kernels

import "math"

// small8 keeps the keys and values of a KeyCache in 8 bits: every row of a head has one scale
// and d whole numbers from -127 to 127, a quarter of the memory of float32.
type small8 struct {
	keys, values   [][]int8
	kScale, vScale [][]float32
}

// smallBlock is the number of rows that attention turns back into float32 at a time, so that
// they stay in the fast memory of the processor.
const smallBlock = 128

// Use8Bits keeps the keys and values in 8 bits from now on, which needs a quarter of the
// memory and changes the results of attention in about the third digit. The cache must be
// empty; Use8Bits returns false if it is not.
func (c *KeyCache) Use8Bits() bool {
	if c.n > 0 {
		return false
	}
	c.keys, c.values, c.small = nil, nil, &small8{}
	return true
}

// Bits returns 8 for a cache of Use8Bits, else 32.
func (c *KeyCache) Bits() int {
	if c.small != nil {
		return 8
	}
	return 32
}

// Clone returns a copy of the first n steps. It returns false for a cache that a device
// keeps.
func (c *KeyCache) Clone(n int) (KeyCache, bool) {
	n = min(max(n, 0), c.n)
	if c.card != nil && c.n > 0 {
		return KeyCache{}, false
	}
	out, d := KeyCache{n: n, d: c.d}, c.d
	copyHeads := func(rows [][]float32, per int) [][]float32 {
		if rows == nil {
			return nil
		}
		out := make([][]float32, len(rows))
		for h, r := range rows {
			out[h] = append([]float32(nil), r[:n*per]...)
		}
		return out
	}
	if c.small == nil {
		out.keys, out.values = copyHeads(c.keys, d), copyHeads(c.values, d)
		return out, true
	}
	s := &small8{kScale: copyHeads(c.small.kScale, 1), vScale: copyHeads(c.small.vScale, 1)}
	if c.small.keys != nil {
		s.keys, s.values = make([][]int8, len(c.small.keys)), make([][]int8, len(c.small.keys))
		for h := range c.small.keys {
			s.keys[h] = append([]int8(nil), c.small.keys[h][:n*d]...)
			s.values[h] = append([]int8(nil), c.small.values[h][:n*d]...)
		}
	}
	out.small = s
	return out, true
}

func (s *small8) bytes() (n int) {
	for h := range s.keys {
		n += cap(s.keys[h]) + cap(s.values[h]) + 4*(cap(s.kScale[h])+cap(s.vScale[h]))
	}
	return n
}

// add appends rows [steps, size] after the first past.
func (s *small8) add(past, d, size int, k, v []float32) {
	if s.keys == nil {
		heads := size / d
		s.keys, s.values = make([][]int8, heads), make([][]int8, heads)
		s.kScale, s.vScale = make([][]float32, heads), make([][]float32, heads)
	}
	for h := range s.keys {
		for _, p := range []struct {
			to    *[]int8
			scale *[]float32
			from  []float32
		}{{&s.keys[h], &s.kScale[h], k}, {&s.values[h], &s.vScale[h], v}} {
			*p.to, *p.scale = (*p.to)[:past*d], (*p.scale)[:past]
			for o := h * d; o < len(p.from); o += size {
				row := p.from[o : o+d]
				top := float32(0)
				for _, x := range row {
					top = max(top, float32(math.Abs(float64(x))))
				}
				scale := top / 127
				inv := float32(0)
				if scale > 0 {
					inv = 1 / scale
				}
				for _, x := range row {
					*p.to = append(*p.to, int8(math.Round(float64(x*inv))))
				}
				*p.scale = append(*p.scale, scale)
			}
		}
	}
}

// back turns rows [first, first+n) of a head back into float32.
func back(dst []float32, rows []int8, scales []float32, first, n, d int) {
	for r := range n {
		scale := scales[first+r]
		src, out := rows[(first+r)*d:(first+r+1)*d], dst[r*d:(r+1)*d]
		for i, x := range src {
			out[i] = float32(x) * scale
		}
	}
}

// scores computes w [steps, keys] = qh [steps, d] · keys of head hᵀ, a block of rows at a time.
func (s *small8) scores(w, qh, scratch []float32, h, steps, keys, d int) {
	block, part := scratch[:smallBlock*d], scratch[smallBlock*d:smallBlock*(d+steps)]
	for first := 0; first < keys; first += smallBlock {
		n := min(smallBlock, keys-first)
		back(block, s.keys[h], s.kScale[h], first, n, d)
		part := part[:steps*n]
		clear(part)
		MatMulT(part, qh, block[:n*d], steps, n, d)
		for i := range steps {
			copy(w[i*keys+first:i*keys+first+n], part[i*n:(i+1)*n])
		}
	}
}

// mix adds w [steps, keys] · values of head h to yh [steps, d], a block of rows at a time.
func (s *small8) mix(yh, w, scratch []float32, h, steps, keys, d int) {
	block, part := scratch[:smallBlock*d], scratch[smallBlock*d:smallBlock*(d+steps)]
	for first := 0; first < keys; first += smallBlock {
		n := min(smallBlock, keys-first)
		back(block, s.values[h], s.vScale[h], first, n, d)
		part := part[:steps*n]
		for i := range steps {
			copy(part[i*n:(i+1)*n], w[i*keys+first:i*keys+first+n])
		}
		MatMul(yh, part, block[:n*d], steps, n, d)
	}
}

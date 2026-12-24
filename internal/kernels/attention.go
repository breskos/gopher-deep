package kernels

import (
	"math"
	"sync"
)

// Attention describes multi-head attention for one sample: Steps queries look
// at Keys keys and values, all rows of Size values that are divided among the
// heads. If Causal is set, a query sees only keys up to its own position; the
// first Past keys come before the first query. Keys for which Ignore is true are
// seen by nobody.
//
// With KeyHeads, there are fewer heads of keys and values than of queries, and
// neighboring heads share them. Zero means as many. Size belongs to the queries.
//
// With Window and Causal, a query sees only the last Window keys up to its own. Scale
// multiplies the scores instead of 1/sqrt(Size/Heads) if it is not zero.
type Attention struct {
	Steps, Keys, Size, Heads int
	KeyHeads                 int
	Causal                   bool
	Past                     int
	Ignore                   []bool // nil or one value per key
	Window                   int
	Scale                    float64
}

// scale returns the factor of the scores for heads of d values.
func (a Attention) scale(d int) float64 {
	if a.Scale != 0 {
		return a.Scale
	}
	return 1 / math.Sqrt(float64(d))
}

// share returns the head of the keys and values for head h, and the size of a row of them.
func (a Attention) share(h int) (head, size int) {
	if a.KeyHeads == 0 {
		return h, a.Size
	}
	return h * a.KeyHeads / a.Heads, a.Size / a.Heads * a.KeyHeads
}

// KeySize returns the length of a row of keys or values.
func (a Attention) KeySize() int {
	_, size := a.share(0)
	return size
}

// Weights returns the number of attention weights, [Heads, Steps, Keys].
func (a Attention) Weights() int { return a.Heads * a.Steps * a.Keys }

// Scratch returns the size of the memory that Forward and Backward need.
func (a Attention) Scratch() (forward, grad int) {
	d := a.Size / a.Heads
	forward = (2*a.Steps + 2*a.Keys) * d
	return forward, forward + 2*a.Steps*a.Keys
}

// Work returns the approximate number of multiply-adds for one sample.
func (a Attention) Work() int { return 2 * a.Steps * a.Keys * a.Size }

// head copies the columns of one head of x [rows, size] to dst [rows, d].
func head[T Float](dst, x []T, h, d, size int) {
	for i, o := 0, h*d; o < len(x); i, o = i+d, o+size {
		copy(dst[i:i+d], x[o:o+d])
	}
}

// addHead is the reverse of head: it adds src to the columns of one head.
func addHead[T Float](x, src []T, h, d, size int) {
	for i, o := 0, h*d; o < len(x); i, o = i+d, o+size {
		Axpy(1, src[i:i+d], x[o:o+d])
	}
}

// cut takes n values off the front of scratch.
func cut[T Float](scratch *[]T, n int) []T {
	s := (*scratch)[:n:n]
	*scratch = (*scratch)[n:]
	return s
}

// AttentionForward computes y = softmax(q·kᵀ / sqrt(d))·v for every head and
// keeps the weights for the gradients.
func AttentionForward[T Float](a Attention, y, q, k, v, weights, scratch []T) {
	d, n := a.Size/a.Heads, a.Steps*a.Keys
	qh, yh := cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d)
	kh, vh := cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	scale := T(a.scale(d))
	clear(y)
	for h := range a.Heads {
		w := weights[h*n : (h+1)*n]
		head(qh, q, h, d, a.Size)
		keyHead, keySize := a.share(h)
		head(kh, k, keyHead, d, keySize)
		head(vh, v, keyHead, d, keySize)
		for i := range qh {
			qh[i] *= scale
		}
		clear(w)
		shapedMatMulT(w, qh, kh, a.Steps, a.Keys, d)
		for i := range a.Steps {
			row := w[i*a.Keys : (i+1)*a.Keys]
			first, seen := a.span(i)
			var ignore []bool
			if a.Ignore != nil {
				ignore = a.Ignore[first:seen]
			}
			if hide(row[first:seen], ignore) {
				seen = first // nothing to look at
			} else {
				Softmax(row[first:seen], row[first:seen], seen-first)
			}
			clear(row[:first])
			clear(row[seen:])
		}
		clear(yh)
		shapedMatMul(yh, w, vh, a.Steps, a.Keys, d)
		addHead(y, yh, h, d, a.Size)
	}
}

// hide sets the scores of ignored keys to minus infinity, which the softmax turns
// into zero. It reports whether no key is left.
func hide[T Float](row []T, ignore []bool) bool {
	if ignore == nil {
		return false
	}
	left := false
	for k := range row {
		if ignore[k] {
			row[k] = T(math.Inf(-1))
		} else {
			left = true
		}
	}
	return !left
}

// span returns the keys that query i may look at, from first to seen.
func (a Attention) span(i int) (first, seen int) {
	if !a.Causal {
		return 0, a.Keys
	}
	seen = min(a.Past+i+1, a.Keys)
	if a.Window > 0 {
		first = max(seen-a.Window, 0)
	}
	return first, seen
}

// AttentionBackward adds the gradients of AttentionForward. gq, gk and gv may
// be nil.
func AttentionBackward[T Float](a Attention, gq, gk, gv, gy, q, k, v, weights, scratch []T) {
	d, n := a.Size/a.Heads, a.Steps*a.Keys
	gyh, other := cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d)
	keys, sum := cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	gw, turned := cut(&scratch, n), cut(&scratch, n)
	scale := T(a.scale(d))
	for h := range a.Heads {
		w := weights[h*n : (h+1)*n]
		keyHead, keySize := a.share(h)
		head(gyh, gy, h, d, a.Size)
		if gv != nil { // gv += wᵀ·gy
			Transpose(turned, w, a.Steps, a.Keys)
			clear(sum)
			MatMul(sum, turned, gyh, a.Keys, a.Steps, d)
			addHead(gv, sum, keyHead, d, keySize)
		}
		if gq == nil && gk == nil {
			continue
		}
		// The gradient of the scores before the softmax goes to gw.
		head(keys, v, keyHead, d, keySize)
		clear(turned)
		MatMulT(turned, gyh, keys, a.Steps, a.Keys, d)
		clear(gw)
		for i := range a.Steps {
			first, seen := a.span(i)
			o := i * a.Keys
			SoftmaxGrad(gw[o+first:o+seen], turned[o+first:o+seen], w[o+first:o+seen], seen-first)
		}
		for i := range gw {
			gw[i] *= scale
		}
		if gq != nil { // gq += gw·k
			head(keys, k, keyHead, d, keySize)
			clear(other)
			MatMul(other, gw, keys, a.Steps, a.Keys, d)
			addHead(gq, other, h, d, a.Size)
		}
		if gk != nil { // gk += gwᵀ·q
			head(other, q, h, d, a.Size)
			Transpose(turned, gw, a.Steps, a.Keys)
			clear(sum)
			MatMul(sum, turned, other, a.Keys, a.Steps, d)
			addHead(gk, sum, keyHead, d, keySize)
		}
	}
}

// LayerNorm normalizes every row of n values of x to mean 0 and deviation 1,
// then multiplies by gain and adds shift. e is added to the variance.
func LayerNorm[T Float](y, x, gain, shift []T, n int, e float64) {
	for o := 0; o < len(x); o += n {
		row, out := x[o:o+n], y[o:o+n]
		mean, inv := normOf(row, e)
		for i, v := range row {
			out[i] = (v-mean)*inv*gain[i] + shift[i]
		}
	}
}

// normOf returns the mean and one divided by the deviation of a row.
func normOf[T Float](row []T, e float64) (mean, inv T) {
	m := Sum(row) / float64(len(row))
	var q float64
	for _, v := range row {
		d := float64(v) - m
		q += d * d
	}
	return T(m), T(1 / math.Sqrt(q/float64(len(row))+e))
}

// LayerNormGrad adds the gradients of LayerNorm. gx, gg and gs may be nil.
func LayerNormGrad[T Float](gx, gg, gs, gy, x, gain []T, n int, e float64) {
	for o := 0; o < len(x); o += n {
		row, g := x[o:o+n], gy[o:o+n]
		mean, inv := normOf(row, e)
		var sum, dot float64 // of the gradient, and of it with the normalized row
		for i, v := range row {
			z, d := (v-mean)*inv, g[i]*gain[i]
			sum += float64(d)
			dot += float64(d) * float64(z)
			if gg != nil {
				gg[i] += g[i] * z
			}
			if gs != nil {
				gs[i] += g[i]
			}
		}
		if gx == nil {
			continue
		}
		a, b := T(sum/float64(n)), T(dot/float64(n))
		dst := gx[o : o+n]
		for i, v := range row {
			dst[i] += inv * (g[i]*gain[i] - a - b*(v-mean)*inv)
		}
	}
}

// RMSNorm divides every row of n values of x by the square root of their mean square and
// multiplies by gain. e is added to the mean.
func RMSNorm[T Float](y, x, gain []T, n int, e float64) {
	for o := 0; o < len(x); o += n {
		row, out := x[o:o+n], y[o:o+n]
		inv := T(1 / math.Sqrt(squares(row)/float64(n)+e))
		for i, v := range row {
			out[i] = v * inv * gain[i]
		}
	}
}

func squares[T Float](x []T) (sum float64) {
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	return sum
}

// RMSNormGrad adds the gradients of RMSNorm. gx and gg may be nil.
func RMSNormGrad[T Float](gx, gg, gy, x, gain []T, n int, e float64) {
	for o := 0; o < len(x); o += n {
		row, g := x[o:o+n], gy[o:o+n]
		inv := T(1 / math.Sqrt(squares(row)/float64(n)+e))
		var dot float64
		for i, v := range row {
			if gg != nil {
				gg[i] += g[i] * v * inv
			}
			dot += float64(g[i]) * float64(gain[i]) * float64(v)
		}
		if gx == nil {
			continue
		}
		f, dst := T(dot/float64(n))*inv*inv*inv, gx[o:o+n]
		for i, v := range row {
			dst[i] += g[i]*gain[i]*inv - v*f
		}
	}
}

// Angles holds the cosine and sine for the turns of a rotary position embedding: for
// every step one pair per pair of neighboring values of a head.
type Angles struct {
	first, pairs int
	speeds       []float64
	turns        []float32 // cos, sin
}

// RotarySpeeds returns by how much every pair of the d values of a head turns from one step
// to the next: base^(-2i/d). The usual base is 10000.
func RotarySpeeds(d int, base float64) []float64 {
	s := make([]float64, d/2)
	for i := range s {
		s[i] = math.Pow(base, -float64(2*i)/float64(d))
	}
	return s
}

// NewAngles computes the turns for steps from first on.
func NewAngles(first, steps int, speeds []float64) *Angles {
	a := &Angles{pairs: len(speeds), speeds: speeds}
	a.Move(first, steps)
	return a
}

// Move computes the turns for other steps and reuses the memory.
func (a *Angles) Move(first, steps int) {
	a.first = first
	if n := 2 * a.pairs * steps; cap(a.turns) < n {
		a.turns = make([]float32, n)
	} else {
		a.turns = a.turns[:n]
	}
	for s := range steps {
		row := a.turns[2*a.pairs*s:]
		for p, speed := range a.speeds {
			sin, cos := math.Sincos(float64(first+s) * speed)
			row[2*p], row[2*p+1] = float32(cos), float32(sin)
		}
	}
}

// Steps returns the number of steps.
func (a *Angles) Steps() int { return len(a.turns) / max(2*a.pairs, 1) }

// Pairs returns the number of pairs of a head.
func (a *Angles) Pairs() int { return a.pairs }

// Of returns the cosine and sine of every pair for step s.
func (a *Angles) Of(s int) []float32 { return a.turns[2*a.pairs*s : 2*a.pairs*(s+1)] }

// Rotate turns every pair of neighboring values of x [steps, size] by an angle
// that grows with the position of the step and is different for every pair of a
// head, known as rotary position embedding. back turns in the other direction, which
// is also the gradient.
func Rotate[T Float](y, x []T, size int, a *Angles, back bool) {
	d := 2 * a.pairs
	for s := 0; s*size < len(x); s++ {
		turns := a.Of(s)
		for h := s * size; h < (s+1)*size; h += d {
			from, to := x[h:h+d], y[h:h+d]
			for p := 0; p+1 < len(turns); p += 2 {
				c, s := T(turns[p]), T(turns[p+1])
				if back {
					s = -s
				}
				a, b := from[p], from[p+1]
				to[p] += a*c - b*s
				to[p+1] += a*s + b*c
			}
		}
	}
}

// KeyCache keeps the keys and values of earlier steps, so that attention needs to compute
// only the new ones. Those of a head lie next to each other.
type KeyCache struct {
	n            int // steps
	keys, values [][]float32
	card         any     // the keys and values on a device, see CardOf
	small        *small8 // keys and values in 8 bits instead of keys and values, see Use8Bits
	d            int     // values per head
}

// Len returns the number of steps.
func (c *KeyCache) Len() int { return c.n }

// Cut forgets all steps but the first n.
func (c *KeyCache) Cut(n int) {
	c.n = min(c.n, max(n, 0))
}

// Bytes returns the size of the memory.
func (c *KeyCache) Bytes() (n int) {
	if c.small != nil {
		return c.small.bytes()
	}
	for h := range c.keys {
		n += 4 * (cap(c.keys[h]) + cap(c.values[h]))
	}
	return n
}

// add appends new rows of keys and values [steps, KeySize].
func (c *KeyCache) add(a Attention, k, v []float32) {
	d, size := a.Size/a.Heads, a.KeySize()
	c.d = d
	if c.small != nil {
		c.small.add(c.n, d, size, k, v)
		c.n += len(k) / size
		return
	}
	if c.keys == nil {
		c.keys, c.values = make([][]float32, size/d), make([][]float32, size/d)
	}
	for h := range c.keys {
		for _, s := range []struct {
			to   *[]float32
			from []float32
		}{{&c.keys[h], k}, {&c.values[h], v}} {
			*s.to = (*s.to)[:c.n*d]
			for o := h * d; o < len(s.from); o += size {
				*s.to = append(*s.to, s.from[o:o+d]...)
			}
		}
	}
	c.n += len(k) / size
}

// AttentionCached computes y [steps, Size] for new queries q that see all steps of the cache
// and the new keys k and values v up to their own, which it adds to the cache.
func AttentionCached(run Workers, a Attention, y, q, k, v []float32, c *KeyCache) {
	past := c.n
	c.add(a, k, v)
	d, keys := a.Size/a.Heads, c.n
	scale := float32(a.scale(d))
	extra := 0
	if c.small != nil {
		extra = smallBlock * (d + a.Steps)
	}
	work := func(lo, hi int) {
		s := keySpaces.Get().(*[]float32)
		defer keySpaces.Put(s)
		if n := a.Steps*(2*d+keys) + extra; cap(*s) < n {
			*s = make([]float32, n+n/2)
		}
		scratch := (*s)[:cap(*s)]
		qh, yh := cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d)
		w := cut(&scratch, a.Steps*keys)
		for h := lo; h < hi; h++ {
			head(qh, q, h, d, a.Size)
			for i := range qh {
				qh[i] *= scale
			}
			from, _ := a.share(h)
			clear(w)
			if c.small != nil {
				c.small.scores(w, qh, scratch, from, a.Steps, keys, d)
			} else {
				shapedMatMulT(w, qh, c.keys[from][:keys*d], a.Steps, keys, d)
			}
			for i := range a.Steps {
				row := w[i*keys : (i+1)*keys]
				seen, first := past+i+1, 0
				if a.Window > 0 {
					first = max(seen-a.Window, 0)
				}
				Softmax(row[first:seen], row[first:seen], seen-first)
				clear(row[:first])
				clear(row[seen:])
			}
			clear(yh)
			if c.small != nil {
				c.small.mix(yh, w, scratch, from, a.Steps, keys, d)
			} else {
				shapedMatMul(yh, w, c.values[from][:keys*d], a.Steps, keys, d)
			}
			for i, o := 0, h*d; o < len(y); i, o = i+d, o+a.Size {
				copy(y[o:o+d], yh[i:i+d])
			}
		}
	}
	if cost := a.Steps * keys * d; run.Serial(a.Heads, cost) {
		work(0, a.Heads)
	} else {
		run.DoSoon(a.Heads, cost, work)
	}
}

var keySpaces = sync.Pool{New: func() any { return new([]float32) }}

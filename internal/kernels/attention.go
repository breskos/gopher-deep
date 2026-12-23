package kernels

import "math"

// Attention describes multi-head attention for one sample: Steps queries look
// at Keys keys and values, all rows of Size values that are divided among the
// heads. If Causal is set, a query sees only keys up to its own position; the
// first Past keys come before the first query. Keys for which Ignore is true are
// seen by nobody.
type Attention struct {
	Steps, Keys, Size, Heads int
	Causal                   bool
	Past                     int
	Ignore                   []bool // nil or one value per key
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
	scale := T(1 / math.Sqrt(float64(d)))
	clear(y)
	for h := range a.Heads {
		w := weights[h*n : (h+1)*n]
		head(qh, q, h, d, a.Size)
		head(kh, k, h, d, a.Size)
		head(vh, v, h, d, a.Size)
		for i := range qh {
			qh[i] *= scale
		}
		clear(w)
		MatMulT(w, qh, kh, a.Steps, a.Keys, d)
		for i := range a.Steps {
			row := w[i*a.Keys : (i+1)*a.Keys]
			seen := a.seen(i)
			if hide(row[:seen], a.Ignore) {
				seen = 0 // nothing to look at
			} else {
				Softmax(row[:seen], row[:seen], seen)
			}
			clear(row[seen:])
		}
		clear(yh)
		MatMul(yh, w, vh, a.Steps, a.Keys, d)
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

// seen returns the number of keys that query i may look at.
func (a Attention) seen(i int) int {
	if a.Causal {
		return min(a.Past+i+1, a.Keys)
	}
	return a.Keys
}

// AttentionBackward adds the gradients of AttentionForward. gq, gk and gv may
// be nil.
func AttentionBackward[T Float](a Attention, gq, gk, gv, gy, q, k, v, weights, scratch []T) {
	d, n := a.Size/a.Heads, a.Steps*a.Keys
	gyh, other := cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d)
	keys, sum := cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	gw, turned := cut(&scratch, n), cut(&scratch, n)
	scale := T(1 / math.Sqrt(float64(d)))
	for h := range a.Heads {
		w := weights[h*n : (h+1)*n]
		head(gyh, gy, h, d, a.Size)
		if gv != nil { // gv += wᵀ·gy
			Transpose(turned, w, a.Steps, a.Keys)
			clear(sum)
			MatMul(sum, turned, gyh, a.Keys, a.Steps, d)
			addHead(gv, sum, h, d, a.Size)
		}
		if gq == nil && gk == nil {
			continue
		}
		// The gradient of the scores before the softmax goes to gw.
		head(keys, v, h, d, a.Size)
		clear(turned)
		MatMulT(turned, gyh, keys, a.Steps, a.Keys, d)
		clear(gw)
		for i := range a.Steps {
			o, seen := i*a.Keys, a.seen(i)
			SoftmaxGrad(gw[o:o+seen], turned[o:o+seen], w[o:o+seen], seen)
		}
		for i := range gw {
			gw[i] *= scale
		}
		if gq != nil { // gq += gw·k
			head(keys, k, h, d, a.Size)
			clear(other)
			MatMul(other, gw, keys, a.Steps, a.Keys, d)
			addHead(gq, other, h, d, a.Size)
		}
		if gk != nil { // gk += gwᵀ·q
			head(other, q, h, d, a.Size)
			Transpose(turned, gw, a.Steps, a.Keys)
			clear(sum)
			MatMul(sum, turned, other, a.Keys, a.Steps, d)
			addHead(gk, sum, h, d, a.Size)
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

// Rotate turns every pair of neighboring values of x [steps, size] by an angle
// that grows with the position of the step and is different for every pair of a
// head, known as rotary position embedding. first is the position of the first
// step. back turns in the other direction, which is also the gradient.
func Rotate[T Float](y, x []T, size, heads, first int, back bool) {
	d := size / heads
	for o := 0; o < len(x); o += size {
		position := float64(first + o/size)
		for p := 0; p+1 < d; p += 2 {
			sin, cos := math.Sincos(position * math.Pow(10000, -float64(p)/float64(d)))
			if back {
				sin = -sin
			}
			s, c := T(sin), T(cos)
			for h := o + p; h < o+size; h += d {
				a, b := x[h], x[h+1]
				y[h] += a*c - b*s
				y[h+1] += a*s + b*c
			}
		}
	}
}

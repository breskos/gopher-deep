package kernels

import "math"

// NormEps keeps the division by the deviation away from zero.
const NormEps = 1e-5

// Moments computes mean and variance of every channel of x [n, c, size].
func Moments[T Float](mean, variance, x []T, n, c, size int) {
	count := float64(n * size)
	for ch := range c {
		var s, q float64
		for i := range n {
			s += Sum(x[(i*c+ch)*size : (i*c+ch+1)*size])
		}
		m := s / count
		for i := range n {
			for _, v := range x[(i*c+ch)*size : (i*c+ch+1)*size] {
				d := float64(v) - m
				q += d * d
			}
		}
		mean[ch], variance[ch] = T(m), T(q/count)
	}
}

// BatchNorm computes y = (x - mean) / sqrt(variance) · gain + shift for every
// channel of x [n, c, size].
func BatchNorm[T Float](y, x, mean, variance, gain, shift []T, n, c, size int) {
	for ch := range c {
		scale := gain[ch] / T(math.Sqrt(float64(variance[ch])+NormEps))
		offset := shift[ch] - mean[ch]*scale
		for i := range n {
			o := (i*c + ch) * size
			dst := y[o : o+size]
			for j, v := range x[o : o+size] {
				dst[j] = v*scale + offset
			}
		}
	}
}

// BatchNormGrad adds the gradients of BatchNorm. If batch is true, mean and
// variance were computed from x itself, and the gradient flows through them as
// well. gx, gg and gs may be nil.
func BatchNormGrad[T Float](gx, gg, gs, gy, x, mean, variance, gain []T, n, c, size int, batch bool) {
	count := float64(n * size)
	for ch := range c {
		inv := 1 / math.Sqrt(float64(variance[ch])+NormEps)
		m := float64(mean[ch])
		var sum, dot float64 // of gy, and of gy with the normalized x
		for i := range n {
			o := (i*c + ch) * size
			for j, g := range gy[o : o+size] {
				sum += float64(g)
				dot += float64(g) * (float64(x[o+j]) - m) * inv
			}
		}
		if gg != nil {
			gg[ch] += T(dot)
		}
		if gs != nil {
			gs[ch] += T(sum)
		}
		if gx == nil {
			continue
		}
		scale := float64(gain[ch]) * inv
		if !batch {
			sum, dot = 0, 0
		}
		a, b := T(scale), T(scale*sum/count)
		slope := T(scale * dot / count * inv)
		for i := range n {
			o := (i*c + ch) * size
			dst := gx[o : o+size]
			for j, g := range gy[o : o+size] {
				dst[j] += a*g - b - slope*(x[o+j]-mean[ch])
			}
		}
	}
}

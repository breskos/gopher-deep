package kernels

import "math"

// NormEps keeps the division by the deviation away from zero.
const NormEps = 1e-5

// Moments computes mean and variance of every channel of x [n, c, size].
func Moments[T Float](mean, variance, x []T, n, c, size int) {
	for ch := range c {
		m, q := channelMoments(x, ch, n, c, size)
		mean[ch], variance[ch] = T(m), T(q/float64(n*size))
	}
}

// channelMoments returns the mean of a channel and the sum of the squared
// differences from it.
func channelMoments[T Float](x []T, ch, n, c, size int) (m, q float64) {
	for i := range n {
		m += Sum(x[(i*c+ch)*size : (i*c+ch+1)*size])
	}
	m /= float64(n * size)
	for i := range n {
		for _, v := range x[(i*c+ch)*size : (i*c+ch+1)*size] {
			d := float64(v) - m
			q += d * d
		}
	}
	return m, q
}

// PartMoments prepares the moments of several parts of a batch: c mean values,
// c sums of squared differences and the number of values per channel.
func PartMoments[T Float](own []float64, x []T, n, c, size int) {
	for ch := range c {
		own[ch], own[c+ch] = channelMoments(x, ch, n, c, size)
	}
	own[2*c] = float64(n * size)
}

// JoinMoments computes mean and variance of a batch from its parts and returns
// the number of values per channel.
func JoinMoments[T Float](mean, variance []T, parts [][]float64) (count float64) {
	c := len(mean)
	for _, p := range parts {
		count += p[2*c]
	}
	for ch := range c {
		var m, q float64
		for _, p := range parts {
			m += p[ch] * (p[2*c] / count)
		}
		for _, p := range parts {
			d := p[ch] - m
			q += p[c+ch] + p[2*c]*d*d
		}
		mean[ch], variance[ch] = T(m), T(q/count)
	}
	return count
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
// variance were computed from count values per channel, and the gradient flows
// through them as well. If x is only a part of the batch, share replaces sums
// by those of all parts; otherwise it is nil. gx, gg and gs may be nil.
func BatchNormGrad[T Float](gx, gg, gs, gy, x, mean, variance, gain []T, n, c, size, count int, batch bool, share func(sums []float64)) {
	sums := make([]float64, 2*c) // of gy, and of gy with the normalized x
	for ch := range c {
		inv := 1 / math.Sqrt(float64(variance[ch])+NormEps)
		m := float64(mean[ch])
		var sum, dot float64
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
		sums[ch], sums[c+ch] = sum, dot
	}
	if share != nil {
		share(sums)
	}
	if gx == nil {
		return
	}
	for ch := range c {
		inv := 1 / math.Sqrt(float64(variance[ch])+NormEps)
		sum, dot := sums[ch], sums[c+ch]
		scale := float64(gain[ch]) * inv
		if !batch {
			sum, dot = 0, 0
		}
		a, b := T(scale), T(scale*sum/float64(count))
		slope := T(scale * dot / float64(count) * inv)
		for i := range n {
			o := (i*c + ch) * size
			dst := gx[o : o+size]
			for j, g := range gy[o : o+size] {
				dst[j] += a*g - b - slope*(x[o+j]-mean[ch])
			}
		}
	}
}

// GroupNorm normalizes x [c, size], one sample, in groups of neighboring
// channels to mean 0 and deviation 1, then multiplies every channel by its gain
// and adds its shift.
func GroupNorm[T Float](y, x, gain, shift []T, groups int) {
	c := len(gain)
	size, n := len(x)/c, len(x)/groups
	for g := range groups {
		mean, inv := normOf(x[g*n:(g+1)*n], NormEps)
		for ch := g * c / groups; ch < (g+1)*c/groups; ch++ {
			for i := ch * size; i < (ch+1)*size; i++ {
				y[i] = (x[i]-mean)*inv*gain[ch] + shift[ch]
			}
		}
	}
}

// GroupNormGrad adds the gradients of GroupNorm. gx, gg and gs may be nil.
func GroupNormGrad[T Float](gx, gg, gs, gy, x, gain []T, groups int) {
	c := len(gain)
	size, n := len(x)/c, len(x)/groups
	for g := range groups {
		mean, inv := normOf(x[g*n:(g+1)*n], NormEps)
		var sum, dot float64 // of the gradient before gain, and with the normalized x
		for ch := g * c / groups; ch < (g+1)*c/groups; ch++ {
			var s, d float64
			for i := ch * size; i < (ch+1)*size; i++ {
				s += float64(gy[i])
				d += float64(gy[i]) * float64((x[i]-mean)*inv)
			}
			if gs != nil {
				gs[ch] += T(s)
			}
			if gg != nil {
				gg[ch] += T(d)
			}
			sum, dot = sum+s*float64(gain[ch]), dot+d*float64(gain[ch])
		}
		if gx == nil {
			continue
		}
		sum, dot = sum/float64(n), dot/float64(n)
		for ch := g * c / groups; ch < (g+1)*c/groups; ch++ {
			for i := ch * size; i < (ch+1)*size; i++ {
				gx[i] += inv * (gy[i]*gain[ch] - T(sum) - (x[i]-mean)*inv*T(dot))
			}
		}
	}
}

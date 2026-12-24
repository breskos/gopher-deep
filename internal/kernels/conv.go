package kernels

// Conv describes a 2D convolution of images with InC channels and OutC
// filters. Images are stored channel by channel, row by row.
type Conv struct {
	InC, H, W   int
	OutC, Size  int // Size is the width and height of the filters
	Stride, Pad int
}

// OutH returns the height of the result.
func (c Conv) OutH() int { return (c.H+2*c.Pad-c.Size)/c.Stride + 1 }

// OutW returns the width of the result.
func (c Conv) OutW() int { return (c.W+2*c.Pad-c.Size)/c.Stride + 1 }

func (c Conv) patch() int { return c.InC * c.Size * c.Size }

// Scratch returns the size of the scratch memory for one image that Conv2D
// and Conv2DGrad need.
func (c Conv) Scratch() (forward, grad int) {
	n := c.patch() * c.OutH() * c.OutW()
	return n, n + c.patch()*c.OutC
}

// Work returns the number of multiply-adds for one image.
func (c Conv) Work() int { return c.OutC * c.patch() * c.OutH() * c.OutW() }

// span returns the output columns whose filter column kx lies on the image.
func (c Conv) span(kx int) (from, to int) {
	// 0 <= ox·stride - pad + kx < W
	from = max(0, (c.Pad-kx+c.Stride-1)/c.Stride)
	if last := c.W - 1 + c.Pad - kx; last >= 0 {
		to = min(c.OutW(), last/c.Stride+1)
	}
	return min(from, to), to
}

// gather writes the pixels under every filter position into cols, a matrix
// with one row per filter weight and one column per position. Pixels outside
// the image are zero.
func gather[T Float](c Conv, cols, x []T) {
	outH, outW, row := c.OutH(), c.OutW(), 0
	for ch := range c.InC {
		for ky := range c.Size {
			for kx := range c.Size {
				from, to := c.span(kx)
				for oy := range outH {
					dst := cols[row : row+outW]
					row += outW
					y := oy*c.Stride - c.Pad + ky
					if y < 0 || y >= c.H {
						clear(dst)
						continue
					}
					clear(dst[:from])
					clear(dst[to:])
					src := (ch*c.H+y)*c.W + from*c.Stride - c.Pad + kx
					if c.Stride == 1 {
						copy(dst[from:to], x[src:src+to-from])
						continue
					}
					for i := from; i < to; i++ {
						dst[i] = x[src]
						src += c.Stride
					}
				}
			}
		}
	}
}

// scatter is the reverse of gather: it adds cols to the image gx.
func scatter[T Float](c Conv, gx, cols []T) {
	outH, outW, row := c.OutH(), c.OutW(), 0
	for ch := range c.InC {
		for ky := range c.Size {
			for kx := range c.Size {
				from, to := c.span(kx)
				for oy := range outH {
					src := cols[row : row+outW]
					row += outW
					y := oy*c.Stride - c.Pad + ky
					if y < 0 || y >= c.H || from == to {
						continue
					}
					dst := (ch*c.H+y)*c.W + from*c.Stride - c.Pad + kx
					if c.Stride == 1 {
						Axpy(1, src[from:to], gx[dst:dst+to-from])
						continue
					}
					for _, v := range src[from:to] {
						gx[dst] += v
						dst += c.Stride
					}
				}
			}
		}
	}
}

// plain reports whether the filters look at single pixels. The image then is the
// matrix that gather would write.
func (c Conv) plain() bool { return c.Size == 1 && c.Stride == 1 && c.Pad == 0 }

// single computes the convolution for one channel, one filter and stride 1. The products
// are added in the same order as in MatMul.
func single[T Float](c Conv, y, x, w, scratch []T) {
	if windows(c, y, x, w, scratch) {
		return
	}
	// Every filter weight adds a shifted copy of the rows.
	outH, outW := c.OutH(), c.OutW()
	for ky := range c.Size {
		for kx := range c.Size {
			from, to := c.span(kx)
			if from == to {
				continue
			}
			for oy := max(0, c.Pad-ky); oy < min(outH, c.H+c.Pad-ky); oy++ {
				src := (oy-c.Pad+ky)*c.W + from - c.Pad + kx
				Axpy(w[ky*c.Size+kx], x[src:src+to-from], y[oy*outW+from:oy*outW+to])
			}
		}
	}
}

// Conv2D computes the convolution of one image x with the filters w
// [OutC, InC, Size, Size]. b may be nil.
func Conv2D[T Float](c Conv, y, x, w, b, scratch []T) {
	positions, patch := c.OutH()*c.OutW(), c.patch()
	clear(y)
	switch {
	case c.plain():
		MatMul(y, w, x, c.OutC, patch, positions)
	case c.InC == 1 && c.OutC == 1 && c.Stride == 1:
		single(c, y, x, w, scratch)
	case c.InC == 1 && c.OutC == 1 && c.Stride == 2 && windows(c, y, x, w, scratch):
	default:
		cols := scratch[:positions*patch]
		gather(c, cols, x)
		MatMul(y, w, cols, c.OutC, patch, positions)
	}
	for o, v := range b {
		row := y[o*positions : (o+1)*positions]
		for i := range row {
			row[i] += v
		}
	}
}

// Conv2DGrad adds the gradients of Conv2D for one image. gx, gw and gb may be
// nil.
func Conv2DGrad[T Float](c Conv, gx, gw, gb, gy, x, w, scratch []T) {
	positions, patch := c.OutH()*c.OutW(), c.patch()
	cols, wT := scratch[:positions*patch], scratch[positions*patch:][:patch*c.OutC]
	if gw != nil { // gw += gy·colsᵀ
		cols := cols
		if c.plain() {
			cols = x
		} else {
			gather(c, cols, x)
		}
		MatMulT(gw, gy, cols, c.OutC, patch, positions)
	}
	if gx != nil { // gcols = wᵀ·gy, then add the pixels back to the image
		Transpose(wT, w, c.OutC, patch)
		if c.plain() {
			MatMul(gx, wT, gy, patch, c.OutC, positions)
			gx = nil
		}
	}
	if gx != nil {
		clear(cols)
		MatMul(cols, wT, gy, patch, c.OutC, positions)
		scatter(c, gx, cols)
	}
	for o := range gb { // gb is nil without a bias
		gb[o] += T(Sum(gy[o*positions : (o+1)*positions]))
	}
}

// Pool describes pooling of n planes of h×w values with a window of size×size
// that moves by stride. Pad is the width of a border around the planes that is
// never chosen; it must be at most half the size. Rows and columns that do not
// fill a window are left out.
type Pool struct{ N, H, W, Size, Stride, Pad int }

// OutH returns the height of the result.
func (p Pool) OutH() int { return (p.H+2*p.Pad-p.Size)/p.Stride + 1 }

// OutW returns the width of the result.
func (p Pool) OutW() int { return (p.W+2*p.Pad-p.Size)/p.Stride + 1 }

// MaxPool computes the maximum of every window. from receives the index of the
// chosen values for MaxPoolGrad and may be nil.
func MaxPool[T Float](p Pool, y, x []T, from []int32) {
	if p.Size == 2 && p.Stride == 2 && p.Pad == 0 {
		maxPool2(p, y, x, from)
		return
	}
	i := 0
	for n := range p.N {
		plane := n * p.H * p.W
		for oy := range p.OutH() {
			top := oy*p.Stride - p.Pad
			y0, y1 := max(top, 0), min(top+p.Size, p.H)
			for ox := range p.OutW() {
				left := ox*p.Stride - p.Pad
				x0, x1 := max(left, 0), min(left+p.Size, p.W)
				best := plane + y0*p.W + x0
				for row := y0; row < y1; row++ {
					for j := plane + row*p.W + x0; j < plane+row*p.W+x1; j++ {
						if x[j] > x[best] {
							best = j
						}
					}
				}
				y[i] = x[best]
				if from != nil {
					from[i] = int32(best)
				}
				i++
			}
		}
	}
}

// maxPool2 is MaxPool for the most common window.
func maxPool2[T Float](p Pool, y, x []T, from []int32) {
	i, w := 0, p.OutW()
	for n := range p.N {
		for oy := range p.OutH() {
			o := (n*p.H + 2*oy) * p.W
			top, bottom, out := x[o:o+2*w], x[o+p.W:][:2*w], y[i:i+w]
			for ox := range out {
				j := 2 * ox
				best, at := top[j], j
				if v := top[j+1]; v > best {
					best, at = v, j+1
				}
				if v := bottom[j]; v > best {
					best, at = v, p.W+j
				}
				if v := bottom[j+1]; v > best {
					best, at = v, p.W+j+1
				}
				out[ox] = best
				if from != nil {
					from[i+ox] = int32(o + at)
				}
			}
			i += w
		}
	}
}

// MaxPoolGrad adds the gradient of MaxPool to gx.
func MaxPoolGrad[T Float](gx, gy []T, from []int32) {
	for i, g := range gy {
		gx[from[i]] += g
	}
}

// AvgPool computes the mean of every window. The border counts as zeros.
func AvgPool[T Float](p Pool, y, x []T) {
	clear(y)
	p.windows(func(o, i int) { y[o] += x[i] })
	scale := 1 / T(p.Size*p.Size)
	for i := range y {
		y[i] *= scale
	}
}

// AvgPoolGrad adds the gradient of AvgPool to gx.
func AvgPoolGrad[T Float](p Pool, gx, gy []T) {
	scale := 1 / T(p.Size*p.Size)
	p.windows(func(o, i int) { gx[i] += gy[o] * scale })
}

// windows calls f with the output and input index of every value in a window,
// without the border.
func (p Pool) windows(f func(o, i int)) {
	o := 0
	for n := range p.N {
		plane := n * p.H * p.W
		for oy := range p.OutH() {
			top := oy*p.Stride - p.Pad
			for ox := range p.OutW() {
				left := ox*p.Stride - p.Pad
				for y := max(top, 0); y < min(top+p.Size, p.H); y++ {
					for x := max(left, 0); x < min(left+p.Size, p.W); x++ {
						f(o, plane+y*p.W+x)
					}
				}
				o++
			}
		}
	}
}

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
	p := c.OutH() * c.OutW()
	return p * c.patch(), 3*p*c.patch() + p*c.OutC + c.patch()*c.OutC
}

// patches calls f for every contiguous run of n values shared by the patch
// matrix (offset p) and the image (offset x). Positions outside the image are
// left out.
func (c Conv) patches(f func(p, x, n int)) {
	p := 0
	for oy := range c.OutH() {
		for ox := range c.OutW() {
			y0, x0 := oy*c.Stride-c.Pad, ox*c.Stride-c.Pad
			from, to := max(0, -x0), min(c.Size, c.W-x0)
			for ch := range c.InC {
				for k := range c.Size {
					if y := y0 + k; y >= 0 && y < c.H && from < to {
						f(p+from, (ch*c.H+y)*c.W+x0+from, to-from)
					}
					p += c.Size
				}
			}
		}
	}
}

// gather copies all patches of image x into the rows of cols.
func gather[T Float](c Conv, cols, x []T) {
	if c.Pad > 0 {
		clear(cols)
	}
	c.patches(func(p, o, n int) {
		dst, src := cols[p:p+n], x[o:o+n]
		for i, v := range src {
			dst[i] = v
		}
	})
}

// Conv2D computes the convolution of one image x with the filters w
// [OutC, InC, Size, Size]. b may be nil.
func Conv2D[T Float](c Conv, y, x, w, b, scratch []T) {
	positions, patch := c.OutH()*c.OutW(), c.patch()
	cols := scratch[:positions*patch]
	gather(c, cols, x)
	clear(y)
	MatMulT(y, w, cols, c.OutC, positions, patch)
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
	take := func(n int) []T {
		s := scratch[:n]
		scratch = scratch[n:]
		return s
	}
	if gw != nil { // gw += gy·cols
		cols, colsT := take(positions*patch), take(positions*patch)
		gather(c, cols, x)
		Transpose(colsT, cols, positions, patch)
		MatMulT(gw, gy, colsT, c.OutC, patch, positions)
	}
	if gx != nil { // gcols = gyᵀ·w, then add the patches back to the image
		gcols, gyT, wT := take(positions*patch), take(positions*c.OutC), take(patch*c.OutC)
		clear(gcols)
		Transpose(gyT, gy, c.OutC, positions)
		Transpose(wT, w, c.OutC, patch)
		MatMulT(gcols, gyT, wT, positions, patch, c.OutC)
		c.patches(func(p, o, n int) {
			dst, src := gx[o:o+n], gcols[p:p+n]
			for i, v := range src {
				dst[i] += v
			}
		})
	}
	if gb != nil {
		for o := range gb {
			gb[o] += T(Sum(gy[o*positions : (o+1)*positions]))
		}
	}
}

// Pool describes pooling of n planes of h×w values with a window of
// size×size that moves by its own size. Rows and columns that do not fill a
// window are left out.
type Pool struct{ N, H, W, Size int }

// OutH returns the height of the result.
func (p Pool) OutH() int { return p.H / p.Size }

// OutW returns the width of the result.
func (p Pool) OutW() int { return p.W / p.Size }

// MaxPool computes the maximum of every window. from receives the index of the
// chosen values for MaxPoolGrad and may be nil.
func MaxPool[T Float](p Pool, y, x []T, from []int32) {
	i := 0
	for n := range p.N {
		plane := n * p.H * p.W
		for oy := range p.OutH() {
			for ox := range p.OutW() {
				best := plane + oy*p.Size*p.W + ox*p.Size
				start := best
				for k := range p.Size {
					row := start + k*p.W
					for j := row; j < row+p.Size; j++ {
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

// MaxPoolGrad adds the gradient of MaxPool to gx.
func MaxPoolGrad[T Float](gx, gy []T, from []int32) {
	for i, g := range gy {
		gx[from[i]] += g
	}
}

// AvgPool computes the mean of every window.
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

// windows calls f with the output and input index of every value in a window.
func (p Pool) windows(f func(o, i int)) {
	for n := range p.N {
		for y := range p.OutH() * p.Size {
			for x := range p.OutW() * p.Size {
				f((n*p.OutH()+y/p.Size)*p.OutW()+x/p.Size, (n*p.H+y)*p.W+x)
			}
		}
	}
}

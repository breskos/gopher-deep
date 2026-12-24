package kernels

// Volume describes a convolution of volumes: images with a depth, stored channel
// by channel, layer by layer, row by row. The filters are Depth layers deep and move
// by StrideD through a border of PadD layers.
type Volume struct {
	Conv
	D, Depth, StrideD, PadD int
}

// OutD returns the depth of the result.
func (v Volume) OutD() int { return (v.D+2*v.PadD-v.Depth)/v.StrideD + 1 }

// flat returns the convolution that computes one layer of the result. It sees all
// layers under the filters as channels.
func (v Volume) flat() Conv {
	c := v.Conv
	c.InC *= v.Depth
	return c
}

// Work returns the number of multiply-adds for one volume.
func (v Volume) Work() int { return v.flat().Work() * v.OutD() }

// Scratch returns the size of the scratch memory for Conv3D and Conv3DGrad.
func (v Volume) Scratch() (forward, grad int) {
	c := v.flat()
	forward, grad = c.Scratch()
	in, out := c.InC*c.H*c.W, c.OutC*c.OutH()*c.OutW()
	return forward + in + out, grad + 2*in + out
}

// Reach returns the layers of the input that the layers from lo to hi of the result
// depend on.
func (v Volume) Reach(lo, hi int) (from, to int) {
	return max(0, lo*v.StrideD-v.PadD), min(v.D, (hi-1)*v.StrideD-v.PadD+v.Depth)
}

// layers calls f with the positions of all layers under the filters for the layer oz
// of the result: at in the image of flat and z in the volume, or -1 in the border.
func (v Volume) layers(oz int, f func(at, channel, z int)) {
	for ch := range v.InC {
		for kz := range v.Depth {
			z := oz*v.StrideD - v.PadD + kz
			if z >= v.D {
				z = -1
			}
			f(ch*v.Depth+kz, ch, max(z, -1))
		}
	}
}

// Conv3D computes the layers from lo to hi of the convolution of one volume x with
// the filters w [OutC, InC, Depth, Size, Size]. b may be nil.
func Conv3D[T Float](v Volume, y, x, w, b, scratch []T, lo, hi int) {
	c, plane := v.flat(), v.H*v.W
	in, out := c.InC*plane, c.OutH()*c.OutW()
	img, part, rest := scratch[:in], scratch[in:][:c.OutC*out], scratch[in+c.OutC*out:]
	depth := v.OutD()
	for oz := lo; oz < hi; oz++ {
		stack(v, img, x, oz)
		Conv2D(c, part, img, w, b, rest)
		for o := range c.OutC {
			copy(y[(o*depth+oz)*out:][:out], part[o*out:])
		}
	}
}

// stack copies the layers under the filters into an image.
func stack[T Float](v Volume, img, x []T, oz int) {
	plane := v.H * v.W
	v.layers(oz, func(at, ch, z int) {
		dst := img[at*plane : (at+1)*plane]
		if z < 0 {
			clear(dst)
			return
		}
		copy(dst, x[(ch*v.D+z)*plane:])
	})
}

// Conv3DGrad adds the gradients of the layers from lo to hi. gx, gw and gb may be
// nil. gx holds only the layers from first on, of depth layers in each channel.
func Conv3DGrad[T Float](v Volume, gx, gw, gb, gy, x, w, scratch []T, lo, hi, first, depth int) {
	c, plane := v.flat(), v.H*v.W
	in, out := c.InC*plane, c.OutH()*c.OutW()
	img, gimg, part, rest := scratch[:in], scratch[in:2*in], scratch[2*in:][:c.OutC*out], scratch[2*in+c.OutC*out:]
	outD := v.OutD()
	for oz := lo; oz < hi; oz++ {
		for o := range c.OutC {
			copy(part[o*out:(o+1)*out], gy[(o*outD+oz)*out:])
		}
		if gw != nil {
			stack(v, img, x, oz)
		}
		if gx == nil {
			Conv2DGrad(c, nil, gw, gb, part, img, w, rest)
			continue
		}
		clear(gimg)
		Conv2DGrad(c, gimg, gw, gb, part, img, w, rest)
		v.layers(oz, func(at, ch, z int) {
			if z >= 0 {
				Axpy(1, gimg[at*plane:(at+1)*plane], gx[(ch*depth+z-first)*plane:][:plane])
			}
		})
	}
}

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestConv3D(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 5))
	for _, v := range []Volume{
		{Conv: Conv{InC: 2, H: 4, W: 5, OutC: 3, Size: 3, Stride: 1, Pad: 1}, D: 4, Depth: 3, StrideD: 1, PadD: 1},
		{Conv: Conv{InC: 1, H: 5, W: 4, OutC: 2, Size: 2, Stride: 2}, D: 5, Depth: 2, StrideD: 2},
		{Conv: Conv{InC: 2, H: 4, W: 4, OutC: 2, Size: 3, Stride: 1, Pad: 1}, D: 3, Depth: 1, StrideD: 1},
		{Conv: Conv{InC: 2, H: 3, W: 3, OutC: 2, Size: 1, Stride: 1}, D: 2, Depth: 2, StrideD: 1, PadD: 3}, // some filters lie outside
	} {
		depth, plane, filter := v.OutD(), v.OutH()*v.OutW(), v.InC*v.Depth*v.Size*v.Size
		x, w, b := random(rng, v.InC*v.D*v.H*v.W), random(rng, v.OutC*filter), random(rng, v.OutC)
		want := make([]float64, v.OutC*depth*plane)
		for i := range want {
			o, oz, oy, ox := i/(depth*plane), i/plane%depth, i%plane/v.OutW(), i%v.OutW()
			want[i] = b[o]
			for k := range filter {
				ch, kz, ky, kx := k/(v.Depth*v.Size*v.Size), k/(v.Size*v.Size)%v.Depth, k/v.Size%v.Size, k%v.Size
				z, y, p := oz*v.StrideD-v.PadD+kz, oy*v.Stride-v.Pad+ky, ox*v.Stride-v.Pad+kx
				if min(z, y, p) >= 0 && z < v.D && y < v.H && p < v.W {
					want[i] += w[o*filter+k] * x[((ch*v.D+z)*v.H+y)*v.W+p]
				}
			}
		}
		forward, back := v.Scratch()
		run := func(y []float64) {
			Conv3D(v, y, x, w, b, make([]float64, forward), 0, 1)
			Conv3D(v, y, x, w, b, make([]float64, forward), 1, depth)
		}
		y := make([]float64, len(want))
		run(y)
		for i := range y {
			if math.Abs(y[i]-want[i]) > 1e-12 {
				t.Fatalf("%+v: value %d is %g, want %g", v, i, y[i], want[i])
			}
		}
		if v.Work() != len(y)*filter {
			t.Errorf("%+v: work %d, want %d", v, v.Work(), len(y)*filter)
		}
		check(t, "Conv3D", len(y), [][]float64{x, w, b}, run, func(gy, _ []float64) [][]float64 {
			gx, gw, gb := zeros(x), zeros(w), zeros(b)
			scratch := make([]float64, back)
			Conv3DGrad(v, gx, gw, gb, gy, x, w, scratch, 0, 1, 0, v.D)
			Conv3DGrad(v, gx, nil, gb, gy, nil, w, scratch, 1, depth, 0, v.D)
			Conv3DGrad(v, nil, gw, nil, gy, x, w, scratch, 1, depth, 0, v.D)
			return [][]float64{gx, gw, gb}
		})
	}
}

package kernels

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// The fast transform equals the sum of its definition, for powers of two and other lengths.
func TestFFT(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	for _, n := range []int{1, 2, 3, 5, 8, 12, 17, 64, 100, 127} {
		for _, sign := range []int{-1, 1} {
			re, im := make([]float32, 2*n), make([]float32, 2*n)
			for i := range re {
				re[i], im[i] = rng.Float32()*2-1, rng.Float32()*2-1
			}
			dre, dim := make([]float32, 2*n), make([]float32, 2*n)
			FFT(re, im, dre, dim, n, sign, 0.5, make([]complex128, FFTScratch(n)))
			for row := range 2 {
				for j := range n {
					var want complex128
					for k := range n {
						x := complex(float64(re[row*n+k]), float64(im[row*n+k]))
						want += x * cmplx.Rect(1, float64(sign)*2*math.Pi*float64(j*k)/float64(n))
					}
					want *= 0.5
					got := complex(float64(dre[row*n+j]), float64(dim[row*n+j]))
					if cmplx.Abs(got-want) > 1e-5*math.Sqrt(float64(n)) {
						t.Fatalf("n %d, sign %d, row %d, %d: %v, want %v", n, sign, row, j, got, want)
					}
				}
			}
		}
		// Real input, and only the real part of the result.
		x, back := make([]float32, n), make([]float32, n)
		for i := range x {
			x[i] = rng.Float32()
		}
		re, im := make([]float32, n), make([]float32, n)
		s := make([]complex128, FFTScratch(n))
		FFT(x, nil, re, im, n, -1, 1, s)
		FFT(re, im, back, nil, n, 1, 1/float64(n), s)
		for i := range x {
			if math.Abs(float64(back[i]-x[i])) > 1e-5 {
				t.Fatalf("n %d: back and forth gives %v, want %v", n, back, x)
			}
		}
	}
}

func BenchmarkFFT(b *testing.B) {
	for _, n := range []int{1024, 1000} {
		re, im := make([]float32, n), make([]float32, n)
		s := make([]complex128, FFTScratch(n))
		b.Run(map[int]string{1024: "1024", 1000: "1000"}[n], func(b *testing.B) {
			for range b.N {
				FFT(re, im, re, im, n, -1, 1, s)
			}
		})
	}
}

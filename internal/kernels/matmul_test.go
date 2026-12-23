package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

func random32(rng *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return x
}

// framed returns n random values with NaN on both sides, to notice if a kernel
// reads or writes outside.
func framed(rng *rand.Rand, n int) (all, inner []float32) {
	const edge = 40
	all = random32(rng, n+2*edge)
	for i := range edge {
		all[i], all[len(all)-1-i] = float32(math.NaN()), float32(math.NaN())
	}
	return all, all[edge : edge+n : edge+n]
}

func intact(all []float32) bool {
	for i := range 40 {
		if all[i] == all[i] || all[len(all)-1-i] == all[len(all)-1-i] { //nolint:staticcheck // NaN
			return false
		}
	}
	return true
}

// All sizes around the tiles of the kernels, compared with sums in float64.
func TestMatMulSizes(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 1))
	for _, m := range []int{0, 1, 2, 3, 4, 5, 8, 17} {
		for _, n := range []int{0, 1, 3, 4, 7, 15, 16, 17, 33} {
			for _, k := range []int{0, 1, 3, 4, 7, 8, 9, 17, 300} {
				_, a := framed(rng, m*k)
				_, b := framed(rng, k*n)
				_, bT := framed(rng, k*n)
				Transpose(bT, b, k, n)
				all, c := framed(rng, m*n)
				allT, cT := framed(rng, m*n)
				copy(cT, c)
				before := append([]float32(nil), c...)
				MatMul(c, a, b, m, k, n)
				MatMulT(cT, a, bT, m, n, k)
				if !intact(all) || !intact(allT) {
					t.Fatalf("%d×%d×%d: a value outside of c was changed", m, k, n)
				}
				for i := range m {
					for j := range n {
						want, size := float64(before[i*n+j]), 1.0
						for p := range k {
							v := float64(a[i*k+p]) * float64(b[p*n+j])
							want += v
							size += math.Abs(v)
						}
						for name, got := range map[string]float32{"MatMul": c[i*n+j], "MatMulT": cT[i*n+j]} {
							if !(math.Abs(float64(got)-want) <= 1e-6*size) {
								t.Fatalf("%s %d×%d×%d: value %d,%d is %v, want %v", name, m, k, n, i, j, got, want)
							}
						}
					}
				}
			}
		}
	}
}

func TestAxpySizes(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 2))
	for n := range 70 {
		_, x := framed(rng, n)
		all, y := framed(rng, n)
		before := append([]float32(nil), y...)
		Axpy(0.7, x, y)
		if !intact(all) {
			t.Fatalf("%d values: a value outside was changed", n)
		}
		for i := range y {
			want := float64(before[i]) + float64(float32(0.7))*float64(x[i])
			if !(math.Abs(float64(y[i])-want) < 1e-6) {
				t.Fatalf("%d values: value %d is %v, want %v", n, i, y[i], want)
			}
		}
		// A part of the values gives the same bits, wherever it starts.
		if n > 3 {
			part := append([]float32(nil), before...)
			Axpy(0.7, x[:3], part[:3])
			Axpy(0.7, x[3:], part[3:])
			for i := range y {
				if part[i] != y[i] {
					t.Fatalf("%d values: value %d depends on the division", n, i)
				}
			}
		}
	}
}

//go:build !purego

package kernels

import (
	"math/rand/v2"
	"runtime"
	"sync"
	"testing"
)

// The matrix extension gives the same sums as the vector instructions, for every size.
func TestSME(t *testing.T) {
	if !sme {
		t.Skip("no matrix extension")
	}
	rng := rand.New(rand.NewPCG(3, 3))
	fill := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		return x
	}
	for _, s := range [][3]int{{1, 16, 32}, {16, 16, 64}, {17, 19, 65}, {33, 300, 130}, {5, 513, 40}, {64, 64, 64}, {3, 4, 200}, {256, 520, 384}} {
		m, k, n := s[0], s[1], s[2]
		a, b, c := fill(m*k), fill(k*n), fill(m*n)
		got := append([]float32(nil), c...)
		if !smeMatMul(got, a, b, m, k, n, 0, false) {
			t.Fatal("no matrix extension")
		}
		// The vector instructions, without the extension.
		want := append([]float32(nil), c...)
		sme = false
		MatMul(want, a, b, m, k, n)
		sme = true
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%v: value %d is %v, want %v", s, i, got[i], want[i])
			}
		}
		// With b turned, compared with sums in float64.
		bt := make([]float32, n*k)
		for p := range k {
			for j := range n {
				bt[j*k+p] = b[p*n+j]
			}
		}
		got = append(got[:0], c...)
		smeMatMul(got, a, bt, m, k, n, 0, true)
		for i := range m {
			for j := range n {
				sum := float64(c[i*n+j])
				for p := range k {
					sum += float64(a[i*k+p]) * float64(b[p*n+j])
				}
				if d := float64(got[i*n+j]) - sum; d > 1e-4 || d < -1e-4 {
					t.Fatalf("%v turned: value %d,%d is %v, want %v", s, i, j, got[i*n+j], sum)
				}
			}
		}
	}
	// Many goroutines, which the runtime interrupts and moves, while the extension is on.
	var wg sync.WaitGroup
	a, b := fill(40*70), fill(70*96)
	want := make([]float32, 40*96)
	smeMatMul(want, a, b, 40, 70, 96, 0, false)
	for g := range 2 * runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 300 {
				c := make([]float32, 40*96)
				smeMatMul(c, a, b, 40, 70, 96, 0, false)
				for x := range c {
					if c[x] != want[x] {
						t.Errorf("goroutine %d: value %d differs", g, x)
						return
					}
				}
				if i%50 == g%50 {
					runtime.GC()
				}
			}
		}()
	}
	wg.Wait()
}

func BenchmarkSME(b *testing.B) {
	const n = 256
	x, y, z := make([]float32, n*n), make([]float32, n*n), make([]float32, n*n)
	for _, on := range []bool{false, true} {
		b.Run(map[bool]string{false: "vector", true: "matrix"}[on], func(b *testing.B) {
			was := sme
			sme = on && was
			defer func() { sme = was }()
			for range b.N {
				MatMul(z, x, y, n, n, n)
			}
			b.ReportMetric(2*n*n*n*float64(b.N)/b.Elapsed().Seconds()/1e9, "GFLOPS")
		})
	}
}

// Turned products with workers agree with the transpose, also when the extension refuses.
func TestTurnedProduct(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	m, k, n := 37, 29, 70
	a, b := make([]float32, k*m), make([]float32, k*n)
	for i := range a {
		a[i] = rng.Float32()
	}
	for i := range b {
		b[i] = rng.Float32()
	}
	want := make([]float32, m*n)
	for r := range m {
		for j := range n {
			var s float64
			for p := range k {
				s += float64(a[p*m+r]) * float64(b[p*n+j])
			}
			want[r*n+j] = float32(s)
		}
	}
	check := func(name string) {
		t.Helper()
		got := make([]float32, m*n)
		turnedProduct(Workers(4), got, a, b, make([]float32, m*k), m, k, n)
		for i := range got {
			if d := got[i] - want[i]; d > 1e-4 || d < -1e-4 {
				t.Fatalf("%s: value %d is %v, want %v", name, i, got[i], want[i])
			}
		}
	}
	check("extension")
	was := smeQuiet
	smeQuiet = func() (uint32, bool) { return 0, false }
	check("refused")
	if smeMatMul(make([]float32, m*n), a, b, m, k, n, m, false) {
		t.Error("the extension computed without holding back the signals")
	}
	smeQuiet = was
	on := sme
	sme = false
	check("vectors")
	sme = on
}

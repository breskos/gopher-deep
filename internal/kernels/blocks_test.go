package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func normals(rng *rand.Rand, n int, size float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * size)
	}
	return x
}

// blocksOf rounds weights [out, in].
func blocksOf(w []float32, out, in, bits int) *Blocks {
	var top float32
	for _, v := range w {
		top = max(top, v, -v)
	}
	b := NewBlocks(out, in, bits, top)
	for o := range out {
		b.SetRow(o, w[o*in:(o+1)*in])
	}
	return b
}

// slowly computes LinearBlocks with the unpacked weights and exact inputs.
func slowly(x []float32, w *Blocks, b []float32, m int) []float32 {
	y, row := make([]float32, m*w.Out), make([]float32, w.In)
	for o := range w.Out {
		w.Row(row, o)
		for r := range m {
			var s float64
			for i, v := range row {
				s += float64(v) * float64(x[r*w.In+i])
			}
			if b != nil {
				s += float64(b[o])
			}
			y[r*w.Out+o] = float32(s)
		}
	}
	return y
}

func TestLinearBlocks(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for range 60 {
		in, out, m, bits := 1+rng.IntN(300), 1+rng.IntN(100), 1+rng.IntN(9), 4+4*rng.IntN(2)
		w := normals(rng, in*out, 0.02)
		b := blocksOf(w, out, in, bits)
		// The packed weights are close to the original ones.
		row, limit := make([]float32, in), 0.012
		if bits == 8 {
			limit = 0.0006
		}
		for o := range out {
			b.Row(row, o)
			for i, v := range row {
				if d := math.Abs(float64(v - w[o*in+i])); d > limit {
					t.Fatalf("%d bits: weight %v became %v", bits, w[o*in+i], v)
				}
			}
		}
		x, bias := normals(rng, m*in, 1), normals(rng, out, 1)
		if rng.IntN(2) == 0 {
			bias = nil
		}
		limit = 0.002 * math.Sqrt(float64(in))
		if rng.IntN(2) == 0 {
			x[rng.IntN(len(x))] = 1000 // spoils only its own block
			limit += 1.5
		}
		y := make([]float32, m*out)
		LinearBlocks(1, y, x, b, bias, m)
		for i, v := range slowly(x, b, bias, m) {
			if d := math.Abs(float64(v - y[i])); d > limit {
				t.Fatalf("in %d, out %d, rows %d, bits %d: value %d is %v, want %v", in, out, m, bits, i, y[i], v)
			}
		}
		again := make([]float32, m*out)
		LinearBlocks(5, again, x, b, bias, m)
		if !slices.Equal(y, again) {
			t.Fatal("the number of goroutines changes the result")
		}
	}
}

// TestBlockKernels compares the kernels of this processor with those in Go.
func TestBlockKernels(t *testing.T) {
	if !blockVector {
		t.Skip("no kernels")
	}
	rng := rand.New(rand.NewPCG(2, 2))
	for range 60 {
		in, bits, rows := 1+rng.IntN(200), 4+4*rng.IntN(2), 1+rng.IntN(4)
		w := blocksOf(normals(rng, 16*in, 1), 16, in, bits)
		x := normals(rng, rows*in, math.Pow(10, float64(rng.IntN(9)-4)))
		if rng.IntN(3) == 0 {
			clear(x[:min(40, len(x))])
		}
		n := rows * w.blocks
		a, f := make([]int8, n*BlockSize), make([]float32, 2*n)
		roundBlocks(a, f, x, rows, in, w.blocks, w.unit)
		a2, f2 := make([]int8, n*BlockSize), make([]float32, 2*n)
		for r := range rows {
			for b := range w.blocks {
				k := b*rows + r
				roundBlock(a2[k*BlockSize:], f2[2*k:], x[r*in:][b*BlockSize:min((b+1)*BlockSize, in)], w.unit)
			}
		}
		if !slices.Equal(a, a2) {
			t.Fatalf("rounded inputs differ:\n%v\n%v", a, a2)
		}
		near := func(what string, x, y []float32) {
			t.Helper()
			var top float64
			for _, v := range x {
				top = max(top, math.Abs(float64(v)))
			}
			for i, v := range x {
				if math.Abs(float64(v-y[i])) > 2e-5*top {
					t.Fatalf("%s: value %d is %v, want %v", what, i, y[i], v)
				}
			}
		}
		near("scales", f2, f)
		var want, got [64]float32
		w.slowTile(&want, a, f, w.data, rows)
		w.tile(&got, a, f, w.data, rows)
		near(fmt.Sprintf("%d rows, %d bits", rows, bits), want[:], got[:])
		others(t, func(four func(y *float32, a *int8, f *float32, w *byte, blocks, planes int), one func(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)) {
			clear(got[:])
			if rows == 4 {
				four(&got[0], &a[0], &f[0], &w.data[0], w.blocks, w.planes)
			} else {
				for r := range rows {
					one(&got[16*r], &a[r*BlockSize], &f[2*r], &w.data[0], w.blocks, w.planes, rows)
				}
			}
			near("other kernels", want[:], got[:])
		})
	}
}

func TestBlocksOdd(t *testing.T) {
	inf := float32(math.Inf(1))
	for _, odd := range []float32{inf, -inf, float32(math.NaN())} {
		w := blocksOf(normals(rand.New(rand.NewPCG(1, 1)), 20*40, 1), 20, 40, 4)
		x, y := make([]float32, 2*40), make([]float32, 2*20)
		x[3] = odd
		LinearBlocks(1, y, x, w, nil, 2)
		if y[0]-y[0] == 0 || y[20] != 0 {
			t.Errorf("input %v gives %v and %v", odd, y[0], y[20])
		}
		x[3], x[35] = 0, odd // in the block that is not full
		LinearBlocks(1, y, x, w, nil, 2)
		if y[0]-y[0] == 0 {
			t.Errorf("input %v gives %v", odd, y[0])
		}
	}
	LinearBlocks(1, nil, nil, NewBlocks(3, 3, 4, 1), nil, 0)
	if n := NewBlocks(16, 64, 4, 1).Bytes(); n != 16*64*5/8 {
		t.Errorf("%d bytes", n)
	}
}

// TestBlocksExact stores numbers as they are, as files with rounded weights have them.
func TestBlocksExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	for _, bits := range []int{4, 8} {
		b := NewBlocks(20, 70, bits, 1)
		for o := range 20 {
			for k := range 3 {
				var q [BlockSize]uint8
				for i := range q {
					q[i] = uint8(rng.IntN(1 << bits))
				}
				scale, least := float32(1+rng.IntN(100))/1024, -float32(rng.IntN(100))/1024
				b.Set(o, k, scale, least, &q)
				b.Set(o, k, scale, least, &q) // twice changes nothing
				row := make([]float32, 70)
				b.Row(row, o)
				for i, v := range row[32*k : min(32*k+32, 70)] {
					if want := scale*float32(q[i]) + least; v != want {
						t.Fatalf("%d bits: %v, want %v", bits, v, want)
					}
				}
			}
		}
	}
}

func TestLinearBlocksGrad(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	const in, out, m = 50, 150, 3
	w := blocksOf(normals(rng, in*out, 1), out, in, 8)
	gy, gx, want := normals(rng, m*out, 1), make([]float32, m*in), make([]float32, m*in)
	LinearBlocksGrad(4, gx, gy, w, m)
	row := make([]float32, in)
	for o := range out {
		w.Row(row, o)
		for r := range m {
			Axpy(gy[r*out+o], row, want[r*in:(r+1)*in])
		}
	}
	for i, v := range want {
		if math.Abs(float64(v-gx[i])) > 1e-4 {
			t.Fatalf("gradient %d is %v, want %v", i, gx[i], v)
		}
	}
}

func TestHalf(t *testing.T) {
	for h := range 1 << 16 {
		f := FromHalf(uint16(h))
		if f != f {
			if g := Half(f); g&0x7fff != 0x7e00 {
				t.Fatalf("NaN became %x", g)
			}
			continue
		}
		if g := Half(f); g != uint16(h) {
			t.Fatalf("%x is %v and became %x", h, f, g)
		}
		if next := FromHalf(uint16(h) + 1); h&0x7fff < 0x7bff {
			// The middle goes to the even number, everything else to the nearest.
			middle := (f + next) / 2
			if g := Half(middle); g != uint16(h+h&1) {
				t.Fatalf("%v became %x, not %x", middle, g, h+h&1)
			}
			if g := Half(math.Nextafter32(middle, f)); g != uint16(h) {
				t.Fatalf("just below the middle %v became %x", middle, g)
			}
		}
	}
	if Half(65520) != 0x7c00 || Half(-1e9) != 0xfc00 || Half(65519) != 0x7bff {
		t.Error("too large values")
	}
}

func BenchmarkLinearBlocks(b *testing.B) {
	const in, out = 2048, 2048
	w := normals(rand.New(rand.NewPCG(1, 1)), in*out, 1)
	for _, bits := range []int{4, 8} {
		for _, m := range []int{1, 64} {
			for _, workers := range []int{1, 10} {
				q, x, y := blocksOf(w, out, in, bits), normals(rand.New(rand.NewPCG(2, 2)), m*in, 1), make([]float32, m*out)
				b.Run(fmt.Sprintf("%dbits/%drows/%dworkers", bits, m, workers), func(b *testing.B) {
					for range b.N {
						LinearBlocks(Workers(workers), y, x, q, nil, m)
					}
					b.ReportMetric(float64(b.N)*in*out*float64(m)/b.Elapsed().Seconds()/1e9, "G/s")
				})
			}
		}
	}
}

// Many callers at the same time share the helpers that are awake.
func TestDoSoon(t *testing.T) {
	var wg sync.WaitGroup
	for range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for n := range 400 {
				var sum atomic.Int64
				Workers(1+n%7).DoSoon(n, minWork, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						sum.Add(int64(i + 1))
					}
				})
				if want := int64(n * (n + 1) / 2); sum.Load() != want {
					t.Errorf("%d items give %d, want %d", n, sum.Load(), want)
				}
				if n%100 == 99 {
					time.Sleep(3 * awake) // all helpers go to sleep
				}
			}
		}()
	}
	wg.Wait()
	// The helpers leave their seats after awake; an emulated processor needs longer.
	for i := range seats {
		for deadline := time.Now().Add(10 * time.Second); seats[i].job.Load() != nil && time.Now().Before(deadline); {
			time.Sleep(awake)
		}
		if seats[i].job.Load() != nil {
			t.Errorf("a helper still sits on seat %d", i)
		}
	}
}

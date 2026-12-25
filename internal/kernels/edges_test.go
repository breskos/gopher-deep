package kernels

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

// LayerNormGrad without gx computes only the gradients of gain and shift.
func TestLayerNormGradParams(t *testing.T) {
	const m, n = 3, 5
	rng := rand.New(rand.NewPCG(5, 5))
	x, gain, gy := random(rng, m*n), random(rng, n), random(rng, m*n)
	gx, gg, gs := zeros(x), zeros(gain), zeros(gain)
	LayerNormGrad(gx, gg, gs, gy, x, gain, n, 0.01)
	gg2, gs2 := zeros(gain), zeros(gain)
	LayerNormGrad(nil, gg2, gs2, gy, x, gain, n, 0.01)
	if !slices.Equal(gg, gg2) || !slices.Equal(gs, gs2) {
		t.Errorf("gain %v and %v, shift %v and %v", gg, gg2, gs, gs2)
	}
}

// Angles that move to fewer steps reuse their memory and compute the same.
func TestAnglesMove(t *testing.T) {
	speeds := []float64{1, 0.1}
	a := NewAngles(0, 8, speeds)
	a.Move(3, 2)
	b := NewAngles(3, 2, speeds)
	if !slices.Equal(a.turns, b.turns) || cap(a.turns) != 2*2*8 {
		t.Errorf("%v, want %v", a.turns, b.turns)
	}
}

// Blocks of equal weights have no range to divide.
func TestBlocksConstant(t *testing.T) {
	const in, out = 64, 3
	w := make([]float32, in*out)
	for i := range w {
		w[i] = 0.25
	}
	for _, bits := range []int{4, 8} {
		b := blocksOf(w, out, in, bits)
		row := make([]float32, in)
		b.Row(row, 1)
		for _, v := range row {
			if math.Abs(float64(v-0.25)) > 1e-3 {
				t.Fatalf("%d bits: %v, want 0.25", bits, v)
			}
		}
	}
}

// Many rows and inputs are divided among goroutines.
func TestLinearBlocksWorkers(t *testing.T) {
	const in, out, m = 2048, 64, 64
	rng := rand.New(rand.NewPCG(2, 2))
	b := blocksOf(normals(rng, in*out, 0.02), out, in, 4)
	x := normals(rng, m*in, 1)
	want, got := make([]float32, m*out), make([]float32, m*out)
	LinearBlocks(1, want, x, b, nil, m)
	LinearBlocks(4, got, x, b, nil, m)
	if !slices.Equal(want, got) {
		t.Error("the number of goroutines changes the result")
	}
}

// vectorLinear works for float64 too, without the kernels for float32.
func TestVectorLinear64(t *testing.T) {
	const m, in, out = 3, 5, 4
	rng := rand.New(rand.NewPCG(3, 3))
	x, w, b := random(rng, m*in), random(rng, out*in), random(rng, out)
	y := make([]float64, m*out)
	vectorLinear(y, x, w, b, m, in, out)
	for r := range m {
		for o := range out {
			s := b[o]
			for i := range in {
				s += x[r*in+i] * w[o*in+i]
			}
			if math.Abs(s-y[r*out+o]) > 1e-12 {
				t.Fatalf("row %d, output %d: %v, want %v", r, o, y[r*out+o], s)
			}
		}
	}
}

// Without other processors no helper waits for a job.
func TestNextAlone(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	if next() != nil {
		t.Error("a job without helpers")
	}
}

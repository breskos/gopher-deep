package nn

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// slowEven applies the five rounds directly, in float64.
func slowEven(x []float32, rows, columns int) []float64 {
	y, size := make([]float64, len(x)), 0.0
	for i, v := range x {
		y[i] = float64(v)
		size += y[i] * y[i]
	}
	size = math.Sqrt(size) + 1e-7
	for i := range y {
		y[i] /= size
	}
	product := func(a, b []float64, m, k, n int) []float64 {
		c := make([]float64, m*n)
		for i := range m {
			for j := range n {
				for l := range k {
					c[i*n+j] += a[i*k+l] * b[l*n+j]
				}
			}
		}
		return c
	}
	for range 5 {
		turned := make([]float64, len(y))
		for i := range rows {
			for j := range columns {
				turned[j*rows+i] = y[i*columns+j]
			}
		}
		g := product(y, turned, rows, columns, rows)
		once := product(g, y, rows, rows, columns)
		twice := product(g, once, rows, rows, columns)
		for i := range y {
			y[i] = 3.4445*y[i] - 4.7750*once[i] + 2.0315*twice[i]
		}
	}
	return y
}

func TestMuonEven(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	for _, shape := range [][2]int{{2, 2}, {7, 7}, {30, 30}, {8, 50}, {50, 8}, {40, 41}} {
		for _, alike := range []bool{false, true} {
			rows, columns := shape[0], shape[1]
			x := make([]float32, rows*columns)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
				if alike { // nearly one direction only
					x[i] = float32(i/columns+1)*float32(i%columns-1) + 0.001*x[i]
				}
			}
			want := slowEven(x, rows, columns)
			got := Muon().(*muon).even(slices.Clone(x), rows, columns)
			for i, v := range got {
				if math.Abs(float64(v)-want[i]) > 2e-3 {
					t.Fatalf("%v, alike %v: value %d is %v, want %v", shape, alike, i, v, want[i])
				}
			}
		}
	}
	for _, v := range Muon().(*muon).even(make([]float32, 12), 3, 4) {
		if v != 0 {
			t.Fatal("no gradient, but a step of", v)
		}
	}
}

func TestMuonMatrices(t *testing.T) {
	n, err := New(Config{Input: []int{4}, Layers: []Layer{Embedding(5, 8), Positions(), Attention(2), LayerNorm(), Flatten(), Dense(3), Dense(1)}, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	o := Muon().(*muon)
	o.learn(n.params, n.tables)
	matrices := 0
	for i, p := range n.params {
		if _, ok := o.shapes[i]; ok {
			matrices++
			if p.Value.Dims() != 2 || n.tables[p] {
				t.Errorf("%s is no matrix", p.Name)
			}
		}
	}
	if matrices != 5 { // four of the attention and one of the first dense layer
		t.Errorf("%d matrices", matrices)
	}

	// Without shapes and for other parameters, it is Adam.
	a, b := []float32{1, 2, 3, 4}, []float32{1, 2, 3, 4}
	for range 3 {
		Muon().Step(0, a, []float32{1, -1, 2, 0}, 0.1)
		DefaultAdam().Step(0, b, []float32{1, -1, 2, 0}, 0.1)
	}
	if !slices.Equal(a, b) {
		t.Errorf("%v, Adam %v", a, b)
	}
}

func TestMuonState(t *testing.T) {
	a := xorNet(t)
	o, p := Muon().(*muon), Muon().(*muon)
	o.learn(a.params, a.tables)
	p.learn(a.params, a.tables)
	w := a.params[0].Value.Data()
	g := make([]float32, len(w))
	for i := range g {
		g[i] = float32(i) - 2
	}
	x, y := slices.Clone(w), []float32(nil)
	o.Step(0, x, g, 0.1)
	y = slices.Clone(x)
	if err := p.SetState(o.State()); err != nil {
		t.Fatal(err)
	}
	o.Step(0, x, g, 0.1)
	p.Step(0, y, g, 0.1)
	if !slices.Equal(x, y) {
		t.Error("the step after SetState differs")
	}
}

func BenchmarkMuon(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	for _, c := range []struct {
		name          string
		rows, columns int
	}{{"256x256", 256, 256}, {"1024x256", 1024, 256}, {"64x576", 64, 576}} {
		w, g := make([]float32, c.rows*c.columns), make([]float32, c.rows*c.columns)
		for i := range g {
			g[i] = float32(rng.NormFloat64())
		}
		m := Muon().(*muon)
		m.shapes = map[int][2]int{0: {c.rows, c.columns}}
		for name, o := range map[string]Optimizer{"muon": m, "adam": DefaultAdam()} {
			b.Run(name+"/"+c.name, func(b *testing.B) {
				o.(interface{ use(kernels.Workers) }).use(1)
				for b.Loop() {
					o.Step(0, w, g, 1e-4)
				}
			})
		}
	}
}

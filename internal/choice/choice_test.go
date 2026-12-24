package choice

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func seeded() *rand.Rand { return rand.New(rand.NewPCG(1, 1)) }

func TestChoose(t *testing.T) {
	scores := []float32{9, 9, 3, 2.9, 1, 0, -5}
	for name, c := range map[string]struct {
		cfg  Chooser
		want []int
	}{
		"all":   {Chooser{Never: []int{0, 1, 6}}, []int{2, 3, 4, 5}},
		"top k": {Chooser{Never: []int{0, 1}, TopK: 2}, []int{2, 3}},
		"many":  {Chooser{Never: []int{0, 1, 6}, TopK: 9}, []int{2, 3, 4, 5}},
		"top p": {Chooser{Never: []int{0, 1}, TopP: 0.6}, []int{2, 3}},
		"both":  {Chooser{Never: []int{0, 1}, TopP: 0.9, TopK: 1}, []int{2}},
		"never": {Chooser{TopP: 0.9}, []int{0, 1}},
	} {
		c.cfg.Rand, c.cfg.Temperature = seeded(), 1
		count := map[int]bool{}
		for range 1000 {
			token, err := c.cfg.Choose(scores)
			if err != nil {
				t.Fatal(err)
			}
			count[token] = true
		}
		for i := range scores {
			if count[i] != slices.Contains(c.want, i) {
				t.Errorf("%s: tokens %v, want %v", name, count, c.want)
				break
			}
		}
	}
	c := Chooser{Never: []int{0}, Rand: seeded(), Temperature: 1}
	for _, scores := range [][]float32{{1}, {1, float32(math.NaN())}} {
		if _, err := c.Choose(scores); err == nil {
			t.Errorf("%v: no error", scores)
		}
	}
}

// The shortcut must not change the result.
func TestLikely(t *testing.T) {
	rng := seeded()
	for range 200 {
		c := Chooser{Temperature: 1, TopK: rng.IntN(30), TopP: rng.Float64()}
		var sum float64
		for i := range 100 {
			w := math.Exp(-12 * rng.Float64())
			c.options, sum = append(c.options, option{i, w}), sum+w
		}
		all := slices.Clone(c.options)
		slices.SortStableFunc(all, func(a, b option) int { return int(math.Copysign(1, b.weight-a.weight)) })
		got, reached := c.limit(sum)
		var want float64
		for i, o := range got {
			if want += o.weight; all[i] != o {
				t.Fatalf("option %d is %v, want %v", i, o, all[i])
			}
		}
		enough := len(got) == 100 || len(got) == c.TopK || reached >= c.TopP*sum && reached-got[len(got)-1].weight < c.TopP*sum
		if math.Abs(want-reached) > 1e-9 || !enough {
			t.Fatalf("%d options with %v of %v, top k %d, top p %v", len(got), reached, sum, c.TopK, c.TopP)
		}
	}
}

// Tokens that a helper draws and Accept checks follow the distribution of the model.
func TestAccept(t *testing.T) {
	c := Chooser{Rand: seeded(), Temperature: 1}
	p, err := c.Distribution([]float32{2, 1, 0, -1})
	if err != nil {
		t.Fatal(err)
	}
	p = slices.Clone(p)
	q, _ := c.Distribution([]float32{0, 2, 1, 0})
	q = slices.Clone(q)
	count := make([]float64, 4)
	const n = 200000
	accepted := 0
	for range n {
		d := c.draw([]option{{0, q[0].P}, {1, q[1].P}, {2, q[2].P}, {3, q[3].P}}, 1)
		token, ok := c.Accept(d, p, q)
		count[token]++
		if ok {
			accepted++
		}
	}
	for i, o := range p {
		if math.Abs(count[i]/n-o.P) > 0.005 {
			t.Errorf("token %d: %.4f, want %.4f", i, count[i]/n, o.P)
		}
	}
	// The share of accepted tokens is the sum of min(p, q).
	share := 0.0
	for i := range p {
		share += min(p[i].P, q[i].P)
	}
	if math.Abs(float64(accepted)/n-share) > 0.005 {
		t.Errorf("accepted %.4f, want %.4f", float64(accepted)/n, share)
	}
	// The same distributions accept everything; a token the model never draws is replaced.
	if token, ok := c.Accept(1, p, p); !ok || token != 1 {
		t.Errorf("same: %d %v", token, ok)
	}
	if token, ok := c.Accept(9, p, []Probability{{9, 1}}); ok || token > 3 {
		t.Errorf("impossible: %d %v", token, ok)
	}
	if token, _ := c.Accept(0, []Probability{{0, 1}}, []Probability{{0, 0.5}}); token != 0 {
		t.Errorf("certain: %d", token)
	}
	if _, err := c.Distribution([]float32{float32(math.NaN())}); err == nil {
		t.Error("NaN")
	}
}

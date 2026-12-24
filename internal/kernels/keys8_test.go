package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestKeyCache8 compares attention over keys in 8 bits with that over float32, for a long
// question read in parts and single steps after it.
func TestKeyCache8(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 8))
	const heads, keyHeads, d = 4, 2, 16
	var full, small KeyCache
	if !small.Use8Bits() || small.Bits() != 8 || full.Bits() != 32 {
		t.Fatal("Use8Bits does not work on an empty cache")
	}
	worst := 0.0
	for _, steps := range []int{150, 120, 1, 1, 3} {
		a := Attention{Steps: steps, Keys: steps, Size: heads * d, Heads: heads, KeyHeads: keyHeads, Causal: true, Window: 200}
		q, k, v := random32(rng, steps*a.Size), random32(rng, steps*a.KeySize()), random32(rng, steps*a.KeySize())
		want, got := make([]float32, len(q)), make([]float32, len(q))
		AttentionCached(Workers(4), a, want, q, k, v, &full)
		AttentionCached(Workers(1), a, got, q, k, v, &small)
		for i := range want {
			worst = max(worst, math.Abs(float64(want[i]-got[i])))
		}
	}
	if worst > 0.03 {
		t.Errorf("8 bits differ by %v", worst)
	}
	if small.Len() != full.Len() || small.Bytes()*2 > full.Bytes() {
		t.Errorf("8 bits hold %d steps in %d bytes, float32 %d in %d", small.Len(), small.Bytes(), full.Len(), full.Bytes())
	}
	if small.Use8Bits() {
		t.Error("Use8Bits works on a cache that is not empty")
	}
	if !small.OnHost() {
		t.Error("the cache is not on the processor")
	}

	// A clone continues like the original.
	for _, c := range []*KeyCache{&full, &small} {
		c.Cut(200)
		copied, ok := c.Clone(250)
		if !ok || copied.Len() != 200 || copied.Bits() != c.Bits() {
			t.Fatalf("Clone gives %d steps, %v", copied.Len(), ok)
		}
		a := Attention{Steps: 1, Keys: 1, Size: heads * d, Heads: heads, KeyHeads: keyHeads, Causal: true}
		q, k, v := random32(rng, a.Size), random32(rng, a.KeySize()), random32(rng, a.KeySize())
		want, got := make([]float32, len(q)), make([]float32, len(q))
		AttentionCached(Workers(1), a, want, q, k, v, c)
		AttentionCached(Workers(1), a, got, q, k, v, &copied)
		for i := range want {
			if want[i] != got[i] {
				t.Fatalf("the clone answers %v instead of %v", got[i], want[i])
			}
		}
	}
	var empty KeyCache
	empty.Use8Bits()
	if c, ok := empty.Clone(3); !ok || c.Len() != 0 || c.Bits() != 8 {
		t.Error("an empty cache does not clone")
	}
	*CardOf(&full) = 1
	if _, ok := full.Clone(1); ok {
		t.Error("a cache on a device clones")
	}
	small.DropHost()
	if small.OnHost() || small.Bytes() != 0 {
		t.Error("DropHost keeps the keys")
	}
}

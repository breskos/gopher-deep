package grad

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/tensor"
)

func randomTensor(rng *rand.Rand, shape ...int) *tensor.Tensor {
	x, _ := tensor.New(shape...)
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	return x
}

// Packed weights on a device give the exact products of the rounded weights.
func TestPackedOnDevice(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 4))
	const in, out = 70, 20
	for _, bits := range []int{4, 8} {
		w, err := NewPackedWeights(out, in, bits, 4)
		if err != nil {
			t.Fatal(err)
		}
		for o := range out {
			w.SetRow(o, randomTensor(rng, in).Data())
		}
		x, b := randomTensor(rng, 3, in), randomTensor(rng, out)
		ref := &device.Reference{}
		tp := NewTape(NoGrad(), On(ref))
		y := tp.LinearPacked(tp.Const(x), w, tp.Const(b)).Data()
		if tp.Err() != nil || ref.Calls[device.LinearBlocks] != 1 {
			t.Fatalf("%v, %d calls", tp.Err(), ref.Calls[device.LinearBlocks])
		}
		row := make([]float32, in)
		for o := range out {
			w.Row(row, o)
			for r := range 3 {
				want := float64(b.Data()[o])
				for i, v := range row {
					want += float64(v) * float64(x.Data()[r*in+i])
				}
				if math.Abs(float64(y[r*out+o])-want) > 1e-4 {
					t.Fatalf("%d bits, row %d, output %d: %v, want %v", bits, r, o, y[r*out+o], want)
				}
			}
		}
		// The weights are copied once.
		tp = NewTape(NoGrad(), On(ref))
		tp.LinearPacked(tp.Const(x), w, nil).Data()
		if tp.Err() != nil {
			t.Fatal(tp.Err())
		}
		// With gradients, it runs on the processor.
		g := NewTape(On(ref))
		xv := g.Const(x)
		g.Track(xv)
		g.LinearPacked(xv, w, nil)
		if g.Err() != nil || ref.Calls[device.LinearBlocks] != 2 {
			t.Errorf("with gradients: %v, %d calls", g.Err(), ref.Calls[device.LinearBlocks])
		}
	}
}

// Cached attention on a device keeps the keys and values there and gives what the processor
// gives.
func TestCachedOnDevice(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 4))
	cfg := AttentionConfig{Heads: 4, KeyHeads: 2, Causal: true, Window: 5}
	var host, card KeyCache
	ref := &device.Reference{}
	for _, steps := range []int{3, 1, 2, 70} {
		q, k, v := randomTensor(rng, 1, steps, 16), randomTensor(rng, 1, steps, 8), randomTensor(rng, 1, steps, 8)
		a := NewTape(NoGrad())
		want := a.AttentionCached(a.Const(q), a.Const(k), a.Const(v), &host, cfg).Data()
		b := NewTape(NoGrad(), On(ref))
		got := b.AttentionCached(b.Const(q), b.Const(k), b.Const(v), &card, cfg).Data()
		if a.Err() != nil || b.Err() != nil {
			t.Fatal(a.Err(), b.Err())
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-5 {
				t.Fatalf("%d steps, value %d: %v, want %v", steps, i, got[i], want[i])
			}
		}
		if card.Len() != host.Len() || card.OnHost() {
			t.Fatalf("cache of %d steps, on the processor %v", card.Len(), card.OnHost())
		}
	}
	if ref.Calls[device.Attend] != 4 {
		t.Errorf("%d calls", ref.Calls[device.Attend])
	}
	one := func(opts ...Option) error {
		tp := NewTape(append(opts, NoGrad())...)
		x := tp.Const(randomTensor(rng, 1, 1, 16))
		y := tp.Const(randomTensor(rng, 1, 1, 8))
		tp.AttentionCached(x, y, y, &card, cfg)
		return tp.Err()
	}
	// The cache cannot move to the processor or to another device.
	if err := one(); !errors.Is(err, ErrValue) {
		t.Errorf("on the processor: %v", err)
	}
	if err := one(On(&device.Reference{})); !errors.Is(err, ErrValue) {
		t.Errorf("on another device: %v", err)
	}
	// Emptied, it can.
	card.Cut(0)
	if err := one(On(&device.Reference{})); err != nil {
		t.Errorf("emptied: %v", err)
	}
	// A cache on the processor stays there.
	tp := NewTape(NoGrad(), On(ref))
	x := tp.Const(randomTensor(rng, 1, 1, 16))
	y := tp.Const(randomTensor(rng, 1, 1, 8))
	tp.AttentionCached(x, y, y, &host, cfg)
	if tp.Err() != nil || !host.OnHost() {
		t.Errorf("processor cache with a device: %v", tp.Err())
	}
}

// The edges: small work stays on the processor unless AllOnDevice, a device without memory
// fails, and a cache moves only when it is empty.
func TestDevicePackedEdges(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	w, err := NewPackedWeights(16, 32, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	for o := range 16 {
		w.SetRow(o, randomTensor(rng, 32).Data())
	}
	x := randomTensor(rng, 1, 32)
	busy := &device.Reference{Least: 1 << 40}
	tp := NewTape(NoGrad(), On(busy))
	tp.LinearPacked(tp.Const(x), w, nil).Data()
	if tp.Err() != nil || busy.Calls[device.LinearBlocks] != 0 {
		t.Errorf("small work: %v, %d calls", tp.Err(), busy.Calls[device.LinearBlocks])
	}
	tp = NewTape(NoGrad(), On(busy), AllOnDevice())
	tp.LinearPacked(tp.Const(x), w, nil).Data()
	if tp.Err() != nil || busy.Calls[device.LinearBlocks] != 1 {
		t.Errorf("all on the device: %v, %d calls", tp.Err(), busy.Calls[device.LinearBlocks])
	}
	small := &device.Reference{Limit: 50}
	tp = NewTape(NoGrad(), On(small))
	tp.LinearPacked(tp.Const(x), w, nil)
	if !errors.Is(tp.Err(), ErrValue) {
		t.Errorf("no memory for the weights: %v", tp.Err())
	}

	cfg := AttentionConfig{Heads: 2, Causal: true, Scale: 0.5}
	q, k := randomTensor(rng, 1, 2, 8), randomTensor(rng, 1, 2, 8)
	var cache KeyCache
	tp = NewTape(NoGrad(), On(busy))
	tp.AttentionCached(tp.Const(q), tp.Const(k), tp.Const(k), &cache, cfg).Data()
	if tp.Err() != nil || busy.Calls[device.Attend] != 0 || !cache.OnHost() {
		t.Errorf("small attention: %v, %d calls", tp.Err(), busy.Calls[device.Attend])
	}
	cache = KeyCache{}
	tp = NewTape(NoGrad(), On(small))
	tp.AttentionCached(tp.Const(q), tp.Const(k), tp.Const(k), &cache, cfg)
	if !errors.Is(tp.Err(), ErrValue) {
		t.Errorf("no memory for the cache: %v", tp.Err())
	}
	// The scale counts, on the device as on the processor.
	var host, card KeyCache
	a := NewTape(NoGrad())
	want := a.AttentionCached(a.Const(q), a.Const(k), a.Const(k), &host, cfg).Data()
	b := NewTape(NoGrad(), On(&device.Reference{}))
	got := b.AttentionCached(b.Const(q), b.Const(k), b.Const(k), &card, cfg).Data()
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("value %d: %v, want %v", i, got[i], want[i])
		}
	}
	// Emptied, the cache comes back to the processor.
	card.Cut(0)
	a = NewTape(NoGrad())
	a.AttentionCached(a.Const(q), a.Const(k), a.Const(k), &card, cfg).Data()
	if a.Err() != nil || !card.OnHost() {
		t.Errorf("back on the processor: %v", a.Err())
	}
	// Wrong settings fail before anything moves.
	tp = NewTape(NoGrad(), On(&device.Reference{}))
	tp.AttentionCached(tp.Const(q), tp.Const(k), tp.Const(k), &cache, AttentionConfig{Heads: 3})
	if !errors.Is(tp.Err(), ErrValue) {
		t.Errorf("3 heads: %v", tp.Err())
	}
}

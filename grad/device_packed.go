package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// Language models on a device: packed weights stay there once copied, and so do the keys and
// values of their caches, so a step of a model runs there without a detour.

// linearPacked is LinearPacked on the device, for predictions.
func (o *onDevice) linearPacked(t *Tape, x *Var, w *PackedWeights, b *Var) *Var {
	if x == nil || w == nil || x.Dim(-1) != w.In || b != nil && !slices.Equal(b.shape, []int{w.Out}) || needs(x) || needs(b) {
		return nil
	}
	m := x.size() / w.In
	work := int64(m) * int64(w.In) * int64(w.Out)
	inputs := []*Var{x}
	if b != nil {
		inputs = append(inputs, b)
	}
	if !o.takes(t, work, inputs...) {
		return nil
	}
	copied, err := w.CopyOn(o.dev, func() (any, error) {
		words := w.Words()
		mem, err := o.dev.Alloc(len(words))
		if err != nil {
			return nil, err
		}
		return mem, o.dev.Write(mem, words)
	})
	if err != nil {
		return t.fail("LinearPacked", ErrValue, "%v", err)
	}
	t.work += work / 4
	y := o.result(t, append(slices.Clone(x.shape[:len(x.shape)-1]), w.Out), inputs...)
	var mb device.Memory
	if b != nil {
		mb = o.value(t, b)
	}
	o.run(t, device.LinearBlocks, memories{y.place.value.memory, o.value(t, x), copied.(device.Memory), mb}, []int{m, w.In, w.Out, w.Bits}, w.Unit())
	return o.record(t, y, nil)
}

// cardCache holds the keys and values of a KeyCache on a device.
type cardCache struct {
	dev          Device
	keys, values device.Memory
	rows         int // steps that fit
}

// attentionCached is AttentionCached on the device. The cache moves there with its first
// step, if it is empty; one that holds keys on the processor stays there.
func (o *onDevice) attentionCached(t *Tape, q, k, v *Var, cache *KeyCache, a kernels.Attention, scale float64) *Var {
	place := kernels.CardOf(cache)
	held, _ := (*place).(*cardCache)
	if cache.OnHost() && cache.Len() > 0 || cache.Bits() == 8 {
		return nil
	}
	if held != nil && held.dev != o.dev && cache.Len() > 0 {
		return t.fail("AttentionCached", ErrValue, "the cache is kept on another device")
	}
	if held != nil && held.dev != o.dev {
		held = nil
	}
	past, size, d := cache.Len(), a.KeySize(), a.Size/a.Heads
	keys := past + a.Steps
	work := 2 * int64(a.Steps) * int64(keys) * int64(a.Size)
	if !o.takes(t, work, q, k, v) && (held == nil || !o.takes(t, math.MaxInt64, q, k, v)) {
		return nil
	}
	if held == nil {
		held = &cardCache{dev: o.dev}
		*place = held
		cache.DropHost()
	}
	if keys > held.rows {
		// Room for twice as many steps, so that growing costs little.
		rows := max(keys, 2*held.rows, 64)
		var mk, mv device.Memory
		for _, m := range []*device.Memory{&mk, &mv} {
			var err error
			if *m, err = o.dev.Alloc(rows * size); err != nil {
				return t.fail("AttentionCached", ErrValue, "%v", err)
			}
		}
		if past > 0 {
			o.run(t, device.Copy, memories{mk, held.keys}, []int{0, 0, 0, past * size, 1, 1})
			o.run(t, device.Copy, memories{mv, held.values}, []int{0, 0, 0, past * size, 1, 1})
		}
		held.keys, held.values, held.rows = mk, mv, rows
	}
	o.run(t, device.Copy, memories{held.keys, o.value(t, k)}, []int{0, past * size, 0, a.Steps * size, 1, 1})
	o.run(t, device.Copy, memories{held.values, o.value(t, v)}, []int{0, past * size, 0, a.Steps * size, 1, 1})
	scores := o.alloc(t, a.Heads*a.Steps*keys)
	t.work += work
	y := o.result(t, q.shape, q, k, v)
	o.run(t, device.Attend, memories{y.place.value.memory, o.value(t, q), held.keys, held.values, scores},
		[]int{a.Steps, a.Heads, size / d, d, past, 1, a.Window}, float32(scale))
	o.release(scores)
	cache.SetLen(keys)
	return o.record(t, y, nil)
}

// scoreScale returns the factor of the scores of attention.
func scoreScale(a kernels.Attention, cfg AttentionConfig) float64 {
	if cfg.Scale != 0 {
		return cfg.Scale
	}
	return 1 / math.Sqrt(float64(a.Size/a.Heads))
}

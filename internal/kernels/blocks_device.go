package kernels

import (
	"math"
	"sync"
	"unsafe"
)

// What devices need of packed weights: their bytes, the unit of the scales, and a place to
// keep a copy on a device for as long as the weights live.

// blockCopies holds the copies of packed weights on devices. Blocks never change after they
// are filled, so a copy stays valid.
type blockCopies struct {
	mu sync.Mutex
	of map[any]any
}

// Words returns the memory of the weights as float32 values, bit for bit, for a device that
// takes float32 values only. Their layout is that of Blocks: panels of 16 outputs, block after
// block, with 16 scales and 16 smallest values as float16, then the planes.
func (b *Blocks) Words() []float32 {
	if len(b.data) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b.data[0])), len(b.data)/4)
}

// Unit returns the factor of all scales and smallest values.
func (b *Blocks) Unit() float32 { return b.unit }

// CopyOn returns the copy of the weights for key, usually a device, and makes it with make
// the first time. The copy lives as long as the weights.
func (b *Blocks) CopyOn(key any, make func() (any, error)) (any, error) {
	c := b.devices
	c.mu.Lock()
	defer c.mu.Unlock()
	if m, ok := c.of[key]; ok {
		return m, nil
	}
	m, err := make()
	if err != nil {
		return nil, err
	}
	c.of[key] = m
	return m, nil
}

// LinearWords computes y = x·wᵀ + b for m rows from the words of Blocks, exactly, without
// rounding the inputs: the computation of a device. b may be nil.
func LinearWords(y, x, words, b []float32, m, in, out, bits int, unit float32) {
	data := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), 4*len(words))
	w := &Blocks{In: in, Out: out, Bits: bits, blocks: (in + BlockSize - 1) / BlockSize, planes: bits / 4, unit: unit, data: data}
	row := make([]float32, in)
	for o := range out {
		w.Row(row, o)
		for r := range m {
			var s float64
			for i, v := range row {
				s += float64(v) * float64(x[r*in+i])
			}
			if b != nil {
				s += float64(b[o])
			}
			y[r*out+o] = float32(s)
		}
	}
}

// CardOf returns the place of a device's copy of the cache. A device that keeps the keys and
// values itself counts the steps with SetLen.
func CardOf(c *KeyCache) *any { return &c.card }

// SetLen sets the number of steps of a cache that a device keeps.
func (c *KeyCache) SetLen(n int) { c.n = n }

// OnHost reports whether the cache holds keys on the processor.
func (c *KeyCache) OnHost() bool { return c.keys != nil || c.small != nil && c.small.keys != nil }

// DropHost forgets the keys and values on the processor, for a cache that moves to a device.
func (c *KeyCache) DropHost() {
	c.keys, c.values = nil, nil
	if c.small != nil {
		*c.small = small8{}
	}
}

// AttendWords computes attention over a cache of keys and values that a device keeps: y
// [steps, heads·d] from q [steps, heads·d], keys and values [≥ past+steps, keyHeads·d]. The
// queries stand at the positions past to past+steps-1. With causal, a query sees the keys up
// to its own position, with window > 0 only the last window of them.
func AttendWords(y, q, keys, values []float32, steps, heads, keyHeads, d, past int, causal bool, window int, scale float32) {
	total := past + steps
	scores := make([]float64, total)
	for s := range steps {
		for h := range heads {
			kh := h / (heads / keyHeads)
			first, seen := 0, total
			if causal {
				seen = past + s + 1
				if window > 0 {
					first = max(seen-window, 0)
				}
			}
			qs := q[s*heads*d+h*d:][:d]
			top := math.Inf(-1)
			for j := first; j < seen; j++ {
				ks := keys[j*keyHeads*d+kh*d:][:d]
				var dot float64
				for i, v := range qs {
					dot += float64(v) * float64(ks[i])
				}
				scores[j] = dot * float64(scale)
				top = max(top, scores[j])
			}
			var sum float64
			for j := first; j < seen; j++ {
				scores[j] = math.Exp(scores[j] - top)
				sum += scores[j]
			}
			out := y[s*heads*d+h*d:][:d]
			for i := range out {
				var acc float64
				for j := first; j < seen; j++ {
					acc += scores[j] * float64(values[j*keyHeads*d+kh*d+i])
				}
				out[i] = float32(acc / sum)
			}
		}
	}
}

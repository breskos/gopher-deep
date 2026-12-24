package grad

import (
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/tensor"
)

// Attention computes softmax(q·kᵀ / sqrt(d))·v, the core of transformers, for
// queries q [batch, steps, size] and keys k and values v [batch, keys, size].
// The size is divided among the heads, which work independently with d =
// size/heads values each. If causal is true, a step sees only keys up to its
// own position. AttentionWith has more settings.
func (t *Tape) Attention(q, k, v *Var, heads int, causal bool) *Var {
	return t.AttentionWith(q, k, v, AttentionConfig{Heads: heads, Causal: causal})
}

// AttentionConfig holds the settings of Tape.AttentionWith.
type AttentionConfig struct {
	// Heads is the number of independent parts.
	Heads int
	// Causal lets a query see only keys up to its own position.
	Causal bool
	// Past is the number of keys that come before the first query, if keys of
	// earlier steps were kept. It matters only for Causal.
	Past int
	// Ignore hides keys, for example padding: one value per sample and key, or
	// nil. A query that sees no key at all gets zeros.
	Ignore []bool
	// KeyHeads is the number of heads of the keys and values, if neighboring heads of the
	// queries share them: k and v have KeyHeads·size/Heads values per step then. It must
	// divide Heads. Zero means as many as Heads. Large language models save memory with it.
	KeyHeads int
	// Window lets a query of Causal see only the last Window keys up to its own, as in
	// models with sliding windows. Zero means all.
	Window int
	// Scale multiplies the scores instead of 1/sqrt(size of a head), if it is not zero.
	Scale float64
}

// AttentionWeights tells how much every query looked at every key.
type AttentionWeights struct {
	// Weights holds [batch, heads, steps, keys]. Those of a query add up to 1.
	Weights *tensor.Tensor
}

// WatchAttention calls f with the weights of every Attention, in the order of
// the computation. The weights are copies.
func WatchAttention(f func(AttentionWeights)) Option { return func(t *Tape) { t.watch = f } }

// AttentionWith is Attention with more settings.
func (t *Tape) AttentionWith(q, k, v *Var, cfg AttentionConfig) *Var {
	if t.on != nil && cfg.Window == 0 && cfg.Scale == 0 {
		if y := t.on.attention(t, q, k, v, cfg); y != nil {
			return y
		}
	}
	a, ok := t.attends(q, k, v, cfg)
	if !ok {
		return t.failed()
	}
	n, size := q.shape[0], a.Weights()
	if cfg.Ignore != nil && len(cfg.Ignore) != n*a.Keys || cfg.Past < 0 {
		return t.fail("Attention", ErrValue, "%d values to ignore for %d samples with %d keys, past %d", len(cfg.Ignore), n, a.Keys, cfg.Past)
	}
	in, out := a.Keys*a.KeySize(), a.Steps*a.Size
	y := t.result(q.shape, q, k, v)
	t.work += int64(n) * int64(a.Work())
	forward, back := a.Scratch()
	if y.grad == nil && t.watch == nil && t.run > 1 && n == 1 && a.Steps*a.Keys >= tiledFrom && a.Heads > 1 {
		// One long sample, such as a whole recording: the heads are divided among workers.
		forward, _, size = a.TiledScratch()
		kept, scratch := t.buffer(size), t.buffer(a.Heads*forward)
		kernels.TiledHeads(t.run, sample(a, cfg.Ignore, 0), y.data, q.data, k.data, v.data, kept, scratch)
		t.release(kept)
		t.release(scratch)
		return y
	}
	if y.grad == nil && t.watch == nil && (t.run <= 1 || n == 1) { // no goroutines and no allocations
		if a.Steps*a.Keys >= tiledFrom {
			forward, _, size = a.TiledScratch()
		}
		weights, scratch := t.buffer(size), t.buffer(forward)
		for i := range n {
			if a.Steps*a.Keys >= tiledFrom {
				kernels.TiledForward(sample(a, cfg.Ignore, i), part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), weights, scratch)
			} else {
				kernels.AttentionForward(sample(a, cfg.Ignore, i), part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), weights, scratch)
			}
		}
		t.release(weights)
		t.release(scratch)
		return y
	}
	return t.attention(a, cfg.Ignore, y, q, k, v, back, forward)
}

// attends checks the arguments of an attention.
func (t *Tape) attends(q, k, v *Var, cfg AttentionConfig) (kernels.Attention, bool) {
	if !t.ready("Attention", q, k, v) {
		return kernels.Attention{}, false
	}
	return t.checkAttention(q, k, v, cfg)
}

// checkAttention checks the shapes and settings of an attention whose inputs are valid.
func (t *Tape) checkAttention(q, k, v *Var, cfg AttentionConfig) (kernels.Attention, bool) {
	a := kernels.Attention{Steps: q.Dim(1), Keys: k.Dim(1), Size: q.Dim(2), Heads: cfg.Heads, KeyHeads: cfg.KeyHeads, Causal: cfg.Causal, Past: cfg.Past,
		Window: cfg.Window, Scale: cfg.Scale}
	if a.Window < 0 || a.Window > 0 && !a.Causal || math.IsNaN(a.Scale) || math.IsInf(a.Scale, 0) {
		t.fail("Attention", ErrValue, "window %d without Causal, or scale %v", a.Window, a.Scale)
		return a, false
	}
	if a.Heads < 1 || a.Size%a.Heads != 0 {
		t.fail("Attention", ErrValue, "%d values cannot be divided among %d heads", a.Size, a.Heads)
		return a, false
	}
	if a.KeyHeads < 0 || a.KeyHeads > 0 && a.Heads%a.KeyHeads != 0 {
		t.fail("Attention", ErrValue, "%d heads cannot share %d heads of keys", a.Heads, a.KeyHeads)
		return a, false
	}
	if len(q.shape) != 3 || len(k.shape) != 3 || !slices.Equal(k.shape, v.shape) || k.shape[0] != q.shape[0] || k.shape[2] != a.KeySize() {
		t.fail("Attention", ErrShape, "queries %v, keys %v, values %v", q.shape, k.shape, v.shape)
		return a, false
	}
	return a, true
}

// sample returns the settings for sample i of a batch.
func sample(a kernels.Attention, ignore []bool, i int) kernels.Attention {
	if ignore != nil {
		a.Ignore = ignore[i*a.Keys : (i+1)*a.Keys]
	}
	return a
}

// attention computes y on several goroutines and keeps the weights for the
// gradients.
func (t *Tape) attention(a kernels.Attention, ignore []bool, y, q, k, v *Var, back, forward int) *Var {
	n, size := q.shape[0], a.Weights()
	in, out := a.Keys*a.KeySize(), a.Steps*a.Size
	if t.watch == nil && a.Steps*a.Keys >= tiledFrom {
		return t.tiled(a, ignore, y, q, k, v)
	}
	weights := t.buffer(n * size)
	t.eachWithScratch(n, forward, func(i int, scratch []float32) {
		kernels.AttentionForward(sample(a, ignore, i), part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(weights, i, size), scratch)
	})
	if t.watch != nil {
		w, err := tensor.FromSlice(slices.Clone(weights), n, a.Heads, a.Steps, a.Keys)
		if err != nil {
			return t.fail("Attention", ErrShape, "%v", err)
		}
		t.watch(AttentionWeights{w})
	}
	if y.grad == nil {
		t.release(weights)
		return y
	}
	return t.record(y, func() {
		t.eachWithScratch(n, back, func(i int, scratch []float32) {
			kernels.AttentionBackward(sample(a, ignore, i), part(q.grad, i, out), part(k.grad, i, in), part(v.grad, i, in), part(y.grad, i, out),
				part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(weights, i, size), scratch)
		})
		t.release(weights)
	})
}

// tiledFrom is the number of queries times keys from which attention is computed in tiles,
// without keeping its weights: they would need much memory, and tiles stay in the cache.
const tiledFrom = 128 * 128

// tiled is attention with kernels.TiledForward, which keeps one value per head and query
// instead of the weights.
func (t *Tape) tiled(a kernels.Attention, ignore []bool, y, q, k, v *Var) *Var {
	n := q.shape[0]
	in, out := a.Keys*a.KeySize(), a.Steps*a.Size
	forward, back, size := a.TiledScratch()
	kept := t.buffer(n * size)
	t.eachWithScratch(n, forward, func(i int, scratch []float32) {
		kernels.TiledForward(sample(a, ignore, i), part(y.data, i, out), part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(kept, i, size), scratch)
	})
	if y.grad == nil {
		t.release(kept)
		return y
	}
	return t.record(y, func() {
		t.eachWithScratch(n, back, func(i int, scratch []float32) {
			kernels.TiledBackward(sample(a, ignore, i), part(q.grad, i, out), part(k.grad, i, in), part(v.grad, i, in), part(y.grad, i, out),
				part(q.data, i, out), part(k.data, i, in), part(v.data, i, in), part(y.data, i, out), part(kept, i, size), scratch)
		})
		t.release(kept)
	})
}

// Angles holds the turns of a rotary position embedding for some steps, see NewAngles.
type Angles = kernels.Angles

// RotarySpeeds returns by how much every pair of the d values of a head turns from one step
// to the next. The usual base is 10000; larger ones suit longer sequences.
func RotarySpeeds(d int, base float64) []float64 { return kernels.RotarySpeeds(d, base) }

// NewAngles computes the turns for steps from first on, one for every speed. Layers with
// the same speeds can share them.
func NewAngles(first, steps int, speeds []float64) *Angles {
	return kernels.NewAngles(max(first, 0), max(steps, 0), speeds)
}

// Rotary turns the values of queries or keys x [batch, steps, size] by angles
// that depend on the position of the step, known as rotary position embedding.
// Attention between turned queries and keys then depends on their distance.
// first is the position of the first step. size/heads must be even. RotaryWith has more
// settings.
func (t *Tape) Rotary(x *Var, heads, first int) *Var {
	if x == nil || len(x.shape) != 3 || heads < 1 || x.shape[2]%(2*heads) != 0 {
		if t.valid("Rotary", x) {
			t.fail("Rotary", ErrShape, "%v for %d heads, which need an even number of values each", x.shape, heads)
		}
		return t.failed()
	}
	return t.RotaryWith(x, NewAngles(first, x.shape[1], RotarySpeeds(x.shape[2]/heads, 10000)))
}

// RotaryWith is Rotary with given turns. The number of heads follows from them.
func (t *Tape) RotaryWith(x *Var, a *Angles) *Var {
	if t.on != nil {
		if y := t.on.rotary(t, x, a); y != nil {
			return y
		}
	}
	if !t.ready("Rotary", x) {
		return t.failed()
	}
	if a == nil || len(x.shape) != 3 || a.Pairs() == 0 || x.shape[2]%(2*a.Pairs()) != 0 || x.shape[1] > a.Steps() {
		return t.fail("Rotary", ErrShape, "%v does not fit the angles", x.shape)
	}
	y := t.result(x.shape, x)
	n, size := len(x.data)/x.shape[0], x.shape[2]
	for i := range x.shape[0] {
		kernels.Rotate(part(y.data, i, n), part(x.data, i, n), size, a, false)
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for i := range x.shape[0] {
			kernels.Rotate(part(x.grad, i, n), part(y.grad, i, n), size, a, true)
		}
	})
}

// KeyCache keeps the keys and values of earlier steps for AttentionCached. The zero value is
// empty.
type KeyCache = kernels.KeyCache

// AttentionCached is Attention with Causal for the next steps of one sequence: q, k and v
// [1, steps, size] belong only to the new steps, and those of the earlier ones come from the
// cache, which then also holds the new ones. It has no gradients.
func (t *Tape) AttentionCached(q, k, v *Var, cache *KeyCache, cfg AttentionConfig) *Var {
	// On a device, the values stay where they are.
	if !t.valid("AttentionCached", q, k, v) {
		return t.failed()
	}
	a, ok := t.checkAttention(q, k, v, cfg)
	if !ok {
		return t.failed()
	}
	if cache == nil || q.shape[0] != 1 || a.Steps != a.Keys || cfg.Ignore != nil || cfg.Past != 0 || t.watch != nil {
		return t.fail("AttentionCached", ErrValue, "it needs a cache, one sequence, as many keys as queries, and neither Ignore, Past nor WatchAttention")
	}
	if needs(q) || needs(k) || needs(v) {
		return t.fail("AttentionCached", ErrValue, "it has no gradients")
	}
	if t.on != nil {
		if y := t.on.attentionCached(t, q, k, v, cache, a, scoreScale(a, cfg)); y != nil {
			return y
		}
		if !t.ready("AttentionCached", q, k, v) {
			return t.failed()
		}
	}
	if card := kernels.CardOf(cache); *card != nil {
		if cache.Len() > 0 {
			return t.fail("AttentionCached", ErrValue, "the cache is kept on a device")
		}
		*card = nil
	}
	y := t.result(q.shape, q, k, v)
	t.work += 2 * int64(a.Steps) * int64(cache.Len()+a.Keys) * int64(a.Size)
	kernels.AttentionCached(t.run, a, y.data, q.data, k.data, v.data, cache)
	return y
}

// SetPadding tells the layers after an Embedding which steps of a batch
// contain only padding: one value per sample and step. nil means unknown.
func (t *Tape) SetPadding(padding []bool) { t.padding = padding }

// Padding returns the value of SetPadding since the last Reset.
func (t *Tape) Padding() []bool { return t.padding }

// SetCondition gives values [n, ...] about every sample of a batch to the layers
// that follow, for example what a network should draw. nil means none.
func (t *Tape) SetCondition(v *Var) { t.condition = v }

// Condition returns the value of SetCondition since the last Reset.
func (t *Tape) Condition() *Var { return t.condition }

// Modulate returns x·(1+scale) + shift. scale and shift [n, values] have one value
// per sample for every channel of images and volumes [n, channels, ...], or for
// every value of the last dimension of everything else.
func (t *Tape) Modulate(x, scale, shift *Var) *Var {
	if t.on != nil {
		if y := t.on.modulate(t, x, scale, shift); y != nil {
			return y
		}
	}
	if !t.ready("Modulate", x, scale, shift) {
		return t.failed()
	}
	dim := len(x.shape) - 1
	if len(x.shape) >= 4 {
		dim = 1
	}
	if dim < 1 || !slices.Equal(scale.shape, []int{x.shape[0], x.shape[dim]}) || !slices.Equal(scale.shape, shift.shape) {
		return t.fail("Modulate", ErrShape, "%v with %v and %v", x.shape, scale.shape, shift.shape)
	}
	n, values := x.shape[0], x.shape[dim]
	y := t.result(x.shape, x, scale, shift)
	size := len(x.data) / n
	if dim == 1 { // also for rows, which are channels of a single value
		each := size / values
		for c := range n * values {
			f, d := 1+scale.data[c], shift.data[c]
			out := y.data[c*each : (c+1)*each]
			for i, v := range x.data[c*each : (c+1)*each] {
				out[i] = f*v + d
			}
		}
		if y.grad == nil {
			return y
		}
		return t.record(y, func() {
			for c := range n * values {
				gy := y.grad[c*each : (c+1)*each]
				if x.grad != nil {
					kernels.Axpy(1+scale.data[c], gy, x.grad[c*each:(c+1)*each])
				}
				var sum, product float32
				for i, v := range x.data[c*each : (c+1)*each] {
					sum += gy[i]
					product += gy[i] * v
				}
				if scale.grad != nil {
					scale.grad[c] += product
				}
				if shift.grad != nil {
					shift.grad[c] += sum
				}
			}
		})
	}
	steps := size / values
	for r := range n * steps {
		f, d := part(scale.data, r/steps, values), part(shift.data, r/steps, values)
		out := part(y.data, r, values)
		for i, v := range part(x.data, r, values) {
			out[i] = (1+f[i])*v + d[i]
		}
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		for r := range n * steps {
			f, in, gy := part(scale.data, r/steps, values), part(x.data, r, values), part(y.grad, r, values)
			gx, gf, gd := part(x.grad, r, values), part(scale.grad, r/steps, values), part(shift.grad, r/steps, values)
			for i, g := range gy {
				if gx != nil {
					gx[i] += (1 + f[i]) * g
				}
				if gf != nil {
					gf[i] += in[i] * g
				}
				if gd != nil {
					gd[i] += g
				}
			}
		}
	})
}

// LayerNorm normalizes the last dimension of x to mean 0 and deviation 1, then
// multiplies by gain and adds shift. Both have one value per element of the
// last dimension.
func (t *Tape) LayerNorm(x, gain, shift *Var) *Var {
	return t.LayerNormWith(x, gain, shift, kernels.NormEps)
}

// LayerNormWith is LayerNorm with another small number that is added to the
// variance, so that rows of equal values do not divide by zero. LayerNorm uses
// 1e-5.
func (t *Tape) LayerNormWith(x, gain, shift *Var, epsilon float64) *Var {
	if t.on != nil {
		if y := t.on.layerNorm(t, x, gain, shift, epsilon); y != nil {
			return y
		}
	}
	if !t.ready("LayerNorm", x, gain, shift) {
		return t.failed()
	}
	n := x.Dim(-1)
	if len(gain.data) != n || len(shift.data) != n {
		return t.fail("LayerNorm", ErrShape, "input %v, gain %v, shift %v", x.shape, gain.shape, shift.shape)
	}
	if !(epsilon > 0) {
		return t.fail("LayerNorm", ErrValue, "epsilon %v", epsilon)
	}
	rows := len(x.data) / n
	y := t.result(x.shape, x, gain, shift)
	if t.run.Serial(rows, 5*n) {
		kernels.LayerNorm(y.data, x.data, gain.data, shift.data, n, epsilon)
	} else {
		t.run.Do(rows, 5*n, func(lo, hi int) {
			kernels.LayerNorm(y.data[lo*n:hi*n], x.data[lo*n:hi*n], gain.data, shift.data, n, epsilon)
		})
	}
	if y.grad == nil {
		return y
	}
	return t.record(y, func() {
		kernels.LayerNormGrad(x.grad, gain.grad, shift.grad, y.grad, x.data, gain.data, n, epsilon)
	})
}

// RMSNorm divides every row of the last dimension by the square root of its mean square and
// multiplies by gain. Many language models use it instead of LayerNorm. epsilon is added to
// the mean, 1e-5 or 1e-6 are common.
func (t *Tape) RMSNorm(x, gain *Var, epsilon float64) *Var {
	if t.on != nil {
		if y := t.on.rmsNorm(t, x, gain, epsilon); y != nil {
			return y
		}
	}
	if !t.ready("RMSNorm", x, gain) {
		return t.failed()
	}
	n := x.Dim(-1)
	if len(gain.data) != n {
		return t.fail("RMSNorm", ErrShape, "input %v and gain %v", x.shape, gain.shape)
	}
	if !(epsilon > 0) {
		return t.fail("RMSNorm", ErrValue, "epsilon %v", epsilon)
	}
	y := t.result(x.shape, x, gain)
	kernels.RMSNorm(y.data, x.data, gain.data, n, epsilon)
	if y.grad == nil {
		return y
	}
	return t.record(y, func() { kernels.RMSNormGrad(x.grad, gain.grad, y.grad, x.data, gain.data, n, epsilon) })
}

// GELU returns x·P(X <= x) for a normal distribution, a smooth variant of ReLU
// that transformers use.
func (t *Tape) GELU(x *Var) *Var { return t.apply("GELU", kernels.GELU, x) }

// Erf returns the error function of every value: the probability that a value of
// a normal distribution with deviation 1/√2 lies between -x and x.
func (t *Tape) Erf(x *Var) *Var { return t.apply("Erf", kernels.Erf, x) }

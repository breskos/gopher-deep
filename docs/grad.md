# Automatic differentiation

Package `grad` computes gradients. You need it for layers, losses or training loops of your own; `nn.Fit` uses it for you.

```go
t := grad.NewTape()
y := t.Tanh(t.Linear(t.Const(x), t.Param(w), t.Param(b)))
loss := t.MSE(y, t.Const(target))
if err := t.Backward(loss); err != nil {
	return err
}
// w.Grad and b.Grad now hold the gradients
```

A `Tape` records operations while they run. `Backward` walks the record in reverse and **adds** to `Param.Grad`; call `ZeroGrad` before the next step.

## Operations

| Group | Operations |
| --- | --- |
| Arithmetic | `Add`, `Sub`, `Mul`, `Div`, `Scale`, `MatMul`, `Linear` |
| Functions | `Exp`, `Log`, `Sqrt`, `Pow`, `Abs`, `Clamp`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax` |
| Reduce | `Sum`, `Mean`, `MeanLast`, `MaxLast` |
| Shape | `Reshape`, `Concat`, `Slice`, `Transpose`, `ReverseSteps` |
| Losses | `CrossEntropy`, `SoftCrossEntropy`, `BinaryCrossEntropy`, `MSE`, `Huber` |
| Images | `Conv2D`, `GroupedConv2D`, `ConvTranspose2D`, `Upsample2D`, `MaxPool2D`, `AvgPool2D` |
| Sequences | `Embedding`, `GRU`, `LSTM`, `Windows`, `Step`, `MeanSteps`, `MaxSteps`, `Attention`, `AttentionWith`, `AttentionCached`, `Rotary`, `RotaryWith` |
| Normalization, training | `BatchNorm`, `GroupNorm`, `LayerNorm`, `RMSNorm`, `Normalize`, `Dropout` |

Read results with `Var.Data`, or `Var.Item` for a single value. A `Param` comes from `net.Params()` or, without a network, from `grad.NewParam(name, value)`.

## More control

| Function | Purpose |
| --- | --- |
| `t.Track(x)` | Compute the gradient of an input too, see `x.Grad()` after `Backward` |
| `grad.FixedParams()` | Leave out the gradients of all parameters, which saves time if only `Track` matters |
| `grad.ActiveDropout(rng)` | Keep `Dropout` on for predictions, to see how sure a network is |
| `grad.WatchAttention(f)` | Read the weights of every attention |
| `t.SetPadding`, `t.Padding` | Tell later layers which steps are only padding |
| `t.Fail(err)` | Report a problem from the forward pass of your own layer |
| `t.Work()` | Count the multiply-adds so far |

## A training loop of your own

`nn.Fit` is enough for most tasks. For everything else, for example two networks that learn from each other, write the loop yourself:

```go
opt := nn.DefaultAdam()
t := grad.NewTape(grad.Training(rng), grad.Workers(runtime.GOMAXPROCS(0)))
for step := range steps {
	b, err := train.Batch(indices(step)) // your choice of samples
	if err != nil {
		return err
	}
	for _, p := range net.Params() {
		p.ZeroGrad()
	}
	t.Reset()
	loss := nn.CrossEntropy(t, net.Forward(t, t.Const(b.X)), b)
	if err := t.Backward(loss); err != nil {
		return err
	}
	for i, p := range net.Params() {
		if p.Grad != nil && !p.Buffer && !p.Frozen {
			opt.Step(i, p.Value.Data(), p.Grad.Data(), 0.001)
		}
	}
}
```

## Errors

Operations return no errors. The tape keeps the first one, later operations do nothing, and `Backward` and `Err` return it:

```
grad: MatMul: shape mismatch: [4 3] and [5 2]
```

If you run a forward pass without `Backward`, check `t.Err()`. The errors work with `errors.Is`: `ErrShape`, `ErrValue`, `ErrVar`, `ErrNoGrad`.

## Broadcasting

In `Add`, `Sub`, `Mul` and `Div` the second value may have

- the same shape: `[32 10]` and `[32 10]`,
- the shape of the last dimensions: `[32 10]` and `[10]`, applied to every sample,
- a single value: `[32 10]` and `[1]`.

Everything else is an error. This is less than NumPy allows, and it catches mistakes that NumPy hides.

## Reusing memory

`Reset` empties the tape and keeps its memory for the next pass. All `Var`s from before become invalid; using one is an error, not a silent mistake. Copy data you want to keep.

| Option | Effect |
| --- | --- |
| `NoGrad()` | Forward pass only, for predictions. No gradients, no allocations after the first pass |
| `Training(rng)` | Enables `Dropout` and similar operations |
| `Workers(n)` | Up to n goroutines for large operations, with the same result for every n |

## Many cores

`Workers` divides single operations. For whole networks, `Split` is much faster: it divides the samples into parts and computes them at the same time, forward and backward.

```go
t := grad.NewTape(grad.Workers(runtime.GOMAXPROCS(0)))
out := t.Split(8, t.Const(batch), net.Forward)
```

The function gets a tape of its own for every part. It must treat every sample on its own and must not change anything outside of its tape. `BatchNorm` is the exception: it still uses the mean and variance of all samples. The gradients of all parts are added up in a fixed order, so the number of workers does not change the result.

## Correctness

Every operation is a pair of functions, forward and gradient. Tests compare each gradient with a numerical derivative in float64, with a tolerance of 1e-6, and check a second time in float32 that the tape connects them correctly.

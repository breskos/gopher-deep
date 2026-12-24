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
| Arithmetic | `Add`, `Sub`, `Mul`, `Div`, `Scale`, `MatMul`, `Linear`, `Einsum` |
| Functions | `Exp`, `Log`, `Sqrt`, `Pow`, `Abs`, `Clamp`, `ReLU`, `LeakyReLU`, `PReLU`, `GELU`, `SiLU`, `Mish`, `HardSwish`, `Softplus`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax`, `Quantize` |
| Reduce | `Sum`, `Mean`, `MeanLast`, `MaxLast`, `TopK` |
| Shape | `Reshape`, `Concat`, `Slice`, `Transpose`, `ReverseSteps` |
| Losses | `CrossEntropy`, `SoftCrossEntropy`, `BinaryCrossEntropy`, `MSE`, `Huber` |
| Images | `Conv2D`, `GroupedConv2D`, `ConvTranspose2D`, `Upsample2D`, `MaxPool2D`, `AvgPool2D` |
| Sequences | `Embedding`, `GRU`, `LSTM`, `Windows`, `Step`, `MeanSteps`, `MaxSteps`, `Attention`, `AttentionWith`, `AttentionCached`, `Rotary`, `RotaryWith` |
| Normalization, training | `BatchNorm`, `GroupNorm`, `LayerNorm`, `RMSNorm`, `Normalize`, `Dropout` |
| Frequencies, complex values | `FFT`, `IFFT`, `RFFT`, `IRFFT`, `CMul`, `Conj`, `Magnitude`, `Power` |
| Derivatives | `Grad`, `Along`, and the functions `Jacobian`, `Hessian`, `PerSample` |

Read results with `Var.Data`, or `Var.Item` for a single value. A `Param` comes from `net.Params()` or, without a network, from `grad.NewParam(name, value)`.

## Products with Einsum

`Einsum` describes a product by the names of the dimensions. Letters that are missing after the arrow are added up:

```go
y := t.Einsum("bij,bjk->bik", a, b)   // pairs of matrices
y := t.Einsum("i,j->ij", a, b)        // every value times every other
y := t.Einsum("...i,i->...", x, w)    // the dots stand for any other dimensions
```

It is as fast as `MatMul` where it can use it, and the clearest way to write products of more than two dimensions. More than two inputs are multiplied from left to right.

## The largest values

```go
values, positions := t.TopK(x, 3) // along the last dimension, the largest first
```

Only the chosen values receive a gradient. The positions are plain numbers for your own code, in the same order as `values.Data()`.

## Rounding to 8 bits

```go
y := t.Quantize(x, 0.05, 128, 0, 255) // as uint8 with a scale of 0.05 and the zero at 128
```

The values become the nearest ones that 8 bits can hold, exactly as `QuantizeLinear` and `DequantizeLinear` of ONNX compute them. The gradient passes through unchanged inside the range, so a network can learn with the rounding it will meet later.

## Attention with a window

`AttentionConfig.Window` lets every query see only the last keys up to its own, as language models with sliding windows do, and `Scale` replaces the usual 1/√d. Both work with `AttentionWith` and `AttentionCached`, with gradients.

## Derivatives of derivatives

`Backward` adds gradients to the parameters. `Grad` returns them as values on the tape instead, which can be computed with and derived again:

```go
x := t.Const(points) // [n, 1]
t.Track(x)           // Grad derives by it
u := net.Forward(t, x)
du := t.Grad(t.Sum(u), x)[0]   // u' of every sample
ddu := t.Grad(t.Sum(du), x)[0] // u''
loss := t.MSE(ddu, t.Const(want))
err := t.Backward(loss) // the gradients of the weights, through both derivatives
```

The samples do not influence each other, so the derivative of the sum is that of every sample by its own input. This is how networks learn to obey equations of physics, as in the example [equation](../examples/equation); it also gives penalties on gradients and products of the Hessian with a vector.

`Grad` knows the operations of dense networks: `Add`, `Sub`, `Mul`, `Div`, `Scale`, `AddScalar`, `MatMul`, `Linear`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Exp`, `Log`, `Sqrt`, `Abs`, `SiLU`, `Softplus`, `Pow`, `Clamp`, `Reshape`, `Sum`, `Mean`, `Concat`, `Slice`, `Transpose` and `MSE`. Another operation between `x` and `y` is an error that names it. It works on the processor, and it changes no gradient of `Backward`.

## Derivatives forward, Jacobian and Hessian

`Along` returns how a result changes when its input moves in one direction: the Jacobian matrix times that direction, without building the matrix. It runs `Grad` twice, so it knows the same operations, and its result can be derived again:

```go
x := t.Param(p)
y := net.Forward(t, x)
dy := t.Along(y, x, t.Const(direction)) // the shape of y
```

`Jacobian` and `Hessian` build the whole matrix of a function at one point. `Jacobian` derives row by row or, if the result has more values than the input, column by column with `Along`:

```go
j, err := grad.Jacobian(func(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Tanh(t.Linear(x, t.Const(w), nil))
}, x) // [len(result), len(x)]

h, err := grad.Hessian(func(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Sum(t.Mul(x, t.Mul(x, x)))
}, x) // [len(x), len(x)]
```

Both are tested against numerical derivatives. They suit small inputs: every row costs one pass back.

## Gradients per sample

`Backward` adds the gradients of all samples. `PerSample` keeps them apart: `grads[i][j]` belongs to sample `i` and parameter `j`. The loss may use every operation:

```go
grads, err := grad.PerSample(net.Params(), len(rows), func(t *grad.Tape, i int) *grad.Var {
	return t.CrossEntropy(net.Forward(t, t.Const(rows[i])), labels[i:i+1])
})
```

It shows which samples pull a network in which direction, and it is what private training needs, which limits the gradient of every sample before adding them. The gradients that the parameters had before stay as they were. Go has no way to rewrite a function for a whole batch, so the samples run one after another, each with all cores for its operations.

## Frequencies

`FFT` computes the discrete Fourier transform along the last dimension, for every length: fastest for powers of two, with Bluestein's method for the others, and with float64 inside. A complex value is a `Complex` with a real and an imaginary part, two values of the same shape. For real signals, `RFFT` returns the frequencies 0 to n/2 and `IRFFT` turns them back:

```go
c := t.RFFT(signal)                                       // [batch, n/2+1]
kept := grad.Complex{Re: t.Mul(c.Re, gains), Im: t.Mul(c.Im, gains)}
clean := t.IRFFT(kept, n)                                 // [batch, n]
strength := t.Magnitude(c)                                // how strong every frequency is
```

All of them have gradients, so a network can learn in frequencies: the example [fourier](../examples/fourier) learns a gain for every frequency and finds the two tones in a noisy signal by itself. `CMul`, `Conj`, `Magnitude` and `Power` compute with complex values; `Re` and `Im` work with every other operation. `Grad` cannot derive through a transform.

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

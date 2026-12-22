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

## Correctness

Every operation is a pair of functions, forward and gradient. Tests compare each gradient with a numerical derivative in float64, with a tolerance of 1e-6, and check a second time in float32 that the tape connects them correctly.

# Layers

A network is a list of layers. The input shape describes one sample; every layer works out its own input size, and `nn.New` reports mistakes with the index of the layer:

```
nn: layer 2 (dense): input [128]: outputs must be positive, got 0
```

| Layer | Purpose |
| --- | --- |
| `Dense(n)` | Every output depends on every input. Works on the last dimension. |
| `ReLU()`, `Sigmoid()`, `Tanh()` | Activations. Use `ReLU` between layers unless you have a reason not to. |
| `LeakyReLU(slope)`, `GELU()`, `SiLU()`, `ReLU6()` | Variants of `ReLU` |
| `HardSwish()`, `Mish()`, `PReLU()`, `Softplus()` | More variants, see [which activation](#which-activation) |
| `Dropout(rate)` | Drops random values during training to reduce overfitting |
| `Flatten()` | Turns every sample into one row, for example between image layers and `Dense` |
| `Reshape(shape...)` | Gives every sample a new shape with the same number of values |
| `Sequential(layers...)` | Several layers as one |
| `Parallel(layers...)` | Several layers with the same input; their results stand side by side |
| `Skip(layers...)` | Input and result side by side |
| `Conv`, `ConvTranspose`, `Upsample`, `MaxPool`, `AvgPool`, `GlobalAvgPool`, `ChannelsLast`, `PixelSteps` | For images, see [images](images.md), and for [volumes](volumes.md) |
| `Embedding`, `GRU`, `LSTM`, `Conv1D`, `LastStep`, `MeanSteps`, `MaxSteps` | For time series and text, see [sequences](sequences.md) |
| `Towers`, `Twins`, `UnitLength`, `Dot` | For [similarity](similarity.md) |
| `Linked`, `Message`, `LinkAttention` | For [graphs](graphs.md) |
| `Conditional`, `Modulate`, `Variational` | For networks that [create](generate.md) something, and for [extra values](#extra-values) that change what a network does |
| `Recompute(layers...)` | Saves memory in training, see [training](training.md#little-memory) |
| `Attention`, `Positions`, `LayerNorm`, `GELU` | For [transformers](transformers.md) |
| `RMSNorm`, `SwiGLU`, `Attention` with `Rotary` and `KeyHeads` | The parts of newer [language models](language.md) |
| `BatchNorm()`, `GroupNorm(groups)`, `Residual(layers...)` | For deep networks, see [images](images.md) |

The last layer returns raw values. Do not add a softmax: the loss and `Scores` take care of it.

## Which activation

An activation decides how much of a value goes on to the next layer. Without one, several layers can do no more than a single one.

| Activation | When |
| --- | --- |
| `ReLU` | The first choice for images and tables: fast and good |
| `GELU`, `SiLU` | Transformers and newer networks for images |
| `HardSwish` | Like `SiLU`, but as fast as `ReLU`: for small devices |
| `Mish` | Another smooth variant, known from networks that find objects |
| `LeakyReLU`, `PReLU` | If many neurons stop learning. `PReLU` learns the slope for negative values by itself, one per channel of an image or per value |
| `Softplus` | Results that must be positive, such as a width or a duration |
| `Sigmoid`, `Tanh` | Results between 0 and 1, or -1 and 1; between many layers, learning becomes slow |

To load a network from elsewhere, take the activation it was trained with. Otherwise the choice matters less than the learning rate.

## Any connections

`nn.Graph` is a layer whose steps can use the result of every earlier step. Use it if `Residual`, `Skip` and `Parallel` are not enough:

```go
nn.Graph(
	nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(8)}, // 1: 0 is the input
	nn.Node{Op: "sigmoid", In: []int{1}},                   // 2
	nn.Node{Op: "layer", In: []int{0}, Layer: nn.Dense(8)}, // 3
	nn.Node{Op: "multiply", In: []int{2, 3}},               // 4: the output
)
```

It is saved and exported like the other layers, and [`onnx.Load`](onnx.md) uses it for networks of other programs. The documentation of the function lists all operations. Among them are `topk`, the largest values of the last dimension or their positions, and `quantize`, which rounds values as 8 bits do: a network learns with it how it will compute later with 8 bits.

## Extra values

Sometimes the work of a network depends on a few extra values: the class of the image that it should draw, the kind of machine whose sound it hears. As one more input at the start, they get lost in a deep network. `Conditional` gives them to every `Modulate` inside, which stretches and shifts the channels accordingly:

```go
nn.Conditional(
	nn.Input{Shape: []int{3, 32, 32}, Layers: []nn.Layer{
		nn.Conv(32, 3), nn.GroupNorm(8), nn.Modulate(), nn.SiLU(), nn.GlobalAvgPool(),
	}},
	nn.Input{Shape: []int{5}, Layers: []nn.Layer{nn.Dense(32), nn.SiLU()}},
)
```

The input is one row with both parts, as `data.Join` creates it. `Modulate` starts without any effect, so a network can only win by it.

## Parts of a network

`net.Slice(0, 4)` returns the first four layers as a network of their own, `net.Tower(1)` those for the second input of `Inputs` or `Towers`. Both are copies. `net.WriteSummary` shows the numbers of the layers.

## Your own layers

A layer has two methods. `Build` creates the parameters and returns the output shape, `Forward` computes the output. Gradients are automatic.

```go
type gated struct {
	size        int
	value, gate nn.Layer
	scale       *grad.Param
}

func (g *gated) Build(b *nn.Builder, in []int) ([]int, error) {
	if g.scale != nil {
		return nil, nn.ErrBuilt
	}
	g.value, g.gate = nn.Dense(g.size), nn.Dense(g.size)
	if _, err := b.Build("value", g.value, in); err != nil {
		return nil, err
	}
	g.scale = b.Constant("scale", 1, g.size)
	return b.Build("gate", g.gate, in)
}

func (g *gated) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	y := t.Mul(g.value.Forward(t, x), t.Sigmoid(g.gate.Forward(t, x)))
	return t.Mul(y, t.Param(g.scale))
}
```

- **Shapes:** `in` and the returned shape describe one sample. In `Forward`, the first dimension of `x` are the samples.
- **Parameters:** create them with the `Builder`. `Weights` and `Normal` draw random start values, `Constant` starts with one value, `Buffer` is saved but not trained.
- **Inner layers:** build them with `b.Build` and a name. The names of their parameters become `0.value.weight` and so on.
- **Errors:** the builder and the tape keep the first error, so only `b.Build` needs a check. Report your own problems with `t.Fail`.
- **Training only:** `t.Training()` tells whether the network is being trained.

`nn.New` makes a trial run with zeros and fails if `Forward` does not return the shape that `Build` announced.

The complete program is in [examples/custom-layer](../examples/custom-layer). Networks with custom layers are saved with `persist.SaveWeights`, see [persistence](persist.md).

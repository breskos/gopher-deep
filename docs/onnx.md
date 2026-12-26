# Models in the ONNX format

[ONNX](https://onnx.ai) is a file format for networks that most programs for deep learning can write and read. gopher-deep does both: it runs and trains networks from elsewhere, and other programs run networks from gopher-deep.

## Read a model

```go
net, err := onnx.Load("model.onnx", onnx.Config{})
scores, err := net.Predict(x)
```

The result is an ordinary `nn.Network`. You can evaluate it, train it, save it with `persist`, serve it with `serve` and explain it with `explain`. Prepare the inputs exactly as the original program did, for example the size and colors of images.

Most files need no settings. If one does, the error says which:

| Field of `onnx.Config` | Use it when |
| --- | --- |
| `Inputs` | the file leaves a dimension open, such as the number of tokens or the size of images |
| `Fixed` | an input is always the same, such as `"token_type_ids": 0` |
| `Output` | you want another result than the first, for example the features before the last layer |
| `Labels` | the classes should have names; a softmax at the end is then left out, because `Classify` and `Scores` contain it |
| `Head` | you have a task of your own, see below |

```go
net, err := onnx.Load("encoder.onnx", onnx.Config{
	Inputs: map[string][]int{"input_ids": {64}, "attention_mask": {64}},
	Fixed:  map[string]float64{"token_type_ids": 0},
})
```

A network has one input. If the file has several, their values follow each other in one row, in the order of the file.

## Train it for your own task

`Head` replaces the last layer that has weights and everything after it:

```go
net, err := onnx.Load("photos.onnx", onnx.Config{Head: []nn.Layer{nn.Dense(2)}, Labels: []string{"ant", "bee"}})
if err != nil {
	return err
}
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 5, LearningRate: 0.0005})
```

To train only the new layers, freeze the network and release the last ones, see [fine-tuning](finetuning.md#choose-what-to-train). `net.Params()` lists the names.

Many exporters merge `BatchNorm` into the convolutions before it. Such a network gives the same results and can learn, but less steadily; use a small learning rate or train only the last layers. Export the model for predictions, not in training mode: there, the results of one sample depend on the others, which `Load` refuses.

## What works

Anything else is refused with `onnx.ErrUnsupported` and the name of the operator. A network is never read halfway.

| Group | Operators |
| --- | --- |
| Layers | `Conv` (one to three dimensions, in two also with gaps and any height and width), `ConvTranspose` (two dimensions), `QLinearConv`, `ConvInteger`, `QLinearMatMul`, `MatMulInteger`, `Gemm`, `MatMul`, `GRU`, `LSTM`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `GlobalMaxPool`, `BatchNormalization`, `InstanceNormalization`, `GroupNormalization`, `LayerNormalization`, `RMSNormalization`, `LpNormalization` |
| Functions | `Relu`, `LeakyRelu`, `Clip`, `Sigmoid`, `HardSigmoid`, `HardSwish`, `Tanh`, `Gelu`, `Elu`, `Selu`, `Celu`, `PRelu`, `ThresholdedRelu`, `Softplus`, `Softsign`, `Mish`, `Swish`, `Erf`, `Exp`, `Log`, `Sqrt`, `Abs`, `Neg`, `Reciprocal`, `Softmax`, `LogSoftmax`, `Dropout` |
| Two values | `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max`, `Min`, `Sum`, `Mean`, `Einsum`, `Where`, `Equal`, `Less`, `Greater`, `LessOrEqual`, `GreaterOrEqual`, `And`, `Or`, `Xor`, `Not` |
| Summaries | `ReduceMean`, `ReduceSum`, `ReduceMax`, `ReduceMin`, `ReduceL1`, `ReduceL2`, `ReduceSumSquare`, `ReduceLogSum`, `ReduceLogSumExp`, `ArgMax`, `ArgMin`, `CumSum`, `TopK` |
| Quantization | `QuantizeLinear`, `DequantizeLinear`, `DynamicQuantizeLinear`, `Round`, with 8 bits and 16 bits, see [quantized files](#quantized-files) |
| Arrangement | `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`, `Transpose`, `Slice`, `Split`, `Concat`, `Expand`, `Tile`, `Gather`, `OneHot`, `DepthToSpace`, `SpaceToDepth`, `Pad`, `Resize`, `Upsample`, `Identity`, `Cast` |
| Constants | `Constant`, `ConstantOfShape`, `Range`, `Shape`, `Size`, `Trilu`, and `Floor`, `Ceil`, `Sign`, `Sin`, `Cos`, `ReduceProd` if they only depend on constants |

Limits:

- The first dimension of every input is the samples, and samples do not influence each other.
- The shapes are fixed when the file is read. A network for texts reads one number of tokens.
- Strides, and the windows of pooling, must be the same in both directions.
- Filters for images with the same gaps in both directions become `Conv` with `Dilation`. Other gaps, and filters with another height than width, become larger square ones with zeros. The results are the same, but they need more time.
- `Resize` knows `nearest`, `linear` and `cubic`, without `antialias`.
- `GRU` and `LSTM` start with a state of zeros and return the values of the steps, not the inner state of the `LSTM`.
- Loops, conditions and operators of other vendors are not supported.

## Quantized files

The quantization tools of ONNX Runtime write files in which values are rounded to 8 bits. They work here as they are:

- **Static** (`quantize_static`, operators with `QuantizeLinear` and `DequantizeLinear` around every layer, or `QLinearConv` and `QLinearMatMul`): the values are rounded exactly as there, to the even number. The weights are computed with float32; [`nn.Int8`](performance.md#faster-predictions) makes the network fast again.
- **Dynamic** (`quantize_dynamic`, `DynamicQuantizeLinear` with `MatMulInteger` or `ConvInteger`): the scale of these values depends on all values of a batch, so the results of a sample would depend on the others. Here the values are not rounded at all, only the weights are. The results are a little more exact than those of ONNX Runtime and the same for every sample.

A scale for every channel works for weights; values that depend on the input need one scale. `onnx.Save` writes the `quantize` operation of an `nn.Graph` as `QuantizeLinear` followed by `DequantizeLinear`.

## How a file becomes a network

If operators follow each other like layers, you get those layers: `net.WriteSummary(os.Stdout)` shows `Conv`, `BatchNorm` and so on. Everything else becomes an [`nn.Graph`](layers.md), a layer with any connections. It computes the same, but it cannot be used with functions that need to know every layer, such as `NewStepper`.

## Write a model

```go
err := onnx.Save("model.onnx", net)
```

Most layers of package `nn` can be exported. This includes the parts of modern transformers, `RMSNorm` and `SwiGLU`, and `UnitLength` and `Dot` for similarities. Not exported are `Twins`, the layers for graphs (`Message`, `LinkAttention`, `Linked`) and layers of your own; `Save` and `Write` refuse them with an error. The input `input` has a free batch size; it holds `int64` tokens if the network starts with an `Embedding`, float32 values otherwise. The output `output` has the values of `Predict`. Labels and temperature are in the metadata, and `onnx.Load` reads them again. The files use operators of version 13.

## How it is tested

- 152 small models cover most operators above. Their results were computed with ONNX Runtime 1.19.2 and are part of the tests, so nobody needs Python to run them. 25 more must be refused with the right reason. The operators for 8 bits and `TopK` are checked against computations that follow the ONNX specification; they are not yet compared with ONNX Runtime, see [open checks](../CHECKS.md).
- Every one of these models is written and read again, and the exported files were run with ONNX Runtime.
- Files of the official ONNX test collection, among them ResNet-50, DenseNet-121, Inception v2 and ShuffleNet, give the expected results. AlexNet and Inception v1 are refused because of `LRN`.
- A fuzz test changes files at random; damaged files are an error, never a crash.

Compare a few predictions with the original program anyway. The most frequent mistake is not in the file but in the preparation of the inputs.

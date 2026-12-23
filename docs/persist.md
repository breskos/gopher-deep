# Saving and loading

```go
err := persist.SaveNetwork("model.safetensors", net)
net, err := persist.LoadNetwork("model.safetensors")
```

The file holds the architecture, the labels and all parameters. It is replaced only after the new one is complete, so a crash never leaves half a model behind.

To embed a model in the program:

```go
//go:embed model.safetensors
var model []byte

net, err := persist.ReadNetwork(bytes.NewReader(model), int64(len(model)))
```

`WriteNetwork`, `WriteCompact` and `WriteWeights` write to any `io.Writer`, for example for a database or an upload. `ReadNetwork`, `ReadWeights` and `ReadPretrained` read from any `io.ReaderAt`.

`SaveCompact` stores the weights as int8 for files that are almost four times smaller, see [small devices](small-devices.md).

## Networks with your own layers

The file cannot describe layers that are not part of gopher-deep. Save only the weights and create the network in code:

```go
err := persist.SaveWeights("weights.safetensors", net)

net, err := newNetwork() // the same function as before training
err = persist.LoadWeights("weights.safetensors", net)
```

Names and shapes must match exactly. If they do not, `LoadWeights` returns an error and leaves the network unchanged.

## Weights from other networks and programs

`LoadPretrained` reads only the parameters that match, see [fine-tuning](finetuning.md).

## Your own storage

To keep networks in a format of your own, combine `net.Architecture()`, which returns the layers, input and labels as JSON, with the values of `net.Params()`. `nn.Restore(architecture, source)` creates the network again and asks `source` for every parameter.

## Format

Models are [safetensors](https://github.com/huggingface/safetensors) files with float32 values. In compact files, an int8 tensor `x` comes with a float32 tensor `x.int8_scale` that holds one factor per row. The metadata holds `format` (`gopher-deep`), `version` and `architecture` (JSON), and in files of `SaveModel` also `model` (JSON) and `sha256`. Other tools can read the parameters by name, for example in Python:

```python
from safetensors.numpy import load_file
weights = load_file("model.safetensors")  # {"0.weight": ..., "0.bias": ...}
```

Weights of dense layers have the shape `[outputs, inputs]`, the same as in PyTorch.

Files are validated while loading: shapes, sizes, names, no unknown settings, and no NaN or infinite values. Memory for a parameter is reserved only after its size was found in the file. The readers are fuzz-tested.

## Version, origin and self-test

`persist.SaveModel` adds a version, the date, the fingerprint of the data, metrics, a checksum and a few samples with their outputs. `persist.LoadModel` checks all of it, see [safe operation](operation.md#a-model-file-that-tests-itself).

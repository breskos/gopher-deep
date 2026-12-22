# gopher-deep

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Train and fine-tune small deep learning models in pure Go: no cgo, no GPU, no dependencies outside the standard library, embeddable in any Go service.

> **Status: design phase.** There is no released code yet. This page describes the planned library; the API below is a draft and will change. See the [roadmap](ROADMAP.md) for what comes when.

## Goals

- **Easy to use:** describe the layers, call `Fit`, call `Classify`. Input sizes are inferred, and shape mistakes are reported when the network is created, not in the middle of training.
- **Open for your own architectures:** automatic differentiation is a public package, so custom blocks need only a forward pass.
- **Made for CPUs:** small convolutional networks, recurrent networks and small transformers for images, time series and short texts.
- **Reproducible:** the same seed gives the same network, bit for bit, for any number of cores on the same machine and build.
- **Robust:** errors instead of panics, validated loaders, and gradients checked numerically for every operation.

## Planned API

### Layers in, predictions out

```go
net, err := nn.New(nn.Config{
	Input: []int{1, 28, 28},
	Layers: []nn.Layer{
		nn.Conv(16, 3), nn.ReLU(), nn.MaxPool(2),
		nn.Flatten(), nn.Dense(10),
	},
	Labels: digits,
})
// ...
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 5})
label, err := net.Classify(image)
```

### Your own blocks

```go
func (b *Residual) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Add(x, b.conv2.Forward(t, t.ReLU(b.conv1.Forward(t, x))))
}
```

The tape keeps the first error, and `Backward` returns it. Model code stays readable without an error check after every operation.

## Planned packages

| Package | Purpose |
| --- | --- |
| `tensor` | Dense float32 tensors: shape and data |
| `grad` | Differentiable operations and automatic differentiation |
| `nn` | Layers, optimizers, training with `Fit`, allocation-free inference with a `Predictor` |
| `data` | Batches, augmentation, image and sequence loaders |
| `models` | Ready-made architectures: small CNN, ResNet, GRU, transformer |
| `persist` | Save and load models as safetensors files |

## Which library do I need?

| Library | Use it for |
| --- | --- |
| [gopher-learn](https://github.com/breskos/gopher-learn) | Tabular data, classic models and online learning |
| [gopher-embed](https://github.com/breskos/gopher-embed) | Text embeddings and search with pretrained transformer encoders |
| **gopher-deep** | Training your own networks on images, time series and short texts |

For large models or GPU training, use [GoMLX](https://github.com/gomlx/gomlx) or PyTorch.

## License

Apache License 2.0, see [LICENSE](LICENSE).

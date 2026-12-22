# Fine-tuning

A network that has learned a similar task needs far less data for a new one. Load its weights and continue training.

## Load weights

```go
net, err := nn.New(cfg) // the same layers, perhaps with a new last one
missing, err := persist.LoadPretrained("digits.safetensors", net, func(param string) string {
	if strings.HasPrefix(param, "10.") {
		return "" // the last layer is new
	}
	return param // the name in the file
})
```

`missing` lists the parameters that keep their random start values. Check it: a wrong name is not an error.

The file can come from any program that writes safetensors. `persist.Tensors(path)` lists names, types and shapes, so you can write the function that maps the names. float16 and bfloat16 values are converted to float32. Layers and shapes must be the same as in the other program. Ready-made mappings for public models do not exist yet.

## Choose what to train

| Method | Code | Use it when |
| --- | --- | --- |
| Everything | nothing to do; use a learning rate of about a tenth | You have a fair amount of data |
| Last layers only | `net.Freeze("0", "3")` | You have little data; training is faster |
| Different rates | `FitConfig.RateFor` | The new layers should learn faster than the old ones |
| LoRA | `net.AddLoRA(8, rng)` | You have little data and dense or attention layers |

Names select a layer (`"0"`, `"2.body"`) or a parameter (`"0.weight"`); `net.Params()` lists them. A frozen `BatchNorm` keeps its running averages.

## LoRA

`AddLoRA` freezes the network and adds a small trained correction to every dense layer, also inside `Attention`:

```go
err := net.AddLoRA(4, rng)
err = net.Unfreeze("10") // only if the last layer is new
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{})
net.MergeLoRA()
err = persist.SaveNetwork("adapted.safetensors", net)
```

`MergeLoRA` adds the corrections to the weights. The result is an ordinary network without extra cost.

## When it helps

Fine-tuning helps if the old and the new data have something in common. A small CNN learned 2,000 generated digits and was then trained on 60 images with a different look. Accuracy on 1,000 test images, mean of three seeds:

| Method | Pale images | Inverted images |
| --- | ---: | ---: |
| Without further training | 20 % | 10 % |
| New network, 60 images | 56 % | 53 % |
| Fine-tuning, all layers | 90 % | 18 % |
| Fine-tuning, frozen convolutions | 86 % | 10 % |
| Fine-tuning, LoRA | 94 % | 10 % |

Inverted images hardly activate the learned filters, and fine-tuning is much worse than a new start. Invert such images before instead. Always compare with a new network.

The complete program is in [examples/finetune](../examples/finetune).

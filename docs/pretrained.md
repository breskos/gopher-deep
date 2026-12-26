# Ready-made networks

Package `hub` loads networks that others have trained on millions of photos or texts, by name:

```go
net, err := hub.Photos(ctx, "efficientnet", hub.PhotoConfig{})
x, err := data.ReadImage("photo.jpg", hub.PhotoSize())
label, err := net.Classify(x) // one of 1,000 things, such as "ant" or "teapot"
```

The first call downloads the files, later ones read them from the disk. The result is an ordinary `nn.Network`: you can train it, save it, serve it, explain it, and make it [faster with int8](performance.md#faster-predictions).

Try it with your photos:

```
go run ./examples/pretrained -model efficientnet cat.jpg
```

## Which one?

For photos:

| Name | Download | Right on ImageNet | One photo, one core | License |
| --- | ---: | ---: | ---: | --- |
| `mobilenet` | 14 MB | 72.9 % | 12 ms | Apache 2.0 |
| `efficientnet` | 21 MB | **77.7 %** | 26 ms | Apache 2.0 |
| `resnet18` | 47 MB | 69.8 % | 22 ms, with int8 17 ms | BSD 3-Clause |
| `resnet34` | 87 MB | 73.3 % | | BSD 3-Clause |
| `resnet50` | 102 MB | 76.2 % | | BSD 3-Clause |

Only the weights of `resnet18` were loaded and compared so far; for the others the structure and names of the weights are tested, see [open checks](../CHECKS.md). The accuracy is [published by timm](https://github.com/huggingface/pytorch-image-models/blob/main/results/results-imagenet.csv), where the weights come from. The times are measured on an Apple M4. To learn a few classes of your own from few photos, `resnet18` is a good start: we have [measured it](finetuning.md#accuracy-on-real-photos).

For texts:

| Name | Download | Languages | Width | License |
| --- | ---: | --- | ---: | --- |
| `minilm` | 91 MB | English | 384 | Apache 2.0 |
| `e5-small` | 488 MB | about 100 | 384 | MIT |

`hub.Models()` returns this list with the page of every model. The licenses are those of the files; check that they fit your purpose. The photo networks learned from ImageNet, whose images may only be used for non-commercial research; check both for commercial use.

## Your own classes

With `Labels`, the last layer starts anew and is the only one that learns:

```go
photos, labels, err := data.ImageFolder("pets", hub.PhotoSize()) // one subfolder per class
net, err := hub.Photos(ctx, "resnet18", hub.PhotoConfig{Labels: labels})
history, err := nn.Fit(ctx, net, photos, nil, nn.FitConfig{
	Epochs: 10, BatchSize: 8, LearningRate: 0.002,
	CacheFrozen: true, // compute the frozen layers only once per photo
})
```

[Fine-tuning](finetuning.md) shows how to train more layers.

## Texts

```go
net, words, err := hub.Texts(ctx, "minilm", hub.TextConfig{})
x, err := words.Input("The delivery came too late.", net.Input()[0])
row, err := net.Predict(x) // similar for texts with a similar meaning
```

For a task of your own, add layers:

```go
cfg := hub.TextConfig{}
cfg.Steps = 48
cfg.Head, cfg.Labels = []nn.Layer{nn.Dense(2)}, []string{"bad", "good"}
net, words, err := hub.Texts(ctx, "e5-small", cfg)
```

`e5-small` expects `query: ` or `passage: ` before every text.

## Downloads you can rely on

- **Checked:** every file has a fixed version and a checksum in this package. A file with another content is refused with `hub.ErrHash` and never stays on the disk. Files on the disk are checked again at every start.
- **Interrupted?** A broken download is tried up to four times, continuing where it stopped.
- **Without a connection:** `Config.Offline` forbids downloads and returns `hub.ErrOffline` if a file is missing. To prepare a server, run the program once elsewhere and copy the folder.
- **The folder** is `gopher-deep` in the [cache of the system](https://pkg.go.dev/os#UserCacheDir), or `Config.Dir`.
- **Nothing is sent** but the request for the file.

`Model.Fetch` does the same for files of your own:

```go
m := hub.Model{Name: "invoices", Files: []hub.File{{
	Name: "net.safetensors", URL: "https://models.example.com/invoices-7.safetensors", Size: 1_204_332, Hash: "sha256:…",
}}}
dir, err := m.Fetch(ctx, hub.Config{})
net, err := persist.LoadNetwork(filepath.Join(dir, "net.safetensors"))
```

For any other network, see [ONNX](onnx.md).

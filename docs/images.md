# Images

Images are tensors of the shape `[channels, height, width]` with values from 0 to 1.

## Load

```go
size := data.ImageSize{Width: 32, Height: 32}
set, labels, err := data.ImageFolder("pets", size) // pets/cat/*.jpg, pets/dog/*.png
set, err = data.Load(set)                          // optional: keep the scaled images in memory
```

| Function | Reads |
| --- | --- |
| `ImageFolder` | PNG, JPEG and GIF files, one subfolder per class |
| `LoadMNIST` | IDX files of MNIST, Fashion-MNIST and similar sets, also compressed (`.gz`) |
| `ReadImage`, `FromImage` | One file or `image.Image`, for predictions |

Set `Crop` in `ImageSize` to keep the proportions of photos and cut off the borders instead of squeezing them.

## Augment

Small random changes give the network new variants in every epoch and reduce overfitting. Apply them to the training data only:

```go
train, val, err := data.Split(set, 0.1, rng)
train = data.Apply(train, rng, data.Flip(), data.Shift(2))
```

`Flip`, `Shift`, `Noise` and `Normalize` are built in. A transform of your own is a function `func(rng *rand.Rand, x *tensor.Tensor)` that changes one sample in place. If you normalize the training data, normalize the validation data and the images you predict in the same way.

## Layers

| Layer | Result for `[c, h, w]` | Purpose |
| --- | --- | --- |
| `Conv(filters, size)` | `[filters, h, w]` | Finds the same pattern everywhere. Options: `Stride`, `Padding`, `NoBias` |
| `MaxPool(n)`, `AvgPool(n)` | `[c, h/n, w/n]` | Makes the image smaller. `MaxPool` also takes `Stride` and `Padding` |
| `GlobalAvgPool()` | `[c]` | One value per channel, for the end of deep networks |
| `Normalize(mean, deviation)` | `[c, h, w]` | Fixed normalization of the colors as part of the network |
| `BatchNorm()` | `[c, h, w]` | Faster and more stable training of deep networks |
| `Residual(layers...)` | as the layers | Adds the input to the output, for networks with many layers |

By default `Conv` adds a border so that filters of odd size keep width and height.

## Architectures

```go
net, err := nn.New(nn.Config{
	Input:  size.Shape(),
	Layers: models.CNN(len(labels)),
	Labels: labels,
})
```

| Function | Parameters | Use it for |
| --- | ---: | --- |
| `models.CNN(10)`, 28×28 gray | 52,138 | Simple images such as digits and symbols |
| `models.ResNet(10, 1, 8)`, 28×28 gray | 19,810 | More complex images; slower to train |
| `models.ResNet18(1000)`, 224×224 color | 11,689,512 | Photos, with [pretrained weights](finetuning.md) |

On generated digits, a quality test reaches 98.9 % with the CNN and 99.8 % with the ResNet, trained on 3,000 images.

The complete program is in [examples/digits](../examples/digits).

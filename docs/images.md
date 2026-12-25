# Images

Images are tensors of the shape `[channels, height, width]` with values from 0 to 1.

## Load

```go
size := data.ImageSize{Width: 32, Height: 32}
set, labels, err := data.ImageFolder("pets", size) // pets/cat/*.jpg, pets/dog/*.png
set, err = data.InMemory(set)                          // optional: keep the scaled images in memory
```

| Function | Reads |
| --- | --- |
| `ImageFolder` | PNG, JPEG and GIF files, one subfolder per class |
| `MNIST` | IDX files of MNIST, Fashion-MNIST and similar sets, also compressed (`.gz`) |
| `ReadImage`, `FromImage` | One file or `image.Image`, for predictions |

Set `Crop` in `ImageSize` to keep the proportions of photos and cut off the borders instead of squeezing them.

## Augment

Small random changes give the network new variants in every epoch and reduce overfitting. Apply them to the training data only:

```go
train, val, err := data.Split(set, 0.1, rng)
train = data.Apply(train, rng, data.Flip(), data.Shift(2))
```

| Transform | Change |
| --- | --- |
| `Flip()` | Mirrors half of the images from left to right |
| `Shift(2)` | Moves by up to 2 pixels |
| `Crop(0.7)` | Enlarges a random part with at least 70 % of the width |
| `Rotate(15)` | Turns by up to 15 degrees |
| `Light(0.2)`, `Color(0.1)` | Other brightness, contrast and colors |
| `Noise(0.05)` | Adds random values |

Choose changes that also happen in reality: a mirrored digit is wrong, a mirrored cat is not. A transform of your own is a function `func(rng *rand.Rand, x *tensor.Tensor)` that changes one sample in place. If you normalize the training data, normalize the validation data and the images you predict in the same way.

### Mix images

`data.MixUp` blends every image with another one, `data.CutMix` pastes a part of it. The network has to name the shares of both classes, which reduces overfitting further. Both need a loss that understands shares:

```go
train, err = data.CutMix(train, len(labels), 1, rng)
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.CrossEntropyWith(nn.CrossEntropyConfig{})})
```

## Many or large files

```go
set, labels, err := data.ImageFolder("photos", size)
train := data.Apply(data.Parallel(set, 8), rng, data.Flip()) // decode with 8 goroutines
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Prefetch: 2}) // while the network trains
```

Use `Parallel` inside of `Apply`, because random changes need a fixed order. For images that fit into memory, `InMemory` is the fastest.

## Layers

| Layer | Result for `[c, h, w]` | Purpose |
| --- | --- | --- |
| `Conv(filters, size)` | `[filters, h, w]` | Finds the same pattern everywhere. Options: `Stride`, `Padding`, `NoBias`, `Groups`, `Dilation` for filters with gaps that see more of the image |
| `MaxPool(n)`, `AvgPool(n)` | `[c, h/n, w/n]` | Makes the image smaller. Both also take `Stride` and `Padding` |
| `GlobalAvgPool()` | `[c]` | One value per channel, for the end of deep networks |
| `ConvTranspose(filters, size)` | larger with `Stride` | The reverse of `Conv`: enlarges images |
| `Upsample(n)` | `[c, n·h, n·w]` | Repeats every pixel |
| `ChannelsLast()` | `[h, w, c]` | Class scores for every pixel, see `UNet` |
| `PixelSteps()` | `[h·w, c]` | An image as a sequence, for `Attention` |
| `Normalize(mean, deviation)` | `[c, h, w]` | Fixed normalization of the colors as part of the network |
| `BatchNorm()` | `[c, h, w]` | Faster and more stable training of deep networks |
| `GroupNorm(groups)` | `[c, h, w]` | Like `BatchNorm`, for batches smaller than 8 |
| `Skip(layers...)`, `Parallel(layers...)` | more channels | Keeps several results side by side |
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
| `models.ResNet34(1000)`, `ResNet50(1000)` | 21,797,672, 25,557,032 | The same, more accurate and slower |
| `models.MobileNet(1000)`, 224×224 color | 3,504,872 | The same on small devices; about one and a half times as fast as ResNet-18 (14 against 22 ms) |
| `models.VisionTransformer(10, 7, cfg)` | depends on `cfg` | Many images; compares all parts of an image with each other |
| `models.UNet(3, 8, 2)`, 16×16 gray | 29,499 | A class for every pixel |
| `models.Autoencoder(input, 24)`, 28×28 gray | 90,121 | Learns without labels to describe an image with 24 values |

On generated digits, a quality test reaches 98.9 % with the CNN and 99.8 % with the ResNet, trained on 3,000 images.

A vision transformer needs more images than the others, because it has to learn that neighboring pixels belong together. With 2,400 generated digits, a small one reaches 96.5 %, a single dense layer 89.0 %.

## A class for every pixel

`models.UNet` marks regions: tumors, roads, scratches. A sample needs one class per pixel, row by row; -1 leaves a pixel out of the training.

```go
set, err := data.Classification(images, classes) // [n, 1, 64, 64] and n·64·64 classes
net, err := nn.New(nn.Config{Input: []int{1, 64, 64}, Layers: models.UNet(3, 16, 3), Labels: labels})
```

`PredictBatch` returns the scores as `[n, height, width, classes]`.

## Find things

[Package objects](objects.md) tells what is where: one box, class and score for every thing in an image.

## Without labels

An autoencoder squeezes an image into a few values and draws it again. Images that it draws badly are unusual, which finds defects without examples of them.

```go
net, err := nn.New(nn.Config{Input: size.Shape(), Layers: models.Autoencoder(size.Shape(), 24)})
history, err := nn.Fit(ctx, net, data.Reconstruction(set), nil, nn.FitConfig{})
```

[Package detect](signals.md#unusual-signals) also chooses the limit and tells you what is unusual.

With `data.Apply(data.Reconstruction(set), rng, data.Noise(0.2))`, it learns to remove noise.

The complete program for digits is in [examples/digits](../examples/digits).

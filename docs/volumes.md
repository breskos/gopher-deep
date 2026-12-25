# Volumes and videos

Scans, simulations and videos have one dimension more than images.

## Volumes

A volume has the shape `[channels, depth, height, width]`. **All layers for images accept volumes as they are**, and so do the networks made of them. `Conv(16, 3)` then has filters of 3×3×3 values, and `MaxPool(2)` also halves the depth:

```go
net, err := nn.New(nn.Config{Input: []int{1, 32, 32, 32}, Layers: models.CNN(3), Labels: labels})
marks, err := nn.New(nn.Config{Input: []int{1, 32, 32, 32}, Layers: models.UNet(4, 8, 3)}) // a class for every value
```

`UNet` returns `[depth, height, width, classes]`. Only `Groups`, `Dilation` and the pretrained networks need images.

**Few layers, far apart.** Many scans have hundreds of pixels per layer but only 20 layers. With the option `Flat`, filters and windows are one layer deep, so the depth stays as it is:

```go
Layers: []nn.Layer{
	nn.Conv(16, 3, nn.Flat()), nn.ReLU(), nn.MaxPool(2, nn.Flat()), // within the layers
	nn.Conv(32, 3), nn.ReLU(), nn.MaxPool(2), // then also across them
	nn.GlobalAvgPool(), nn.Dense(4),
}
```

**Memory.** A volume of 128³ values is as large as 32 images of 256×256, and every channel needs that much again. Start with a small size or cut volumes into blocks, use batches of 2 to 8 with `GroupNorm` instead of `BatchNorm`, and see [little memory](training.md#little-memory).

## Videos

A video has the shape `[frames, channels, height, width]`. `models.Video` looks at every frame with the same small network, then follows with a recurrent layer what changes:

```go
net, err := nn.New(nn.Config{Input: []int{16, 3, 64, 64}, Layers: models.Video(len(labels), 16), Labels: labels})
```

You can put together your own version. `nn.Twins` applies layers to every frame; behind it stands an ordinary [sequence](sequences.md):

```go
Layers: []nn.Layer{
	nn.Twins(append(pretrained, nn.Flatten())...), // any network for images
	nn.Conv1D(64, 3), nn.ReLU(), nn.MaxSteps(), nn.Dense(4),
}
```

## Load

`data.FrameFolder` reads folders of images, for videos as well as for the layers of scans:

```go
// moves/wave/video1/001.jpg, moves/wave/video1/002.jpg, moves/clap/video7/001.jpg
set, labels, err := data.FrameFolder("moves", 16, data.ImageSize{Width: 64, Height: 64})
```

It takes 16 images of every video, evenly spread. Programs such as ffmpeg turn videos into images. For a gray scan `[depth, 1, height, width]`, begin the network with `nn.Reshape(1, depth, height, width)`.

## Is it good?

The tests compare with simple methods on artificial data:

| Task | Network | Right | Simple method | Right |
| --- | --- | ---: | --- | ---: |
| In which direction does the spot move? | `Video(4, 8)` | 100 % | the same frames without their order | 54 % |
| Ball, rod or plate, in a noisy scan | `CNN(3)` | 93 % | a single dense layer | 54 % |
| Which values belong to which thing? | `UNet(4, 6, 2)` | 99.2 % | always "nothing" | 95.7 % |

[examples/volumes](../examples/volumes) shows both kinds of data:

```
go run ./examples/volumes -what scans
go run ./examples/volumes -what videos
```

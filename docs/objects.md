# Find objects

A classifier tells what an image shows. Package `objects` also tells **where** things are, how large they are, and how many there are: products on a shelf, cars on a street, scratches on metal.

## Data

You need images and a list of boxes for each of them. All values of a `Box` are shares of the image, so they stay right when the image is scaled:

```go
box := objects.Box{X: 0.25, Y: 0.1, Width: 0.2, Height: 0.3, Class: 1} // upper left corner and size
set, err := objects.NewSet(images, boxes, len(labels))                 // boxes [][]objects.Box
```

Most tools for marking images write one of two formats:

```go
size := data.ImageSize{Width: 256, Height: 256}
set, labels, err := objects.ReadCOCO("train.json", "photos", size)
set, err = objects.ReadYOLO("images", "labels", 3, size) // 3 classes
```

Images without any things belong in the training as well: they teach the network when to say nothing.

## Train

```go
varied, err := train.Vary(rng, objects.Changes{Flip: true, Zoom: 1.3})
net, err := nn.New(nn.Config{Input: []int{3, 256, 256}, Layers: objects.Detector(len(labels), 16)})
history, err := nn.Fit(ctx, net, varied, val, nn.FitConfig{
	Loss:    objects.Loss,
	Metrics: []nn.Metric{objects.AP50},
})
```

`Vary` changes images together with their boxes. Transforms that leave everything in its place, such as `data.Light` and `data.Noise`, go on top: `data.Apply(varied, rng, data.Light(0.2))`.

| Network | Use it for |
| --- | --- |
| `Detector(classes, width)` | Training from scratch; simple things, plain backgrounds, many images |
| `PhotoDetector(classes)` | Photos. It starts with the layers of ResNet-18 and takes over [their weights](finetuning.md) |

```go
net, err := nn.New(nn.Config{Input: []int{3, 256, 256}, Layers: objects.PhotoDetector(len(labels))})
missing, err := persist.LoadPretrained("resnet18.safetensors", net, models.ResNet18Names(false))
```

A network of your own fits as well if its output is `[height/4, width/4, classes+4]`.

## Find

```go
found, err := objects.Find(net, image, 0.3) // the surest first
for _, o := range found {
	fmt.Println(labels[o.Class], o.Score, o.X, o.Y, o.Width, o.Height)
}
picture := objects.Draw(photo, found) // with a frame around everything
```

A lower score finds more things and raises more false alarms. `objects.Decode` does the same with outputs from elsewhere, for example of an `nn.Predictor`.

## Is it good?

```go
e, err := objects.Evaluate(ctx, net, test)
err = e.WriteSummary(os.Stdout, labels)
```

| Measure | Question |
| --- | --- |
| `Precision` | How much of what was found is right? |
| `Recall` | How many of the things were found? |
| `AP50` | Both together, for all scores from sure to unsure. A box is right if it overlaps by half |
| `AP` | The same, but boxes must be more and more exact |

[examples/objects](../examples/objects) finds circles, squares and triangles on colorful backgrounds. It reaches an AP50 of 0.97 after a training of less than a minute. Looking for areas with another color than the background, a method without any learning, reaches 0.38.

## Limits

- Two things whose centers are less than 4 pixels apart count as one. Use larger images for crowded scenes.
- Things smaller than about 8 pixels are hard to find.
- The measurements above use drawn images. How well it works on your photos depends on how many you have; test it with photos that the network has not seen.

# Explanations

Package `explain` shows why a network decides as it does. Use it to find mistakes: a network can have a high accuracy and still look at the wrong things, for example at the snow around a wolf.

## Which method?

| Question | Function | Works for |
| --- | --- | --- |
| Which regions of an image speak for a class? | `GradCAM` | Images, networks with `Conv` |
| How much does every pixel, word or value contribute? | `IntegratedGradients` | Everything |
| Which values would change the result most? | `Saliency` | Everything; fast, but noisy |
| What happens if I cover a part? | `Occlusion` | Everything; slow for large images |
| Which columns matter for the whole data set? | `Permutation` | Rows and time series |
| What does attention look at? | `Attention` | Transformers |

If two methods with different ideas agree, trust them more.

## One prediction

```go
class, err := net.Classify(x)
output := slices.Index(net.Labels(), class)
heat, err := explain.GradCAM(net, x, output, "") // "" is the last convolution

img, err := explain.Overlay(x, heat) // red marks what speaks for the class
err = png.Encode(file, img)
```

`IntegratedGradients` adds up: with enough steps, the values of all pixels together come close to the difference between the output for the image and for the baseline, zeros by default.

```go
heat, err := explain.IntegratedGradients(net, x, nil, output, 50)
```

![Six digits with red and blue marks](pictures/explain.png)

Red pixels speak for the digit, blue ones against it.

For texts, `IntegratedGradients` and `Saliency` return one value per token, so you can color the words. `Occlusion` with the padding token as fill does the same without gradients.

`GradCAM` shows only what speaks *for* a class. It says little about a class that is recognized by something missing, such as "no defect".

## All predictions

```go
columns, err := explain.Permutation(ctx, net, test, evaluation.Accuracy, 5, rng)
for _, c := range columns {
	fmt.Println(names[c.Column], c.Drop) // accuracy lost without this column
}
```

If two columns say the same, both seem unimportant, because the network still has the other one.

## How the network sees the samples

The output of the layer before the last one describes a sample in a few numbers. Similar samples have similar numbers.

```go
layers := net.Layers()
features, err := explain.Features(ctx, net, test, layers[len(layers)-2].Name)

points, err := explain.TSNE(ctx, features, explain.TSNEConfig{Rand: rng}) // or: points, _, err := explain.PCA(features, 2)
err = explain.WriteMap(file, points, classes, net.Labels())              // an SVG image
```

![A map with one group of points per digit](pictures/map.svg)

600 images of digits that the network has not seen. Points in the wrong group are worth a look.

`PCA` is fast and keeps distances; `TSNE` shows groups better, but the distances between groups mean little. It suits up to about 2,000 samples. If the groups fall apart or everything is one cloud, change `Perplexity`, which is about the number of neighbors that belong together (default 30).

The same features find similar samples, for example similar photos with a pretrained ResNet:

```go
index, err := explain.NewIndex(features)
matches, err := index.Search(row, 10)
```

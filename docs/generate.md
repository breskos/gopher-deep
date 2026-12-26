# Create something new

Package `generate` learns what the samples of a data set have in common and creates new ones: images, measurements, rows of a table. For texts, see [transformers](transformers.md#write-texts).

![Four rows of digits: real ones, then from diffusion, from an autoencoder, and from two competing networks](pictures/generate.png)

From top to bottom: real digits, `TrainDiffusion`, `TrainVAE`, `TrainGAN`.

## Which way?

| Way | Strength | Weakness |
| --- | --- | --- |
| `TrainDiffusion` | The best results, draws what you ask for, fills gaps | Several steps per sample |
| `TrainVAE` | One step; a code of a few values for every sample | A little blurred |
| `TrainGAN` | One step, sharp | Delicate training, may leave out some kinds of samples |

Start with diffusion.

## Diffusion

The network sees samples with more or less noise and learns in which direction the sample lies. To create one, it starts with pure noise and follows these directions.

```go
g, history, err := generate.TrainDiffusion(ctx, train, val, generate.Config{
	Classes: 10, // if you want to choose what it draws
	Width:   32, // larger networks draw better and learn more slowly
	Fit:     nn.FitConfig{Epochs: 20, Progress: os.Stderr},
})
images, err := g.Sample(ctx, generate.SampleConfig{Classes: []int{7, 7, 3}}) // [3, 1, 28, 28]
err = g.Save("digits.safetensors") // and generate.LoadDiffusion
```

Samples have the values of your data; nothing needs to be scaled before or after. Width and height of images should be multiples of 4. Sequences `[steps, values]` and rows work the same way.

| Field of `SampleConfig` | Effect |
| --- | --- |
| `Classes` | What to draw; -1 leaves the choice to the network |
| `Guidance` | 1 draws the variety of the data. Larger values draw what is typical of a class: more often right, less variety |
| `Steps` | 8 are enough for simple images; try 20 to 50 for complicated ones |
| `Rand` | The same seed gives the same samples |

**The loss falls quickly and then hardly moves, while the samples still get better.** Judge them by [numbers](#are-they-good), not by the loss.

### Fill gaps

`Known` holds a sample with gaps, and `Keep` is 1 where its values stay and 0 where they are missing. The network draws something that fits:

```go
images, err := g.Sample(ctx, generate.SampleConfig{Count: 5, Known: photo, Keep: mask, Steps: 20})
```

Every sample is another possibility. That also shows how sure one can be about the gap.

## Codes

A variational autoencoder squeezes every sample into a few values. The codes have no gaps, so between those of two samples lies something between them:

```go
v, history, err := generate.TrainVAE(ctx, train, val, generate.Config{Code: 16})
images, err := v.Sample(ctx, generate.SampleConfig{Count: 10, Rand: rng})
codes, err := v.Encode(images) // [10, 16]
images, err = v.Decode(codes)
```

`Beta` sets what matters more: exact samples (below 1) or orderly codes (above 1), from which new samples look more plausible.

## Two networks against each other

One network draws, the other one tries to tell the results from real samples. Both get better together:

```go
g, err := generate.TrainGAN(ctx, train, generate.Config{Fit: nn.FitConfig{Epochs: 30, OnStep: watch}})
images, err := g.Sample(ctx, generate.SampleConfig{Count: 10, Rand: rng})
```

No loss tells how good the results are. Draw some with the same seed from time to time. If they all look alike, use a smaller learning rate or diffusion.

## Are they good?

Look at them, and use numbers for comparisons. `evaluation.Frechet` compares groups of real and drawn samples: 0 means that mean and spread of their features are the same. Take the features from a classifier for your data, without its last layer:

```go
features, err := classifier.Slice(0, len(classifier.Layers())-1)
a, _, err := nn.Outputs(ctx, features, samples)
b, _, err := nn.Outputs(ctx, features, drawn)
distance, err := evaluation.Frechet(a, b)
```

[examples/generate](../examples/generate) learns from 4,000 artificial digits on an Apple M4 and draws 500 new ones:

| Way | Training | 500 digits | Distance to real ones |
| --- | ---: | ---: | ---: |
| Every pixel on its own, from its mean and spread | | | 153 |
| `TrainGAN` | 87 s | 0.06 s | 22.0 |
| `TrainVAE` | 72 s | 0.1 s | 11.4 |
| `TrainDiffusion` | **43 s** | 6.2 s | **8.1** |

With diffusion, a classifier recognizes 96.6 % of the digits as what was asked for.

Two questions remain that no distance answers. Does the network only repeat its training data? Compare new samples with the most similar real ones, see [similarity](similarity.md). And can you use what it creates? It may reproduce parts of your training data, including personal data.

What to expect: small images, sensor data and tables work well on an ordinary computer. Large photos from any description need networks and amounts of data that this library is not made for.

## Networks of your own

The building blocks are ordinary layers and functions: [`nn.Conditional` and `nn.Modulate`](layers.md#extra-values) tell a network what to draw, `nn.Variational` is the middle of an autoencoder, and [`nn.NewTrainer`](training.md) trains several networks side by side.

# Similarity and recommendations

Most networks answer "which of these classes is it?". The networks in this guide answer another question: **how similar are two things?** They turn everything into a row of numbers, and similar things get similar rows. That helps when

- there are many classes, or new ones appear all the time: products, faces, machine parts
- you want to find similar images, texts or sensor signals
- you have a lot of data but no labels
- you want to suggest products, articles or songs

| Your data | Network | Loss |
| --- | --- | --- |
| Things with a class | any, with a row of 16 to 128 values as output | `nn.Contrastive` or `nn.Triplet` |
| Things without labels | `nn.Twins` and `data.Views` | `nn.Contrastive` |
| Pairs of different things: customer and product, photo and text | `nn.Towers` | `nn.MatchPairs` |
| Pairs with a rating | `nn.Towers`, then `nn.Dot()` | `nn.MeanSquaredError` |

## With classes

```go
net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.CNN(32)}) // 32 values, not 32 classes
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
	BatchSize: 128,
	Loss:      nn.Contrastive(0.1),
	Metrics:   []nn.Metric{evaluation.NearestNeighbor},
})
```

The network is not limited to the classes of the training. In a test of gopher-deep, it learns with 60 classes and then recognizes samples of 30 new ones by their nearest neighbor: 100 % are right; comparing the raw pixels, 13 %. This needs many classes in training. With only a handful, the network learns to tell exactly these apart and little else.

- **Large batches** matter: only samples of the same batch are compared, and each needs partners of its own class. `Accumulate` does not replace them.
- **The temperature** of `Contrastive` is usually 0.05 to 0.5. Smaller values look more at the most similar samples of other classes.
- **The accuracy that `Fit` reports has no meaning here.** Use the metric `evaluation.NearestNeighbor`.

## Without labels

Two changed copies of the same image show the same thing. That is enough to learn from:

```go
views, err := data.Views(images, 2, rng, data.Crop(0.7), data.Rotate(15), data.Noise(0.1))
net, err := nn.New(nn.Config{Input: []int{2, 1, 28, 28}, Layers: []nn.Layer{nn.Twins(models.CNN(32)...)}})
history, err := nn.Fit(ctx, net, views, nil, nn.FitConfig{BatchSize: 128, Loss: nn.Contrastive(0.2)})
encoder, err := net.Tower(0) // the shared layers as a network of their own
```

`nn.Twins` applies the same layers to both copies. The changes decide what the network ignores, so choose those that do not matter for your task: colors for shapes, but not for flowers.

[examples/similar](../examples/similar) does this with digits. After 15 epochs, the most similar image shows the same digit in 94 % of all cases, without the network ever having seen a label.

The encoder is also a good start for a classifier with few labels: save it and read it with [`persist.LoadPretrained`](finetuning.md#load-weights).

## Find similar things

```go
rows, err := encoder.PredictBatch(all)
index, err := explain.NewIndex(rows)
matches, err := index.Search(row, 10) // Row and Similarity, the best first
```

The index compares with every row, which is fast enough for a few hundred thousand. For more, store the rows in a database for vectors.

## Images and sentences

Two towers can read completely different things. If one reads images and the other one sentences about them, you can search images with words:

```go
net, err := nn.New(nn.Config{Input: []int{3*32*32 + 8}, Layers: []nn.Layer{nn.Towers(
	nn.Input{Shape: []int{3, 32, 32}, Layers: eye},
	nn.Input{Shape: []int{8}, Layers: models.TextTransformer(v.Len(), 32, models.TransformerConfig{})},
)}})
set, err := data.Join(images, sentences)
history, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{BatchSize: 128, Loss: nn.MatchPairs(0.1)})
```

It also classifies without training on the classes: describe every class with a sentence and take the nearest one.

[examples/photosearch](../examples/photosearch) searches drawn scenes with sentences such as "a green square left of a red triangle". Among 200 new images, the network chooses exactly the right sentence for more than half. It is good at colors and shapes, and sometimes mixes up which color belongs to which shape. This weakness is known from much larger networks of this kind, too.

## Recommendations

`models.Recommender` learns from pairs of a customer and a product. Nothing else is needed:

```go
net, err := nn.New(nn.Config{Input: []int{2}, Layers: models.Recommender(customers, products, 32)})
history, err := nn.Fit(ctx, net, purchases, later, nn.FitConfig{
	BatchSize: 128,
	Loss:      nn.MatchPairs(0.2),
	Metrics:   []nn.Metric{evaluation.MatchRate(10)},
})
customer, err := net.Tower(0)
product, err := net.Tower(1)
```

Use the number of the product as class of the sample. Then a product that two customers of a batch have bought does not count as wrong for either of them. [examples/recommend](../examples/recommend) is a complete program.

**More than numbers.** Build the towers yourself to use what you know about a product. New products then work without training again:

```go
net, err := nn.New(nn.Config{Input: []int{4 + 6}, Layers: []nn.Layer{
	nn.Towers(
		nn.Input{Shape: []int{4}, Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(32)}}, // customer
		nn.Input{Shape: []int{6}, Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(32)}}, // product
	),
}})
set, err := data.Join(customers, products)
```

The towers can be different networks, for example a CNN for photos and a transformer for texts.

**Is it good?** `evaluation.NewRanking` compares the order of the suggestions with what people really chose:

| Measure | Question |
| --- | --- |
| `HitRate(k)` | How often is at least one right item among the first k? |
| `Recall(k)` | Which share of the right items is among the first k? |
| `MRR()` | How far ahead is the first right one? |
| `NDCG(k)` | How close is the order to the best possible one? |

Test with later purchases, not with random ones, and compare with the simplest method: suggesting what sells best.

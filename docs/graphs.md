# Graphs

Some data consists of things and the links between them: atoms and bonds, people who know each other, accounts and payments, streets and crossings. In such data, the links often say more than the things. Package `graphs` learns from both.

```go
g := graphs.Graph{
	Nodes: [][]float32{{1, 0}, {0, 1}, {1, 0}}, // values that describe every node
	Links: [][2]int{{0, 1}, {1, 2}},            // numbers of nodes, from 0
	About: [][]float32{{1}, {2}},               // optional: values of every link
}
```

Kinds, such as the element of an atom, become one value per kind: 1 for the right one, 0 for the others. If you know nothing about the nodes, use the number of their links. Set `Directed` if links only lead one way.

## Three questions

| Question | Samples | Network |
| --- | --- | --- |
| What kind of graph is this? | `Shape.Pack` | `graphs.Classifier` |
| What kind of node is this? | `Neighborhoods.Nodes` | `graphs.Nodes`, or `graphs.EveryNode` for small graphs |
| Do these two belong together? | `Neighborhoods.Pairs` | `graphs.Pairs` |

The networks are ordinary lists of layers. Training, evaluation, saving and serving work as always.

## Many small graphs

`ShapeOf` finds the size that fits all graphs, `Pack` turns them into samples:

```go
shape, err := graphs.ShapeOf(molecules)
x, err := shape.Pack(molecules)
set, err := data.Classification(x, classes) // or data.Regression, to predict a value
net, err := nn.New(nn.Config{Input: shape.Input(), Layers: graphs.Classifier(2, 32, 3, shape)})
```

Keep the shape together with the network: new graphs must be packed with the same one.

```go
x, err := shape.Pack([]graphs.Graph{unknown})
scores, err := net.PredictBatch(x)
```

All samples are as large as the largest graph. If a few are much larger than the rest, sort them out or give them a network of their own.

## One large graph

A network with millions of nodes does not fit into one sample, and it does not have to. What a node is depends on its surroundings, and `NewNeighborhoods` cuts these out:

```go
h, err := graphs.NewNeighborhoods(&network, graphs.NeighborhoodConfig{Hops: 2, Rand: rng})
train, err := h.Nodes(known, classes) // the numbers of nodes and their classes
net, err := nn.New(nn.Config{Input: h.Shape().Input(), Layers: graphs.Nodes(4, 32, 2, h.Shape())})
```

If a node has more than `Links` links, a random choice counts. With `Rand`, that is another choice every time, which is good for training. Leave it out for validation and predictions, so that the results stay the same.

Usually you know the classes of a few nodes only. That is enough: the others still help, because their values flow through the links.

## Missing links

Who probably knows whom, which product fits, which payment is unusual? Such networks learn from pairs:

```go
pairs, classes, err := h.NewPairs(10_000, rng) // half of them linked, the others not
train, err := h.Pairs(pairs, classes)
net, err := nn.New(nn.Config{Input: append([]int{2}, h.Shape().Input()...), Layers: graphs.Pairs(32, 1, h.Shape())})
```

The link between the two nodes of a pair is left out of their surroundings. Otherwise the network would only learn to read it. For an honest test, take some links out of the graph before you create the neighborhoods, and ask for exactly these.

## Is it good?

The tests compare with a method that knows the same nodes but not their links:

| Task | With links | Without |
| --- | ---: | ---: |
| Does a molecule react? | **100 %** | 65 % |
| Four groups among 2,000 people, 300 of them known | **92 %** | 51 % |
| Which links are missing? | **90 %** | 80 % |

The data is artificial and made so that links matter. In your own data, always compare with a network or a simple method without them.

[examples/graphs](../examples/graphs) shows all three:

```
go run ./examples/graphs -what molecules
go run ./examples/graphs -what groups
go run ./examples/graphs -what friends
```

## Layers of your own

`nn.Linked` takes the samples apart and hands the links to the layers inside. There, the nodes are an ordinary sequence `[nodes, values]`, so all layers for sequences work too:

```go
Layers: []nn.Layer{
	nn.Linked(shape.Links, shape.About,
		nn.Dense(32),
		nn.Residual(nn.LayerNorm(), nn.Message(64), nn.GELU(), nn.Dense(32)),
		nn.Residual(nn.LayerNorm(), nn.LinkAttention(4)),
		nn.MeanTokens(), // the mean over all nodes that exist
	),
	nn.Dense(2),
}
```

| Layer | What a node gets from the nodes linked to it |
| --- | --- |
| `Message(size)` | Their mean, mixed with its own values |
| `Message(size, nn.SumLinks())` | Their sum: also tells how many there are |
| `Message(size, nn.MaxLinks())` | The largest of all values: is there one like that? |
| `LinkAttention(heads)` | A mean in which the node decides who matters |

After every such layer, a node knows about nodes that are one link further away. Two to five are common. With many more, all nodes become alike.

Networks with these layers cannot be exported to ONNX.

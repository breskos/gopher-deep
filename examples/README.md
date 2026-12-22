# Examples for gopher-deep

Every example is one program without external data. Run it from the root of the repository.

## Spirals

Trains a small network to tell three interleaved spirals apart, with early stopping, saves and loads it, and draws what it has learned in the terminal. A good first example.

```
go run ./examples/spirals
```

Expect a validation accuracy of about 99 % after a few seconds.

## Digits

Trains a convolutional network to recognize digits, with random shifts of the training images. Without arguments it uses generated images.

```
go run ./examples/digits
```

To train on [MNIST](https://github.com/cvdfoundation/mnist), download its four `.gz` files into a folder and pass it with `-data`. See [docs/images.md](../docs/images.md).

## Custom layer

Shows how to write a layer of your own: a gated block that combines two dense layers with a parameter of its own. Gradients are computed automatically. See [docs/layers.md](../docs/layers.md).

```
go run ./examples/custom-layer
```

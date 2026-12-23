# In production

## Over HTTP

```go
handler, err := serve.NewHandler(net, serve.Config{})
defer handler.Close()
err = serve.ListenAndServe(ctx, "localhost:8080", handler) // until ctx ends
```

```
curl -d '{"input": [0.5, 0.2]}' http://localhost:8080/predict
{"output":[0.579,-0.228,-0.364],"label":"red","scores":{"blue":0.212,"green":0.243,"red":0.545}}
```

`{"inputs": [[...], [...]]}` predicts several samples. `/info` describes the network, `/health` and `/ready` are for load balancers, and `/metrics` is for Prometheus. The handler is an `http.Handler`, so it also fits into a server of your own. There is no login and no encryption, so put a server in front that has both before you open it to the internet. A complete program is in [examples/server](../examples/server).

Requests that arrive at the same time are computed together. If too many wait, the answer is 503 instead of an ever longer queue. Bad input gets an error and does not disturb other requests.

| `serve.Config` | Default | Meaning |
| --- | --- | --- |
| `BatchSize` | 32 | Most samples computed together |
| `Wait` | 0 | How long the first request waits for others |
| `Queue` | 1024 | Most requests that wait; further ones get 503 |
| `Workers` | 1 | Goroutines for one batch |
| `MaxBody` | by input size | Largest request in bytes |
| `Drift` | none | Watches the inputs, see below |
| `Limits`, `Feedback`, `Version`, `Logger` | none | See [safe operation](operation.md) |

Without HTTP, `serve.NewBatcher` does the same for the goroutines of your program. It helps for larger networks: for a ResNet with images of 64×64, 64 goroutines got 338 predictions per second with `Workers: 8` and 104 with one goroutine and `Predict`. For small networks, call `Predict` directly. It is safe for concurrent use.

To replace a model while the server runs, to try a new one first and to learn from corrections, see [safe operation](operation.md).

## Has the world changed?

A network stays as it is, but its inputs change: a new camera, another season. The predictions get worse without any error.

```go
drift, err := serve.NewDrift(train, 1000) // compares the last 1000 inputs or so
handler, err := serve.NewHandler(net, serve.Config{Drift: drift})
// ...
for _, c := range drift.Changes() {
	if c.Change > 0.25 {
		log.Printf("column %d has changed", c.Column)
	}
}
```

Below 0.1 is normal, above 0.25 is a clear change. `/metrics` contains the largest value. Without the handler, pass the inputs to `drift.Observe`. Images are compared by the mean brightness of their channels, so changes of the content stay unnoticed.

## Where does the time go?

```go
costs, err := diagnose.Profile(net, 20)
err = costs.Write(os.Stdout)
```

```
layer      output      time    share  multiply-adds  memory   parameters
0 conv     [8 28 28]   8.7µs   17 %   56.4 k         25.1 kB  80
1 relu     [8 28 28]   1.6µs   3 %    0              25.1 kB  0
2 maxpool  [8 14 14]   6.1µs   12 %   0              6.27 kB  0
3 conv     [16 14 14]  19.4µs  38 %   226 k          12.5 kB  1168
...
total                  50.8µs         333 k
```

## Smaller files

| Method | File | Effect |
| --- | --- | --- |
| `persist.SaveCompact` | a quarter | int8 weights, see [small devices](small-devices.md) |
| `Prune` and compression | see below | The network computes as long as before |

```go
zeros, err := net.Prune(0.8) // the smallest 80 % of the weights
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 3, KeepZeros: true})
```

The training afterwards is essential. A CNN for generated digits, compressed with gzip:

| Weights that are zero | Accuracy at once | After 3 epochs | File |
| ---: | ---: | ---: | ---: |
| 0 % | 99.3 % | | 205 KB |
| 80 % | 44.6 % | 98.7 % | 54 KB |
| 90 % | 12.6 % | 94.1 % | 29 KB |

## A smaller network

A smaller network is faster. It can learn from the large one, which says more than the right class alone:

```go
history, err := nn.Fit(ctx, small, train, val, nn.FitConfig{Loss: nn.Distill(large, 3, 0.8)})
```

With a share of 1, it needs no classes, so all the samples without labels can be used too. It does not always help: in a test with 3,000 labeled digits, a network of 3,212 parameters reached 90.4 % alone and 89.2 % with a teacher (mean of three seeds). Compare both.

## Other programs: ONNX

```go
err := onnx.Save("model.onnx", net)
```

[ONNX](https://onnx.ai) models run in other languages, in browsers, on phones and on special hardware. All layers of package `nn` can be exported, layers of your own cannot. The input `input` has a free batch size; it holds `int64` tokens if the network starts with an `Embedding`, float32 values otherwise. The output `output` has the values of `Predict`. The labels are in the metadata.

The files use operators of version 13. The tests compute every kind of layer with a separate interpreter and compare it with the network. The official checker of ONNX accepts the files; they have not been run with ONNX Runtime yet, so compare a few predictions first.

gopher-deep cannot read ONNX files. For weights from Python, see [fine-tuning](finetuning.md).

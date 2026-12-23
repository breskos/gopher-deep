# Safe operation

A model in production changes and fails like any other software. This guide shows how to replace it without a break, how to notice that a new one is worse, and how to go back.

All parts work alone. A server with everything:

```go
model, err := persist.LoadModel("model.safetensors") // tests itself
limits, err := serve.NewLimits(train, 0.5)
drift, err := serve.NewDrift(train, 1000)
feedback, err := serve.NewFeedback(100000, file)

handler, err := serve.NewHandler(model.Network, serve.Config{
	Version: model.Version, Limits: limits, Drift: drift, Feedback: feedback,
})
defer handler.Close()
err = serve.ListenAndServe(ctx, "localhost:8080", handler) // until ctx ends
```

## A model file that tests itself

```go
fingerprint, err := data.Fingerprint(train)
err = persist.SaveModel("model.safetensors", &persist.Model{
	Network: net,
	Version: "v7",
	Data:    fingerprint,
	Metrics: map[string]float64{"accuracy": 0.97},
	Samples: samples, // a few typical inputs
})

model, err := persist.LoadModel("model.safetensors")
```

The file contains the outputs for the samples. `LoadModel` computes them again:

| Error | Meaning |
| --- | --- |
| `persist.ErrFormat` | The file is damaged: its SHA-256 is wrong |
| `persist.ErrSelfTest` | The network computes something else on this computer |

Differences of up to a thousandth of the largest output are fine, because processors round differently. Everyone who has the file can read the samples, so do not use private data. The checksum does not protect from someone who changes the file on purpose. For that, sign the file, for example with `crypto/ed25519`.

`LoadNetwork` reads these files too, without the checks.

## Replace a model

```go
err := handler.Swap(serve.Model{Network: next, Version: "v8", Limits: limits, Drift: drift})
err = handler.Rollback() // back to v7
```

No request is lost: those that have begun get their answer from the old model. A network with other shapes or without finite outputs is refused, and the old one stays. The old model stays in memory, so that `Rollback` takes no time.

When to load a new file is up to your program: on a signal, by a timer or by a request from an administrator. There is no HTTP address for it on purpose.

## Try before you switch

```go
err := handler.Try(serve.Model{Network: next, Version: "v8"}, 0) // nobody notices it
// ... after some hours
report, ok := handler.Trial()
fmt.Println(report.Samples, report.Agreement, report.Examples)
err = handler.Promote() // or handler.StopTrial()
```

The candidate computes every request too, after the answer was sent. `Examples` has the last inputs for which both chose different classes: look at them, because agreement alone does not tell who is right.

With a share above 0, for example 0.05, the candidate answers 5 % of the requests itself. If it fails, the current model answers. The `version` in every answer tells which one it was.

The candidate needs as much computing time as the current model. If it cannot keep up, `Skipped` counts the samples it missed.

## Swap only for something better

```go
comparison, swapped, err := handler.SwapIfBetter(ctx, serve.Model{Network: next, Version: "v8"}, held)
```

`held` are samples that neither network has seen in training. The candidate must be better by more than chance explains. With few samples, small improvements are therefore refused: from 90 to 92 % takes several hundred to a few thousand of them. `evaluation.Compare` does the same without a server.

## Reject strange inputs

A network answers every input, also one that makes no sense, and often sounds sure.

```go
limits, err := serve.NewLimits(train, 0.5) // half of the usual range more on both sides
```

A request with a value outside gets status 422 and the reason: `column 3 is 1200, allowed is -20 to 140`. This finds wrong units, missing scaling and broken sensors. It does not find a strange combination of usual values. Without a server, use `limits.Check`.

## Learn from corrections

With `Feedback`, every answer has an `id`. When the right answer is known, send it:

```
curl -d '{"id": "K7Q...", "label": "green"}' http://localhost:8080/feedback
```

Send it for right predictions too, otherwise only the mistakes count. `feedback.Accuracy("v7")` is the accuracy in use; `/metrics` has it as `gopherdeep_live_accuracy`. Networks without labels take `"target": [...]` instead.

Every correction is one line of JSON in the file, with the input. Treat it like the data of your users. For the next training:

```go
corrections, err := serve.ReadCorrections(file)
set, err := serve.CorrectionSet(corrections, net.Input(), net.Labels())
all, err := data.Join(train, set)
```

Then train a new network with `nn.Fit`, and let `SwapIfBetter` decide. Look at the corrections first: whoever can send them can also teach the network nonsense.

## Look inside

| Address | Answer |
| --- | --- |
| `/health` | 200 while the program works |
| `/ready` | 200 while new requests are welcome, 503 when the server stops |
| `/info` | Shapes, labels and version |
| `/metrics` | Counters, a histogram of the latency, version, drift, candidate and live accuracy for Prometheus |

`serve.ListenAndServe` stops in order when its context ends: `/ready` answers 503, open requests get up to ten seconds, then it returns.

Changes of the model and failures go to `Config.Logger`, by default `slog.Default()`. Inputs are never logged.

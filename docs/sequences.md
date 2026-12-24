# Sequences

A sequence is a tensor of the shape `[steps, values]`: hours with measurements, or words of a text. All samples of a network have the same number of steps.

## Time series

```go
// series has the shape [time, values]; forecast column 0 three rows ahead.
all, err := data.Windows(series, 24, 3, 0)
train, test, err := data.Cut(all, 0.2) // the last 20 % for testing

net, err := nn.New(nn.Config{Input: []int{24, 4}, Layers: models.GRU(1, 32)})
history, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{LearningRate: 0.005, ClipNorm: 1})
forecast, err := net.Predict(x) // x has the shape [24, 4]
```

- **Use `Cut`, not `Split`.** Neighboring samples overlap. After a random split, the network would have seen most of the validation data.
- **Scale the values** to about mean 0 and deviation 1, computed on the training part only.
- **Add what you know about the time**, for example the sine and cosine of the hour and a column for weekends.
- **Compare with simple rules.** "Same value as now" and "same as yesterday" are often hard to beat.

In a quality test on a generated demand series, a GRU with 32 values of state has a mean squared error of 0.015. Repeating the last value gives 0.458, the value of the day before 0.152.

## Text

A `Vocabulary` turns words or characters into numbers:

```go
v, err := data.NewVocabulary(data.Words, texts, 10000) // the 10,000 most frequent tokens
set, err := v.Texts(texts, classes, 20)                // 20 tokens per text

net, err := nn.New(nn.Config{Input: []int{20}, Layers: models.TextCNN(v.Len(), 2), Labels: labels})
// ... train ...
x, err := v.Input("The pizza was not good.", 20)
label, err := net.Classify(x)
```

- **Different lengths:** shorter texts get `PadToken` in front, longer ones lose their end. The network learns to ignore the padding; [transformers](transformers.md) leave it out.
- **Unknown words** become `UnknownToken`. It does not occur in training unless the size of the vocabulary is limited, so limit it a little.
- **`Subwords`** divides rare words into parts, so that almost nothing is unknown.
- **Tokenizers of other models:** `data.ReadTokenizer("tokenizer.json")` reads WordPiece (BERT), byte-level BPE (GPT-2, RoBERTa, Llama 3, Qwen) and SentencePiece (XLM-RoBERTa, Llama 2, Mistral) from the Hugging Face hub and returns a `Vocabulary`, too. `Encode` adds the tokens that the model puts around every text, such as `[CLS]` and `[SEP]`, but treats whatever looks like a special token inside the text, such as `<|im_start|>`, as ordinary text, so it is safe for texts of users. `EncodeSpecial` reads such tokens, for texts of your own, and `EncodeText` encodes a part of a larger text without the tokens around it.
- **Save the vocabulary** with `json.Marshal` next to the model.

For a few hundred to a few thousand texts, pretrained embeddings are usually better than a network trained from scratch, see [gopher-embed](https://github.com/breskos/gopher-embed).

## Layers

| Layer | Result for `[steps, values]` | Purpose |
| --- | --- | --- |
| `Embedding(entries, size)` | `[steps, size]` for `[steps]` | A trained row of values for every token |
| `GRU(hidden)` | `[steps, hidden]` | Reads step by step and remembers what matters |
| `LSTM(hidden)` | `[steps, hidden]` | Like `GRU`, with a second state and more parameters |
| `GRU(n, Bidirectional())` | `[steps, 2·n]` | Also reads from the end to the start; for texts and recordings, not for forecasts. `LSTM` has it, too |
| `Conv1D(filters, size)` | `[steps, filters]` | Finds patterns of neighboring steps; fast. Options as for `Conv` |
| `LastStep()` | `[values]` | The state after reading everything; use it after `GRU` and `LSTM` |
| `MeanSteps()`, `MaxSteps()` | `[values]` | Mean or maximum over all steps; use them after `Conv1D` |

The formulas and the order of the weights in `GRU` and `LSTM` are those of PyTorch.

If the training loss jumps, set `ClipNorm: 1`: gradients through many steps can become very large.

## Live data

For a stream of measurements, a `Stepper` reads one step at a time and remembers the state, instead of computing the whole window again:

```go
s, err := net.NewStepper()
for values := range measurements {
	y, err := s.Step(values...)
}
```

It works for networks whose steps do not depend on later ones: `GRU`, `LSTM`, `Conv1D` with `PastOnly`, `Attention` with `Causal`, `Dense`, activations and similar layers. [Signals and streams](signals.md) has more, also about sound and unusual measurements.

## Architectures

| Function | Use it for |
| --- | --- |
| `models.GRU(outputs, hidden)` | Forecasts and classification of time series |
| `models.TCN(outputs, width, levels)` | Long signals and streams; trains faster than `GRU` |
| `models.TextCNN(entries, classes)` | Classification of short texts |

In a quality test, generated reviews such as "the soup was not good but the staff was friendly" have to be classified. `TextCNN`, GRU and LSTM get all 1,000 test reviews right; a network that ignores the order of the words reaches 75 %. Real texts are much harder.

Complete programs: [examples/forecast](../examples/forecast) and [examples/sentiment](../examples/sentiment).

# Transformers

A transformer reads all steps of a sequence at once. In every block, attention collects information from the steps that matter to each other, and a small dense network processes every step.

For short texts and little data, `models.TextCNN` and GRU are usually as good and train faster, see [sequences](sequences.md). Transformers pay off with more data or pretrained weights.

## Classify texts

```go
net, err := nn.New(nn.Config{
	Input:  []int{20}, // tokens per text
	Layers: models.TextTransformer(v.Len(), len(labels), models.TransformerConfig{Width: 64, Heads: 4, Blocks: 2}),
	Labels: labels,
})
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{WarmupSteps: 200, ClipNorm: 1, WeightDecay: 0.01})
```

The padding in front of short texts takes part in the attention. The network learns to ignore it.

`TransformerConfig` sets the size and the dropout. Its zero value stands for the numbers above.

## Write texts

```go
v, err := data.NewVocabulary(data.Characters, []string{text}, 100)
set, err := data.NextTokens(v.Encode(text), 64, 64) // predict every next character

net, err := nn.New(nn.Config{Input: []int{64}, Layers: models.LanguageModel(v.Len(), models.TransformerConfig{})})
// ... train ...
tokens, err := models.Generate(net, v.Encode("The "), models.GenerateConfig{Temperature: 0.6})
fmt.Println(v.Decode(tokens))
```

- **Temperature:** low values give safe, repetitive texts, high values more variety and more mistakes.
- **Context:** the network sees at most as many tokens as its input has steps.
- **Expectations:** a model of this size learns to spell and picks up the form of its texts, not their meaning.

## Training

| Setting | Recommendation |
| --- | --- |
| `WarmupSteps` | 100 to 500. The learning rate rises slowly, because large first steps can ruin the attention. |
| `ClipNorm` | 1 |
| `WeightDecay` | 0.01. Together with Adam, the default, this is AdamW. |
| `LearningRate` | 0.001 to 0.003 for small networks, with `nn.CosineDecay` |

## Layers

| Layer | Purpose |
| --- | --- |
| `Attention(heads)` | Multi-head self-attention. With `Causal()`, a step does not see later ones |
| `Positions()` | Adds a trained row of values to every step; attention alone ignores the order |
| `LayerNorm()` | Normalizes every step on its own |
| `GELU()` | Smooth variant of `ReLU` |

`models.TransformerBlock(width, heads, dropout)` combines them with residual connections, with the normalization in front of attention and dense network.

For attention between two sequences, use `grad.Tape.Attention` with separate queries, keys and values in a [layer of your own](layers.md).

The complete program is in [examples/textgen](../examples/textgen).

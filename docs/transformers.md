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

`TransformerConfig` sets the size and the dropout. Its zero value stands for the numbers above. With `Rotary`, the network learns distances between tokens instead of fixed positions.

Short texts are filled up with padding, which the network leaves out. If the padding token is not 0, set `Padding: v.Padding()`.

### Learn from texts without labels first

Labels are expensive, texts are not. As with BERT, a network first learns to fill gaps in many texts and then needs fewer labels:

```go
v, err = v.WithSpecial("<mask>")
mask, _ := v.Token("<mask>")
gaps, err := data.MaskedTokens(tokens, 20, mask, v.Len(), 0.15, rng)
cfg := models.TransformerConfig{}
language, err := nn.New(nn.Config{Input: []int{20}, Layers: models.MaskedLanguageModel(v.Len(), cfg)})
// ... train, then save as language.safetensors ...

net, err := nn.New(nn.Config{Input: []int{20}, Layers: models.TextTransformer(v.Len(), len(labels), cfg), Labels: labels})
missing, err := persist.LoadPretrained("language.safetensors", net, nil) // all but the last layer
```

## Write texts

```go
v, err := data.NewVocabulary(data.Subwords, []string{text}, 2000)
set, err := data.NextTokens(v.Encode(text), 64, 64) // predict every next token

net, err := nn.New(nn.Config{Input: []int{64}, Layers: models.LanguageModel(v.Len(), models.TransformerConfig{})})
// ... train ...
tokens, err := models.Generate(ctx, net, v.Encode("The "), models.GenerateConfig{Temperature: 0.6})
fmt.Println(v.Decode(tokens))
```

- **Tokens:** `data.Subwords` turns frequent words into one token and rare ones into several. For small texts, use `data.Characters`.
- **Temperature:** low values give safe, repetitive texts, high values more variety and more mistakes.
- **Limits:** `TopK` and `TopP` leave out unlikely tokens, `Stop` ends the text at a certain token, `Never` rules tokens out.
- **Live output:** `OnToken` is called with every new token, for example to print it at once.
- **Context:** the network sees at most as many tokens as its input has steps. When it is full, it forgets the oldest quarter.
- **Speed:** the network remembers what it computed for earlier tokens. The default size writes about 45,000 tokens per second on an Apple M4.
- **Expectations:** a model of this size learns to spell and picks up the form of its texts, not their meaning. For answers, use one that others have trained, see [language models](language.md).

## Turn one sequence into another

`models.Translator` reads a source with an encoder and writes a target with a decoder: translations, corrections, dates in another format.

```go
v, err = v.WithSpecial("<start>", "<end>")
start, _ := v.Token("<start>")
end, _ := v.Token("<end>")
set, err := data.Pairs(sources, targets, 20, 24, start, end) // both as token numbers

net, err := nn.New(nn.Config{Input: []int{20 + 24}, Layers: models.Translator(v.Len(), 20, 24, models.TransformerConfig{})})
// ... train ...
tokens, err := models.Translate(ctx, net, v.Encode(text), models.TranslateConfig{Start: start, End: end})
```

`TranslateConfig.Beams`, for example 4, follows that many beginnings at the same time instead of only the most likely one, which often gives slightly better targets.

In a quality test, a network with 31,000 parameters learns to reverse sequences and gets all of 200 new ones right.

## Training

| Setting | Recommendation |
| --- | --- |
| `WarmupSteps` | 100 to 500. The learning rate rises slowly, because large first steps can ruin the attention. |
| `ClipNorm` | 1 |
| `WeightDecay` | 0.01. Together with Adam, the default, this is AdamW. |
| `LearningRate` | 0.001 to 0.003 for small networks, with `nn.CosineDecay` |
| `Optimizer` | `nn.Muon()` often needs fewer epochs than Adam, see [training](training.md#adam-or-muon) |

## Layers

| Layer | Purpose |
| --- | --- |
| `Attention(heads)` | Multi-head self-attention. With `Causal()`, a step does not see later ones; `IgnorePadding()` hides padding; `Rotary()` works without `Positions` |
| `CrossAttention(heads, source)` | The steps after the first `source` ones look at those |
| `Embedding(n, size, MarkPadding(0))` | Tells later layers which steps are padding |
| `MeanTokens()` | Mean over all steps that are not padding |
| `Part(from, to, layers...)`, `Steps(from, to)` | Applies layers to some of the steps, keeps some of the steps |
| `Positions()` | Adds a trained row of values to every step; attention alone ignores the order |
| `LayerNorm()` | Normalizes every step on its own |
| `GELU()` | Smooth variant of `ReLU` |

`models.TransformerBlock(width, heads, dropout)` combines them with residual connections, with the normalization in front of attention and dense network.

For anything else, use `grad.Tape.AttentionWith` with separate queries, keys and values in a [layer of your own](layers.md).

The complete program is in [examples/textgen](../examples/textgen).

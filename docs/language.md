# Language models

A language model has read a large part of the internet and can answer questions, summarize, translate, and sort texts, without any training by you. Package `language` runs such models inside a Go program: no server, no other program, and no text leaves the computer.

```go
m, err := language.Load("SmolLM2-135M-Instruct-Q8_0.gguf", language.Config{})
answer, err := m.Chat(ctx, []language.Message{{Role: "user", Text: "Why is the sky blue?"}}, language.Options{})
fmt.Println(answer.Text)
```

Try it: `go run ./examples/language chat model.gguf`

## Choose a model

`Load` reads files in the format GGUF, in which most free models are offered, and folders of [Hugging Face](https://huggingface.co/models?library=gguf) with `config.json`, `tokenizer.json` and `*.safetensors`. It knows these architectures:

| Architecture | Models |
| --- | --- |
| `llama` | Llama 2 and 3, SmolLM, TinyLlama, Mistral, Falcon 3 |
| `qwen2`, `qwen3` | Qwen 2, Qwen 2.5, Qwen 3 |
| `gemma3` | Gemma 3, the text part; every sixth block sees everything, the others a window |
| `phi3` | Phi 3 with up to 4096 tokens |
| models with experts | Mixtral, Qwen 2 and Qwen 3 with experts, such as Qwen3-30B-A3B |

Models with **experts** have many dense parts, of which a router chooses a few for every token. All weights must be in memory, but every token computes only the chosen ones: Qwen3-30B-A3B has 30 billion weights, needs about 17 GB with 4 bits and writes about as fast as a model of 3 billion.

| Weights | Memory with 4 bits | Good for |
| ---: | ---: | --- |
| 0.1 billion | 0.1 GB | trying things out, simple texts after an adaptation |
| 0.5 billion | 0.3 GB | sorting texts, short answers |
| 1 to 3 billion | 0.6 to 2 GB | summaries, answers from a given text |
| 8 billion | 5 GB | most tasks, if the computer has 16 GB |

- **Take one that can answer.** Names with *Instruct* or *Chat* have learned to follow instructions. The others only continue texts, with `Generate`.
- **Bits:** files with `Q4_K_M` or `Q8_0` in their names are good choices. With 8 bits, you will hardly notice a difference to the original; 4 bits are half as large, faster and a little worse. `Config.Bits` makes 4 bits out of any file.
- **Licenses** differ, and some forbid certain uses. Read the one of your model.
- **Expect mistakes.** Models invent facts that sound right, small ones often. Give them the text that contains the answer, and check what matters.

## Have a conversation

The model itself remembers nothing. A `Session` does, and reads only what is new:

```go
s := m.NewSession("You help customers of a bicycle shop. Answer in one or two sentences.")
answer, err := s.Ask(ctx, "My chain jumps. What can I do?", language.Options{
	Tokens: 200,
	OnText: func(text string) bool { fmt.Print(text); return true }, // word by word
})
answer, err = s.Ask(ctx, "And if that does not help?", language.Options{})
```

When the conversation no longer fits, `Ask` forgets the oldest questions. If you keep the messages yourself, use `Session.Chat`.

| Option | Effect |
| --- | --- |
| `Greedy` | Always the most likely word: the same question gets the same answer |
| `Temperature` | Low for facts, high for ideas |
| `TopP`, `TopK` | Leave out unlikely words |
| `Repeat` | 1.1 helps small models that repeat themselves |
| `Stop` | Ends the answer before a text such as `"\n"` |
| `Draft`, `Guesses` | A small model guesses, the large one checks, see [faster with a helper](#faster-with-a-helper) |

What users write cannot pretend to be an instruction of the system: names such as `<|im_start|>` are ordinary text in their messages. But a model can still be talked into things. Do not let its answers trigger anything that you would not let the user do.

## Sort texts without training

Do not let the model write the name of a class; ask how likely each one is. That is faster, never gives anything else, and tells how sure the model is:

```go
p, err := m.Choose(ctx, []language.Message{
	{Role: "system", Text: "You sort mails. Answer only with complaint, question or praise."},
	{Role: "user", Text: mail},
}, []string{"complaint", "question", "praise"})
```

On the first 300 of the 593 [test reviews](https://github.com/breskos/gopher-deep-data/tree/main/text/reviews), a Llama 3.1 with 8 billion weights (Dolphin 3.0, 4 bits) told positive from negative in **98.3 %**, without having seen a single example. Counting words, trained with 2,386 examples, reaches 77.0 % on the same 300. The price is time: 2.7 seconds per text instead of microseconds. The run ended after 300 texts because the computer had no memory left. The reviews have been public for years, so the model may have read some of them during its training. Smaller models are faster and make more mistakes; measure yours.

Repeat it with a table of your own: `go run ./examples/language classify model.gguf reviews.csv`

## Adapt a model

If instructions are not enough, show the model examples. `Adapt` trains small corrections (LoRA) and leaves the weights as they are, so a file with 4 or 8 bits is enough:

```go
examples := [][]language.Message{
	{{Role: "user", Text: "Order 1234, two lamps, one broken"}, {Role: "assistant", Text: `{"order": 1234, "problem": "broken"}`}},
	// some hundred more
}
a, err := m.Adapt(language.AdaptConfig{Steps: 128})
set, err := m.Conversations(examples, 128)
train, val, err := data.Split(set, 0.1, rng)
history, err := a.Fit(ctx, train, val, nn.FitConfig{Progress: os.Stderr})

adapted := a.Model() // use it like any other
err = a.Save("orders.safetensors")
```

Later, `m.WithCorrections("orders.safetensors")` returns the adapted model. The file is small, and many variants can share the weights of one model.

- **Only the answers count.** `Conversations` teaches what the assistant says, not the questions. For texts without questions, use `m.Text(text, steps)`.
- **Memory:** training needs much more than answering. Lower `Steps`, `BatchSize` or `Rank`, or set `Recompute`.
- **Is it better?** Compare `Perplexity` of both models on texts that were not in the training, and count right answers.
- **Time:** adapting is realistic up to about a billion weights on an ordinary computer.

### Learn from preferences

Sometimes it is easier to say which of two answers is better than to write the perfect one. `Prefer` teaches that, with direct preference optimization (DPO):

```go
pairs := []language.Preference{
	{Messages: []language.Message{{Role: "user", Text: "Is the shop open on Sunday?"}},
		Chosen: "No, from Monday to Saturday, 9 to 18.", Rejected: "Maybe. Check the website."},
	// some hundred more
}
set, err := m.Preferences(ctx, pairs, 128) // computes how likely the model finds every answer now
a, err := m.Adapt(language.AdaptConfig{Steps: 128})
history, err := a.Prefer(ctx, set, nil, 0.1, nn.FitConfig{Progress: os.Stderr})
```

The model learns to find the chosen answers more likely and the rejected ones less likely than before. `beta` keeps it near what it was: larger values change less. The loss starts at 0.69 and falls; below 0.3 the model prefers most chosen answers. Often `Fit` with good answers comes first, then `Prefer` with pairs.

## Serve it

```go
h, err := language.NewHandler(m, language.ServerConfig{})
err = serve.ListenAndServe(ctx, "localhost:8080", h) // until ctx ends
```

When ctx ends, the handler drains: new requests get status 503 and `/health` says so, answers that are being written finish. `ServerConfig.Queue` limits the requests that wait and `MaxBody` their size.

The handler speaks the format of the OpenAI API, `POST /v1/chat/completions`, also word by word with `"stream": true`. Programs for that API work with it once you change their address. A conversation that goes on is not read again from the beginning. There is no login: put it behind a server that has one.

**Several users:** `ServerConfig.Sessions` answers that many requests at the same time. Their next tokens are computed in one pass, which reads the weights once for all, so several answers take not much longer than one. With a model of 110 million weights and 4 bits, larger than the caches of the processor, an M4 wrote 279 tokens per second for one user, 562 for four and 711 for eight. The larger the model, the more it gains. Sessions in goroutines of your own are computed together just the same.

## Faster with a helper

A small model of the same family, for example Qwen2.5-0.5B for Qwen2.5-7B, guesses the next tokens, and the large model checks several guesses in one pass:

```go
small, err := language.Load("qwen2.5-0.5b-instruct-q8_0.gguf", language.Config{})
a, err := s.Ask(ctx, question, language.Options{Draft: small, Guesses: 4})
```

The large model keeps the guesses that it would have chosen itself and replaces the first one it would not have. The answers are the same in kind as without the helper; with `Greedy` they are exactly the same. Checking five tokens costs about as much as writing two, so the gain depends on how often the small model is right: often with code and facts, less with free texts. Both models must have the same tokens, otherwise `Ask` returns `ErrModel`. Try it: `go run ./examples/language chat model.gguf draft.gguf`.

## Speed and memory

Measured on an Apple M4 with 16 GB, on the processor:

| Model | Weights | Reading | Writing |
| --- | ---: | ---: | ---: |
| Dolphin 3.0 Llama 3.1, 4 bits | 8 billion | 40 tokens/s | 13 to 15 tokens/s |

A token is about three quarters of an English word. The speed grows about as fast as the model shrinks: `go test ./language -run='^$' -bench=.` measures a small network with random weights, and `language chat` shows the speed of yours.

Reading is much faster than writing, because many words are computed at once. Writing is limited by the speed of the memory: every word needs all weights.

Go frees memory only after it has grown to about twice of what is needed. If a large model barely fits, set the limit that your computer can afford, for example `GOMEMLIMIT=10GiB`.

### On the graphics card

On a Mac, the graphics card writes faster than the processor. Open the card with the module [gpu](gpu.md) and pass it:

```go
card, err := gpu.Open()
if err != nil {
	return err
}
defer card.Close()
m, err := language.Load("model.gguf", language.Config{Device: card})
```

The weights move to the card with the first answer and stay there, packed with 4 or 8 bits as in the file. The keys and values of every conversation stay there as well, so a token needs no copies back and forth, only its scores come back. A model of about 700 million weights with 4 bits, with random weights, on an Apple M4:

| | Processor | Card |
| --- | ---: | ---: |
| Writing | 92 tokens/s | 173 tokens/s |
| Reading 256 tokens | 514 tokens/s | 383 tokens/s |

Writing, where every token needs all weights, is the card's strength. Reading a long question is faster on the processor, whose matrix unit computes many tokens at once; for short questions and long answers the card wins. The card computes the weights exactly as packed, the processor rounds the inputs to 8 bits first, so the scores differ in the last digits; with `Greedy` the answers were the same. `cd gpu && go test -run='^$' -bench=Language .` measures it, and `cd gpu && go run ./examples/write model.gguf "a question"` compares both with your model.

On the card: the packed products, RMS normalization, the turning of positions, attention over the kept keys and the functions in between. Embeddings, choosing the next token, adapting with `Adapt` and learning from preferences stay on the processor. Several sessions share a card as they share a processor. A conversation stays on the device where it began; after `Session` cuts it back to the start, it may move.

## Other models

- **Another tokenizer or template:** if `Load` or `Chat` reports an unknown one, pass `Config.Tokenizer` with the `tokenizer.json` of the model, or write a `Config.Template`. `language.ChatML` shows how short that is.
- **Train a small model from scratch:** see [transformers](transformers.md#write-texts). `nn.RMSNorm`, `nn.SwiGLU` and the options `nn.Rotary` and `nn.KeyHeads` build networks like Llama.
- **Not supported:** images as input, Gemma 2 (its scores are capped), Phi 3 and 4 for long texts (longrope), DeepSeek and other architectures. Mistral and Phi 3 read at most as many tokens as their window, because they learned with one.

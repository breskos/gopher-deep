# Language models

A language model has learned from a very large amount of text and can answer questions, summarize, translate, and sort texts, without any training by you. Package `language` runs such models inside a Go program: no server, no other program, and no text leaves the computer.

```go
m, err := language.Load("SmolLM2-135M-Instruct-Q8_0.gguf", language.Config{})
answer, err := m.Chat(ctx, []language.Message{{Role: "user", Text: "Why is the sky blue?"}}, language.Options{})
fmt.Println(answer.Text)
```

Try it: `go run ./examples/language chat model.gguf`

## Choose a model

`Load` reads files in the format GGUF, in which most openly published models are offered, and folders of [Hugging Face](https://huggingface.co/models?library=gguf) with `config.json`, `tokenizer.json` and `*.safetensors`. It knows these architectures:

| Architecture | Models |
| --- | --- |
| `llama` | Llama 2 and 3, SmolLM, TinyLlama, Mistral, Falcon 3 |
| `qwen2`, `qwen3` | Qwen 2, Qwen 2.5, Qwen 3 |
| `gemma3` | Gemma 3, the text part; every sixth block sees everything, the others a window |
| `phi3` | Phi 3 with up to 4096 tokens |
| `granite` | Granite 3 of IBM, with its own template and instructions that name the date |
| `smollm3` | SmolLM3; every fourth block does not turn the positions, and it thinks before it answers |
| `olmo2` | OLMo 2 of Ai2, whose norms follow attention and the dense part |
| models with experts | Mixtral, Qwen 2 and Qwen 3 with experts, such as Qwen3-30B-A3B |

Models with **experts** have many dense parts, of which a router chooses a few for every token. All weights must be in memory, but every token computes only the chosen ones: Qwen3-30B-A3B has 30 billion weights and needs about 17 GB with 4 bits; it should write about as fast as a model of 3 billion, because only about 3 billion weights take part per token. Models with experts were tested with small files made for the tests, not yet with published weights.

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
| `Schema` | The answer is JSON of a schema, see [answers in JSON](#answers-in-json) |
| `Tools`, `ToolChoice` | The model calls functions, see [call tools](#call-tools) |
| `OnThought` | Gets the thoughts of models that think, word by word, see [models that think](#models-that-think) |

What users write cannot pretend to be an instruction of the system: names such as `<|im_start|>` are ordinary text in their messages. But a model can still be talked into things. Do not let its answers trigger anything that you would not let the user do.

### Models that think

SmolLM3, Qwen3 and the distilled models of DeepSeek-R1 think before they answer, between `<think>` and `</think>`. `Answer.Thought` has those thoughts, `Answer.Text` only the answer; `OnText` gets only the answer, `OnThought` the thoughts. `Ask` keeps only the answer in `Messages`, as the models expect it. The server sends the thoughts as `reasoning_content`, like other servers do.

Thinking makes answers better and much longer: give such models a larger `Tokens`. SmolLM3 thinks unless the instructions contain `/no_think`:

```go
s := m.NewSession("Answer briefly. /no_think")
```

### The template

Every model has learned conversations in a form of its own, its template. `Load` recognizes ChatML (Qwen, SmolLM), Llama 3, Mistral, Zephyr, OLMo 2, Granite and SmolLM3 from the template in the file, and the prompts are the same, character for character, as those that the template of the file gives in Python. The templates of Granite and SmolLM3 write the date of today into the instructions; the token at the start is added if the template begins with it.

Every other template, such as those of Gemma 3, Phi 3, Phi 4, DeepSeek-R1 and Mistral Small 3, is run as it is written in the file, in the language Jinja, as `transformers` and llama.cpp do. The interpreter is written in Go and knows what chat templates use: conditions, loops, `namespace`, macros, filters such as `tojson`, `trim` and `selectattr`, the methods of strings, lists and dicts, `raise_exception` and `strftime_now`. What the template writes itself may contain special tokens such as `<start_of_turn>`; the texts of the messages stay ordinary text, even if somebody writes such a name into them. If the template refuses a conversation, for example because the roles do not alternate in Gemma 3, `Chat` returns `ErrTemplate` with its reason.

A template is a program from the model file, so it runs with limits: about a million steps, macros 100 deep, 16 MB per string and for the prompt, and a bound on the work of all strings together. A template that goes beyond them returns `ErrTemplate` within a second instead of hanging the program or filling its memory.

Tools are described in the instructions, in the way of Hermes, as for ChatML. Only a model file without a template, or with one that cannot be read, needs a `Config.Template`; `Generate` works without one. The templates of 23 published models, from Gemma 3 and Phi 4 to DeepSeek-R1 and gpt-oss, write the same prompts as Jinja2 in Python for 322 conversations, character for character, and refuse the same ones; see [results](results.md#correctness). Gemma 3 1B and Phi-3-mini answered sensibly from their published GGUF files; their scores have not been compared with `transformers` yet. The GGUF file of Phi-3-mini has an older template than the one on Hugging Face; the older one drops system messages.

## Answers in JSON

A program that reads the answer needs it in a form that it can parse. A schema in the language [JSON Schema](https://json-schema.org) makes sure of it: at every step the model can only choose tokens that keep the answer valid, so it is always complete JSON of the schema, unless `Tokens` ends it before:

```go
schema, err := language.NewSchema([]byte(`{
	"type": "object",
	"properties": {
		"order":   {"type": "integer"},
		"problem": {"enum": ["broken", "missing", "late"]}
	},
	"required": ["order", "problem"]
}`))
a, err := m.Chat(ctx, []language.Message{
	{Role: "system", Text: "Read the complaint and answer in JSON."},
	{Role: "user", Text: mail},
}, language.Options{Schema: schema})
var complaint struct {
	Order   int
	Problem string
}
err = json.Unmarshal([]byte(a.Text), &complaint)
```

The schema only shapes the answer; tell the model in the messages what it should write, or it fills the form with whatever fits. Objects with `properties` get only those, in any order; strings, arrays, `enum`, `const`, `anyOf` and references with `$ref` are kept, `pattern`, `format`, `minimum` and `maximum` are not. Finding the allowed tokens costs about 0.3 ms per token with a vocabulary of 150,000 tokens, little against the time of the token itself. `Draft` is not used then.

## Call tools

A model can ask your program to do something: look up an order, compute, search. Describe the functions, and the answer holds calls instead of a text:

```go
tools := []language.Tool{{
	Name:        "order_status",
	Description: "The status of an order",
	Parameters:  json.RawMessage(`{"type": "object", "properties": {"order": {"type": "integer"}}, "required": ["order"]}`),
}}
s := m.NewSession("You help customers of a bicycle shop.")
a, err := s.Ask(ctx, "Where is my order 1234?", language.Options{Tools: tools})
for _, c := range a.Calls {
	result := run(c.Name, c.Arguments) // your function
	s.Messages = append(s.Messages, language.Message{Role: "tool", Text: result, CallID: c.ID})
}
a, err = s.Chat(ctx, s.Messages, language.Options{Tools: tools}) // the answer with the result
s.Messages = append(s.Messages, language.Message{Role: "assistant", Text: a.Text, Calls: a.Calls})
```

The tools are written into the conversation in the form that the model has learned: Qwen, Hermes and most others between `<tool_call>` tags, Llama 3.1 and later as a JSON object. When a call begins, the arguments are guided by the parameters as with `Schema`, so they always fit. `ToolChoice` is `language.ToolsAuto` (the model decides), `ToolsNone`, `ToolsRequired` or the name of a tool that must be called. Whether a model calls tools well depends on its training: use one made for it, such as Qwen2.5-Instruct, and check what it calls before your program runs it.

## Vectors for search

`Embed` turns a text into a vector of length 1 that describes its meaning; texts that mean the same have a dot product near 1:

```go
e, err := language.Load("qwen3-embedding-0.6b-q8_0.gguf", language.Config{})
v, err := e.Embed(ctx, "How do I fix a flat tire?")
```

Models made for it, such as Qwen3-Embedding, give good vectors and tell in their file how the tokens are joined (`Info().Pooling`: the mean, the first or the last token). Most of them want an instruction before a question that searches, as their card describes, and none before the texts that are found. Chat models give vectors too, but poorer ones. To search, put the vectors into an `explain.NewIndex`, see [find similar things](similarity.md#find-similar-things).

## Sort texts without training

Do not let the model write the name of a class; ask how likely each one is. That is faster, never gives anything else, and tells how sure the model is:

```go
p, err := m.Choose(ctx, []language.Message{
	{Role: "system", Text: "You sort mails. Answer only with complaint, question or praise."},
	{Role: "user", Text: mail},
}, []string{"complaint", "question", "praise"})
```

On the first 300 of the 593 [test reviews](https://github.com/breskos/gopher-deep-data/tree/main/text/reviews), Dolphin 3.0, a community fine-tune of Llama 3.1 with 8 billion weights, in 4 bits, told positive from negative in **98.3 %**, without having seen a single example. Counting words, trained with 2,386 examples, reaches 77.0 % on the same 300. The price is time: 2.7 seconds per text instead of microseconds. The run was stopped after 300 texts, when the 16 GB of the computer were full: without `GOMEMLIMIT`, Go let the program grow to about twice the weights, see [speed and memory](#speed-and-memory). The reviews have been public for years, so the model may have read some of them during its training. Smaller models are faster and make more mistakes; measure yours.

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
- **Memory:** training needs much more than answering. Lower `Steps` or `Rank`, the `BatchSize` of `nn.FitConfig`, or set `Recompute`.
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

The handler speaks the format of the OpenAI API: `POST /v1/chat/completions`, also word by word with `"stream": true`, with `tools`, `tool_choice` and `response_format` (`json_object` or `json_schema`), and `POST /v1/embeddings`. Programs for that API work with it once you change their address: the official `openai` package of Python, with Qwen2.5-0.5B-Instruct in 8 bits, got a chat, a stream, a call of a tool and the answer to its result, `json_object`, `json_schema`, `max_tokens`, `stop` and vectors with `dimensions` as it expects them.

- **`seed`** gives the same answer to the same request as long as the server reads it the same way. If it reads the beginning of a conversation from another one and only the rest anew, a few scores change slightly, because inputs of weights in 4 and 8 bits are rounded, and with a temperature above zero the answer can change. The API of OpenAI promises no more either.
- **Vectors of a chat model** are only rough; a model made for vectors, such as Qwen3-Embedding, is much better at it. A conversation that goes on is not read again from the beginning, and a new one copies the beginning that it shares with another, such as long instructions. There is no login: put it behind a server that has one.

For vectors, every language model of the handler answers `/v1/embeddings`; better, give a model made for it:

```go
h, err := language.NewHandler(chat, language.ServerConfig{
	Embedders: map[string]language.Embedder{"embedding": e}, // e from language.Load
})
```

`ServerConfig.Embedders` takes anything with a method `Embed`, also a text encoder of your own.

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
| Dolphin 3.0 (Llama 3.1 fine-tune), 4 bits | 8 billion | 40 tokens/s | 13 to 15 tokens/s |
| SmolLM3, 4 bits (Q4_K_M) | 3 billion | 85 tokens/s | 18 tokens/s |
| Granite 3.3, 4 bits (Q4_K_M) | 2.5 billion | 100 tokens/s | 26 tokens/s |
| OLMo 2, 4 bits (Q4_K_M) | 1.5 billion | 300 tokens/s | 47 tokens/s |
| Qwen2.5-Instruct, 8 bits | 0.5 billion | 630 tokens/s | 55 tokens/s |

Reading means 400 tokens of a question, writing 128 tokens of an answer, one conversation. A token is about three quarters of an English word. The speed grows about as fast as the model shrinks: `go test ./language -run='^$' -bench=.` measures a small network with random weights, and `language chat` shows the speed of yours.

Reading is much faster than writing, because many words are computed at once. Writing is limited by the speed of the memory: every word needs all weights.

**Long conversations.** Every token that a conversation remembers needs memory: for a model with 28 blocks and 4 heads of keys of 128 values, 112 KB. With `Config{MemoryBits: 8}` the keys and values are kept in 8 bits, a quarter of that, so four times as many tokens or users fit; the scores change in about the third digit. They stay on the processor then, also with a `Device`.

**One beginning, many questions.** `Session.Copy` returns a session that remembers the same without reading it again: read a long document once, then ask about it in several copies, in goroutines of their own if you like.

Go frees memory only after it has grown to about twice of what is needed, and the weights count as needed: a model of 5 GB can make the program grow to 10 GB. If a large model barely fits, set the limit that your computer can afford, for example `GOMEMLIMIT=10GiB` or `debug.SetMemoryLimit`; then Go frees memory earlier and the program stays below it, as long as the weights and one conversation per user fit. The methods of `Model` reuse the memory of their sessions, so `Choose` over many texts produces little to free.

### On the graphics card

A language model can write on the graphics card. Open the card with the module [gpu](gpu.md) and pass it:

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
| Writing | 230 tokens/s | 171 tokens/s |
| Reading 256 tokens | 920 tokens/s | 384 tokens/s |

On an M4 the processor is faster at both: writing divides the products of single tokens among all cores, and reading uses its matrix unit. The card still pays off when the processor has other work to do, such as a server that also trains or computes other models. It may also pay off with a stronger graphics card; that has not been measured. The card computes the weights exactly as packed, the processor rounds the inputs to 8 bits first, so the scores differ in the last digits; with `Greedy` the answers were the same. `cd gpu && go test -run='^$' -bench=Language .` measures it, and `cd gpu && go run ./examples/write model.gguf "a question"` compares both with your model.

On the card: the packed products, RMS normalization, the turning of positions, attention over the kept keys and the functions in between. The embedding table of the tokens, choosing the next token, adapting with `Adapt` and learning from preferences stay on the processor. `Embed` computes on the card as well. Several sessions share a card as they share a processor. A conversation stays on the device where it began; after `Session` cuts it back to the start, it may move.

## Checked with published models

These models were loaded from the files that their makers or the community publish, and compared with the `transformers` package of Python, which computed with the same weights: those of the linear layers held in 16 bits, all computations in 32 bits:

| Model | Prompts as the template of the file writes them | Tokens of 17 texts | Best next token the same | Greedy answers the same, word for word |
| --- | --- | --- | ---: | --- |
| Qwen2.5-0.5B-Instruct, 8 bits | 7 of 7 | 17 of 17 | 265 of 278 | 7 of 7 |
| OLMo 2 1B Instruct, 4 bits | 7 of 7 | 17 of 17 | 194 of 196 | 6 of 7, the seventh the same for 22 tokens |
| Granite 3.3 2B Instruct, 4 bits | 7 of 7 | 17 of 17 | 398 of 431 | 6 of 7, the seventh differs in a near tie |
| SmolLM3 3B, 4 bits | 7 of 7 | 17 of 17 | 1438 of 1438 | 4 of 7, the others the same for 6 to 13 tokens |

The 17 texts have digits, German, Chinese and Japanese, emoji, code, line breaks of Windows and addresses of web pages. Where answers part, the two best tokens were nearly equal: the file has 4 or 8 bits, the reference 16 and 32. The scores of the last token agreed to a cosine between 0.998 and 0.99997. The answers made sense: Paris, 17 × 3 = 51, the German sentence in English, a Go function, an answer in the voice of a pirate, the name from an earlier turn.

**How exact, and why not more.** For packed weights the processor rounds the inputs of every product to 8 bits per block of 32 values, as llama.cpp does. So the scores, which span about 20, move by about 0.4 when the same text is read in one piece, in two or token by token, and the best token stayed the same at 15 of 16 positions. The reference keeps its weights in 16 bits to fit into 16 GB and computes in 32; on OLMo 2 that moved its scores by at most 0.011 and changed no best token. `Config{Bits: 8}`, which packs the 4 bits of SmolLM3 into 8 bits again, kept the best token at 1436 of 1438 positions.

**Tokens of answers.** Answers read again into tokens give the same tokens, with one exception: Granite once wrote two line breaks as two tokens, where its tokenizer makes one. That is the model, not the tokenizer, which agreed with the `tokenizers` package of Python on all 51 texts.

**Served with the `openai` package of Python**, with `ServerConfig{Sessions: 2}` and the model also as a model for vectors:

| | Qwen2.5 0.5B | OLMo 2 1B | Granite 3.3 2B | SmolLM3 3B, `/no_think` | SmolLM3 3B, thinking |
| --- | --- | --- | --- | --- | --- |
| Chat and stream | yes | yes | yes | yes | only with room for the thoughts |
| Calls of tools | yes | yes | yes | yes | yes |
| Answer from the result of a tool | yes | repeats the result | yes | yes | yes |
| `json_object` and `json_schema` | yes | yes | yes | yes | yes |
| `max_tokens` and `stop` | yes | yes | yes | yes | yes |
| The same `seed` gave the same answer | no | yes | yes | no | not tried: no answer in 20 tokens |
| Cosine of cat to kitten and to stocks | 0.80 to 0.81 | 0.77 to 0.58 | 0.79 to 0.72 | 0.62 to 0.71 | 0.62 to 0.71 |

SmolLM3 thinks first: a question of arithmetic took more than 600 tokens of thoughts, so a `max_tokens` of 20 ended before the answer. The thoughts came as `reasoning_content`, also word by word, and the answer apart from them. With `/no_think` in the instructions it answers directly. Where the same `seed` gave different answers, the second request read part of the first conversation from memory and the rest anew, which rounds differently, see `seed` [above](#serve-it). The vectors of language models for chat are rough, as the last row shows: only OLMo 2 and Granite put the cat nearer to the kitten than to stocks: use a model made for vectors where it matters. Small models also make mistakes of content: OLMo 2 and SmolLM3 gave Berlin a population of 3, valid by the schema; the schema shapes the answer, not its truth.

To repeat it with a model of yours, of an architecture that `transformers` knows:

```sh
go run ./internal/cmd/dequant model.gguf weights      # four bytes per weight
go test ./language -run Published -args -published model.gguf -dir out
python3 language/testdata/reference.py weights out    # pip install torch transformers jinja2 tokenizers
go test ./language -run Published -v -args -published model.gguf -dir out
```

## Other models

- **Another tokenizer or template:** if `Load` or `Chat` reports an unknown one, pass `Config.Tokenizer` with the `tokenizer.json` of the model, or write a `Config.Template`. `language.ChatML` shows how short that is.
- **Train a small model from scratch:** see [transformers](transformers.md#write-texts). `nn.RMSNorm`, `nn.SwiGLU` and the options `nn.Rotary` and `nn.KeyHeads` build networks like Llama.
- **Not supported:** images as input, Gemma 2 (its scores are capped), Phi 3 and Phi 4 mini for long texts (longrope), the own architectures of DeepSeek (V2, V3 and R1 itself; the distilled R1 models are Qwen and Llama and work). Mistral and Phi 3 read at most as many tokens as their window, because they learned with one.

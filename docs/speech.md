# Write down speech

There are two ways: a pretrained model that knows about 100 languages, or a small network of your own.

## With a pretrained model

[Whisper](https://huggingface.co/openai/whisper-base) has listened to 680,000 hours of speech and writes down what is said, without any training by you. Package `speech` runs it:

```go
m, err := speech.Load("whisper-base", speech.Config{})
clip, err := sound.Load("talk.wav")
t, err := m.Transcribe(ctx, clip, speech.Options{})
fmt.Println(t.Language, t.Text)
```

`Load` reads a Hugging Face model folder with `config.json`, `tokenizer.json`, the weights in `model.safetensors` or `pytorch_model.bin`, and `generation_config.json` if there is one. Download these files from the model page. `Config.Workers` says how many cores compute; zero uses all of them, 1 suits a server that answers many requests at once.

| Model | Weights | Size of a file in 32 bits | Good for |
| --- | ---: | ---: | --- |
| `openai/whisper-tiny` | 39 million | 150 MB | trying things out, small devices |
| `openai/whisper-base` | 74 million | 290 MB | clear speech |
| `openai/whisper-small` | 244 million | 970 MB | most recordings, most languages |
| `openai/whisper-large-v3-turbo` | 809 million | 1.6 GB in 16 bits | the best results that are still fast |

Models whose names end in `.en` know only English and are a little better at it.

- **Options:** `Language: "de"` says which language is spoken, otherwise the model recognizes it from the first 30 seconds. `Translate: true` writes the English translation. `Model.Language` returns how likely every language is.
- **Recordings** of any length and rate work; `sound.Load` reads WAV files, convert others with ffmpeg. Whisper hears 30 seconds at a time, and `Transcript.Segments` has the text of every 30 seconds. A word that is cut there may be lost or written twice.
- **How exact and how fast:** with `openai/whisper-base`, seven recordings in English, German and French, up to 34 seconds long and at 16 and 22 kHz, gave the same texts and translations as the reference implementation, word for word, and the right language. On an Apple M4 with 10 cores the model hears 30 seconds in about 0.4 s and writes a token in about 6 ms; a recording of 34 seconds took 1 s.
- **Expect mistakes:** in silence and noise, Whisper sometimes invents sentences, and it may repeat itself. Check what matters.

## With a network of your own

A network can listen to whole sentences and write them down, letter by letter. It is small and fast, and fits a few words, one speaker or a language that Whisper does not know. For training you need recordings and what is said in them. **Nobody has to mark when each letter is spoken:** the loss `nn.CTC` finds that out by itself.

The same works for everything that is read from one side to the other and whose text is known: handwriting, number plates, Morse code.

For single words out of a small list, [a classifier](signals.md#sound) is simpler and more reliable.

### Data

Write a list with one recording per line, a tab, and the text:

```
clips/1.wav	turn on the light
clips/2.wav	stop the music please
```

```go
files, texts, err := sound.ReadTranscripts("train.tsv")
letters, err := data.NewVocabulary(data.Characters, texts, 100)
tokens := make([][]int, len(texts))
for i, t := range texts {
	tokens[i] = letters.Encode(t)
}
f, err := sound.NewFeatures(sound.Config{Rate: 8000, Window: 40 * time.Millisecond, Step: 25 * time.Millisecond, Bands: 32})
set, err := sound.Transcripts(files, tokens, f, 4*time.Second) // nothing may be longer
```

Write all texts in lower case and numbers as words, so that the same sound always has the same letters. For other data, `data.WithTokens` adds texts to any data set of sequences.

### Train

```go
net, err := nn.New(nn.Config{
	Input:  f.Shape(4 * time.Second),
	Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, models.Transcriber(letters.Len(), 64)...),
})
history, err := nn.Fit(ctx, net, data.Apply(set, rng, sound.Delay(4), sound.Mask(1, 4)), val, nn.FitConfig{
	Loss: nn.CTC, BatchSize: 8, LearningRate: 0.003, ClipNorm: 1,
	Metrics: []nn.Metric{evaluation.TokenErrors},
})
```

For every step, the network returns one score per letter, and token 0 for "nothing new begins". At first it learns only that. Then the share of wrong letters suddenly falls, often within one epoch. If it does not:

- **Add short recordings.** With one or two words, it is much easier to find out which sound belongs to which letter.
- **Use small batches** of about 8. Early on, many steps matter more than exact ones.
- **Do not hide whole letters.** `sound.Mask` with more than one or two steps does that at 25 ms per step.
- **Give every letter enough steps.** A text needs at least one step per letter, and one more between equal ones. `Fit` reports texts that do not fit.

The accuracy that `Fit` reports has no meaning here.

### Read

```go
text, err := models.Transcribe(net, x, models.TranscribeConfig{})
fmt.Println(letters.Decode(text))
```

This takes the most likely letter of every step. It is better to follow several beginnings at once, and to know which letters often follow each other:

```go
ngram, err := models.NewNGram(tokens, 4, letters.Len()) // learns in a moment
text, err := models.Transcribe(net, x, models.TranscribeConfig{Beams: 16, Next: ngram.Score, Weight: 0.4})
```

`NewNGram` needs only texts, no recordings, so you can give it many more of them. It helps where people say what others have said before. Words that never occurred in its texts become less likely, for example names.

### Listen live

Build the network with `models.LiveTranscriber(letters.Len(), 64)` instead of `Transcriber`: it never waits for what comes later. With a `Stepper`, the letters appear while somebody speaks:

```go
stream := f.NewStream()
stepper, err := net.NewStepper()
var listener models.Listener
err = stream.Write(samples, func(row []float32) error {
	scores, err := stepper.Step(row...)
	if token, ok := listener.Step(scores); ok {
		fmt.Print(letters.Decode([]int{token}))
	}
	return err
})
```

### Is it good?

`evaluation.WordErrors` and `CharacterErrors` count what must be changed, added or removed to get the right text, as a share of the right one.

| Data | Way to read | Wrong letters | Wrong words |
| --- | --- | ---: | ---: |
| Computer voices, commands for a house | most likely letters | 6.5 % | 18.5 % |
| | 16 beams | 6.2 % | 17.5 % |
| | 16 beams and the language | **2.9 %** | **5.7 %** |
| Artificial speech, words that it has never heard | most likely letters | 1.8 % | 9.3 % |
| The same, trained as if all letters had the same length | most likely letters | 77 % | |

For the first rows, 16 computer voices spoke 1,600 sentences such as "turn on the lamp in the kitchen", and three other voices spoke 150 new ones. Training took half a minute on an Apple M4. Computer voices speak more clearly than people, and the sentences have only about 50 different words. Expect more mistakes with people, noise and free speech. Good systems for any topic learn from thousands of hours; this package is made for a limited one, such as commands, numbers or names of products.

[examples/transcribe](../examples/transcribe) trains with artificial speech, or with your recordings:

```
go run ./examples/transcribe -data train.tsv -test test.tsv -length 5s
```

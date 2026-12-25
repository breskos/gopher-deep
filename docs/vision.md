# Photos and words

Some models have learned from hundreds of millions of photos with their captions. They turn a photo and a sentence into vectors of the same space, and a sentence that describes a photo lies close to it. Package `vision` runs such models, [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) and its relatives, inside a Go program:

```go
m, err := vision.Load("clip-vit-base-patch32", vision.Config{})
photo, err := m.Image(ctx, img)
words, err := m.Text(ctx, "a dog on the beach")
fmt.Println(vision.Similarity(photo, words)) // about 0.3 if it fits, about 0.15 if not
```

With that you can:

- **Search photos with words:** compute the vector of every photo once and store it. For a search, compute the vector of the words and take the photos with the largest similarity.
- **Sort photos into classes that you only name,** without a single example: `Classify`.
- **Find similar photos:** compare the vectors of two photos.
- **Find duplicates and near duplicates:** their similarity is close to 1.

## Choose a model

`Load` reads a folder of Hugging Face with `config.json`, `tokenizer.json`, the weights in `model.safetensors` or `pytorch_model.bin`, and `preprocessor_config.json` if there is one. Download those four files of the model. `Config.Workers` says how many cores compute; zero uses all of them, 1 suits a server that answers many requests at once.

| Model | Weights | Size of a file in 32 bits | Good for |
| --- | ---: | ---: | --- |
| `openai/clip-vit-base-patch32` | 151 million | 600 MB | the start, fast |
| `openai/clip-vit-base-patch16` | 150 million | 600 MB | finer details, four times the work per photo |
| `openai/clip-vit-large-patch14` | 428 million | 1.7 GB | the best results of the three |

Other models of the type `clip` work as well, for example those trained for other languages or special photos.

`pytorch_model.bin` is read without Python and without running any of its code: only tensors and the few objects that hold them are accepted, and a file that asks for anything else is refused.

**How exact:** with `openai/clip-vit-base-patch32`, the vectors of texts and photos agree with those of the reference implementation to a cosine of 1.00000, because photos are scaled exactly like Pillow does it. On a laptop with 10 cores a photo takes about 45 ms, about 110 ms on one core.

## Search photos

```go
m, err := vision.Load("clip-vit-base-patch32", vision.Config{})
var vectors [][]float32
for _, img := range photos {
	v, err := m.Image(ctx, img)
	if err != nil {
		return err
	}
	vectors = append(vectors, v)
}

query, err := m.Text(ctx, "a red car in the snow")
best, top := -1, -2.0
for i, v := range vectors {
	if s := vision.Similarity(query, v); s > top {
		best, top = i, s
	}
}
```

The vectors have length 1, so `Similarity` is their dot product. For many photos, store the vectors and search them with an index of nearest neighbors, see [Similarity](similarity.md).

- **Write captions, not keywords:** "a photo of a red car in the snow" finds more than "red car snow".
- **Similarities are small:** a good fit for CLIP is about 0.3, a bad one about 0.15. Compare them with each other, not with a fixed threshold, or choose one with your own photos.
- **Texts are short:** CLIP reads 77 tokens, two of them its own. Longer texts lose their end.

## Classes without training

```go
labels := []string{"a photo of a cat", "a photo of a dog", "a photo of a bird"}
shares, err := m.Classify(ctx, img, labels)
// shares[i] is the share of labels[i], and all add up to 1.
```

`Classify` compares the photo with every label and turns the similarities into shares, as CLIP learned it. Sentences like "a photo of a …" work better than single words. If you have a few examples, train a small classifier on the vectors of `Image` instead: it is fast and usually better, see [Ready-made networks](pretrained.md#your-own-classes).

## How it works

CLIP has two transformers. The one for photos cuts a photo into squares, 32×32 pixels for `patch32`, and reads them like the words of a sentence. The one for texts reads the tokens. Both end in a projection to the same number of values. In training, CLIP saw batches of photos with their captions and learned to give every photo the largest similarity with its own caption.

`Image` scales the photo so that its shorter side has `Info().ImageSize` pixels, cuts the square in the middle and normalizes the colors as the model learned it. It scales bicubically, exactly as the Python library Pillow with which CLIP was made, so the vectors are the same as those of the reference implementation.

## Limits

- **Counting, reading and positions** are hard for CLIP: it confuses "two dogs" and "three dogs", reads text in photos badly, and mixes up left and right.
- **Prejudices:** CLIP learned from the internet and has learned its prejudices too. Do not use it to judge people.
- **Not supported yet:** SigLIP and other models of photos and words, and models that answer questions about photos. They are planned, see the [roadmap](../ROADMAP.md).

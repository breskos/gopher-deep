# Examples for gopher-deep

Every example is one program. All but [photos](#photos), [pretrained](#pretrained), [language models](#language-models), [whisper](#whisper), [photos and words](#photos-and-words) and [a language model on the graphics card](#a-language-model-on-the-graphics-card) work without external data. Run them from the root of the repository.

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

## Forecast

Predicts a generated electricity demand three hours ahead with a GRU and draws the forecast. See [docs/sequences.md](../docs/sequences.md).

```
go run ./examples/forecast
```

## Similar

Learns to compare handwritten digits without a single label and finds the most similar ones. See [docs/similarity.md](../docs/similarity.md).

```
go run ./examples/similar
```

## Transcribe

Learns to write down whole sentences, from artificial speech or your own recordings. See [docs/speech.md](../docs/speech.md).

```
go run ./examples/transcribe
```

## Photo search

Learns from images and sentences about them, then finds the image that a sentence describes. See [docs/similarity.md](../docs/similarity.md#images-and-sentences).

```
go run ./examples/photosearch
```

## Generate

Learns to draw digits, with diffusion, a variational autoencoder, or two networks against each other, and writes a picture of the results. See [docs/generate.md](../docs/generate.md).

```
go run ./examples/generate -way diffusion
```

## Objects

Finds circles, squares and triangles in colorful images and writes a picture with frames around them. See [docs/objects.md](../docs/objects.md).

```
go run ./examples/objects
```

## Recommend

Learns from purchases which products suit which customers, and checks the suggestions with later purchases. See [docs/similarity.md](../docs/similarity.md#recommendations).

```
go run ./examples/recommend
```

## Words

Learns to recognize spoken words and listens to a stream of them, step by step. Without arguments it uses artificial words; pass a folder with one subfolder of WAV files per word with `-data`. See [docs/signals.md](../docs/signals.md).

```
go run ./examples/words
```

## Sentiment

Classifies short generated reviews, where a "not" or "but" changes the meaning. Saves and loads the network together with its vocabulary. See [docs/sequences.md](../docs/sequences.md#text).

```
go run ./examples/sentiment
```

## Text generation

Trains a small transformer on characters and lets it write. Without arguments it learns from the source code of Go's standard library; pass a text file of your own with `-text`. See [docs/transformers.md](../docs/transformers.md).

```
go run ./examples/textgen
```

Training takes about a minute on a laptop. Ctrl-C stops it early and starts writing.

## Fine-tuning

Adapts a network that knows digits to pale images of another camera with only 60 examples, using LoRA, and compares it with a new network. See [docs/finetuning.md](../docs/finetuning.md).

```
go run ./examples/finetune
```

## Photos

Teaches a pretrained ResNet-18 to tell your own classes of photos apart. It needs a folder with one subfolder per class and the [weights](https://huggingface.co/timm/resnet18.tv_in1k) (`model.safetensors`, 47 MB). See [docs/finetuning.md](../docs/finetuning.md).

```
go run ./examples/photos -weights model.safetensors -data pets unknown.jpg
```

## Pretrained

Says what is on your photos, with a network that others have trained. It downloads the network once, 14 MB by default. See [docs/pretrained.md](../docs/pretrained.md).

```
go run ./examples/pretrained cat.jpg
```

## Server

Answers predictions over HTTP, rejects strange inputs, takes corrections and warns if the inputs change. Ctrl-C ends it after the open requests. See [docs/production.md](../docs/production.md) and [docs/operation.md](../docs/operation.md).

```
go run ./examples/server
```

## Embedded

One program that contains a trained network of 54 KB. It also runs on ARM boards or as WebAssembly. See [docs/small-devices.md](../docs/small-devices.md).

```
go run ./examples/embedded
```

## Custom layer

Shows how to write a layer of your own: a gated block that combines two dense layers with a parameter of its own. Gradients are computed automatically. See [docs/layers.md](../docs/layers.md).

```
go run ./examples/custom-layer
```

## Equation

Trains a network to solve a differential equation, u'' = -π² sin(πx) with u(0) = u(1) = 0. Its loss contains the second derivative of the network, computed with `Tape.Grad`. See [docs/grad.md](../docs/grad.md#derivatives-of-derivatives).

```
go run ./examples/equation
```

Expect a largest difference to the solution sin(πx) of less than 0.01 after two seconds.

## Fourier

Filters a noisy signal with the fast Fourier transform: first with a fixed filter, then with a gain for every frequency that it learns through `RFFT` and `IRFFT`. It finds the two tones of the signal by itself. See [docs/grad.md](../docs/grad.md#frequencies).

```
go run ./examples/fourier
```

## Volumes

Marks things in noisy scans, or tells in which direction something moves in a video. See [docs/volumes.md](../docs/volumes.md).

```
go run ./examples/volumes -what scans
go run ./examples/volumes -what videos
```

## Graphs

Tells which molecules react, to which group people in a network belong, and who probably knows whom. See [docs/graphs.md](../docs/graphs.md).

```
go run ./examples/graphs -what molecules
```

## Agents

Learns by reward to balance a pole, to swing up a pendulum, or to find the way out of a maze. See [docs/agents.md](../docs/agents.md).

```
go run ./examples/agents -world pendulum
```

## Language models

Talks with a language model, serves it over HTTP, or lets it sort texts without training. You need a file with a model. See [docs/language.md](../docs/language.md).

```
go run ./examples/language chat model.gguf
go run ./examples/language serve model.gguf
go run ./examples/language classify model.gguf reviews.csv
```

## Several computers

Trains one network on two or more computers, or in two terminals of one. See [docs/cluster.md](../docs/cluster.md).

```
export CLUSTER_SECRET=$(openssl rand -hex 16)
go run ./examples/cluster -lead :7070 -size 2
go run ./examples/cluster -join localhost:7070
```

## Processor or graphics card

Trains the same network on both and tells which one is faster. It belongs to the module for [graphics cards](../docs/gpu.md) and needs Go 1.27.

```
cd gpu
go run ./examples/compare -network resnet18
```

## Whisper

Writes down what is said in a WAV file with a pretrained Whisper model, in the language that it recognizes or translated into English. You need a folder with the model. See [docs/speech.md](../docs/speech.md#with-a-pretrained-model).

```
go run ./examples/whisper whisper-folder talk.wav
go run ./examples/whisper whisper-folder talk.wav translate
```

## Photos and words

Searches the photos of a folder with words, or sorts a photo into classes that are only named, with a pretrained CLIP model. You need a folder with the model. See [docs/vision.md](../docs/vision.md).

```
go run ./examples/photowords search clip-folder photos/ "a dog on the beach"
go run ./examples/photowords classify clip-folder photo.jpg "a cat" "a dog" "a bird"
```

## A language model on the graphics card

Lets a language model answer the same question on the processor and on the card and tells how long each one takes. It needs a GGUF file and also belongs to the module for [graphics cards](../docs/language.md#on-the-graphics-card).

```
cd gpu
go run ./examples/write model.gguf "What is the capital of France?"
```

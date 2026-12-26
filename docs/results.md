# Results

What can you expect from gopher-deep, and how do we know that it computes correctly? This page reports two kinds of evidence:

1. **[Accuracy on real data](#accuracy-on-real-data):** networks trained with gopher-deep on public data sets, measured on test data they have not seen, next to a simple method that needs no network.
2. **[Correctness](#correctness):** the same weights and inputs in gopher-deep and in the reference implementations, such as PyTorch, `transformers`, ONNX Runtime and Jinja2, compared value by value.

Speed is in [performance](performance.md) and [graphics cards](gpu.md).

## Setup

| | |
| --- | --- |
| Computer | Apple M4, 10 cores, 16 GB, macOS |
| Software | gopher-deep 1.27.0, Go 1.27; CIFAR-10 and the text encoder were measured with gopher-deep 1.4, as they take long, and not repeated since |
| Data | [gopher-deep-data](https://github.com/breskos/gopher-deep-data), with sources and licenses |
| Seeds | fixed; a repeated run gives the same numbers on the same machine and build |
| Settings | chosen once and not tuned on the test data |
| Code | [internal/usecases](../internal/usecases), one function per task |

## Accuracy on real data

| Task | Network | Test samples | gopher-deep | 95 % interval | Simple method | Worth it? |
| --- | --- | ---: | ---: | ---: | --- | --- |
| CIFAR-10, ten kinds of things on photos of 32×32 | ResNet, 272,474 parameters, from scratch | 10,000 | **90.1 %** right | 89.5 to 90.7 | 27.7 %, nearest mean image | yes |
| Ants or bees, 244 photos for training | ResNet-18 from ImageNet, last layer trained | 153 | **94.1 %** right | 89.2 to 96.9 | 45.8 %, most frequent class | yes |
| Movements from smartphone sensors | convolutions over time, 33,286 parameters | 2,947 | **93.3 %** right | 92.3 to 94.1 | 72.7 %, mean and strength of the signals | yes |
| Rented bikes, three hours ahead | GRU, 8,833 parameters | 91 days | off by **37.1** bikes | | off by 76.3, same hour one week before | yes |
| Positive or negative reviews | small network from scratch, 102,338 parameters | 593 | **84.5 %** right | 81.4 to 87.2 | 81.1 %, counting words | a little |
| The same reviews | `multilingual-e5-small` with LoRA of rank 8 | 593 | **93.9 %** right | 91.7 to 95.6 | 81.1 %, counting words | yes |
| Next character of fairy tales | transformer, 114,383 parameters | | 56.9 % right | | **60.9 %**, what follows the last 7 characters | **no** |
| Digits | `models.CNN`, 52,138 parameters | 2,000 | 100 % right | 99.8 to 100 | 73.0 %, nearest mean image | yes |
| Machine faults from vibration | convolutions over time, 31,364 parameters | 1,000 | 85.5 % right | 83.2 to 87.5 | 46.8 %, mean and strength of the signal | yes |
| Unusual machines, trained without any fault | `detect`, normal data only | 1,000 | 82.5 % of pairs in order | 80.0 to 84.7 | 80.6 %, strength of the signal | a little |

The first seven use real data, the last three generated data. The intervals are Wilson intervals: with this many test samples, the true accuracy lies within them with a probability of 95 %.

**Time.** Most networks train in 0.4 to 13 seconds on all cores, the ResNet-18 head in 1.8 seconds. CIFAR-10 takes an hour, LoRA on the reviews about three minutes. A prediction for one sample takes 8 to 385 µs on one core, and 22 ms for a photo of 224×224 with ResNet-18.

### How to read them

- **CIFAR-10 can be compared.** It is a well-known benchmark. The authors of the [paper on residual networks](https://arxiv.org/abs/1512.03385) report 91.25 % for a network of the same size, trained about five times as long.
- **Small test sets are uncertain.** 94.1 % of the photos are 144 of 153, and the interval spans almost eight points. The lead of the small text network over counting words is three points with an interval of six, so it may partly be luck.
- **Generated data is easy.** The digits and machine faults show that everything works, not how good a network will be on your data.
- **A network is not always the answer.** Half a million characters are not enough for a transformer, and counting is better. Try a simple method first; `evaluation` makes the comparison easy.

## Correctness

Accuracy shows that training works; it cannot show that every value is right. For that, gopher-deep was given the same weights and inputs as the reference implementations, and the results were compared.

| What | Reference | Compared | Result |
| --- | --- | --- | --- |
| Every layer and loss, forward and backward | PyTorch 2.8 in float64 | outputs and gradients of all layers, checked in as test data | within 2·10⁻⁶ of the largest value; runs in every `go test` |
| ResNet-18 with ImageNet weights | PyTorch | probabilities of four photos | no probability differs by more than 10⁻⁶, see [PyTorch](pytorch.md) |
| Text encoder `multilingual-e5-small` | `transformers` | tokens and vectors of 47 texts | the same tokens, vectors within 2.3·10⁻⁷ |
| CLIP `openai/clip-vit-base-patch32` | `transformers` | vectors of 39 texts and 43 photos | cosine 1.00000, the same best class for all 43 photos |
| Whisper `openai/whisper-base` | `transformers` | seven recordings in English, German and French | the same texts and translations, word for word |
| Qwen2.5 0.5B, OLMo 2 1B, Granite 3.3 2B, SmolLM3 3B | `transformers` in 32 bits with the same weights | prompts, tokens of 17 texts, the best next token at 2,343 positions, 28 greedy answers | all prompts and tokens the same; the best token the same at 2,295 positions and 23 answers word for word; the rest part where two tokens are nearly equal, see [language models](language.md#checked-with-published-models) |
| Chat templates of 23 published models | Jinja2 3.1.6, set up as `transformers` does | 322 conversations: system messages, many turns, tools, thoughts, special tokens in user texts, conversations a template refuses | all 322 the same, character for character, including the refusals |
| Gemma 3 1B and Phi-3-mini, published GGUF files | none; answers judged by hand | questions of fact, arithmetic, translation, two turns, instructions | sensible answers; an exact comparison of scores is planned for [1.29](../ROADMAP.md#next-versions) |
| Language model server | the `openai` package of Python | chat, streaming, tools, JSON schemas, embeddings | as expected for Qwen2.5, OLMo 2, Granite 3.3 and SmolLM3; OLMo 2 repeated a tool result instead of answering from it |
| Exported ONNX files | ONNX Runtime 1.19.2 | outputs of exported networks and single operators | the same results |

The templates compared are those of Gemma 2 and 3, Phi 3, 3.5 and 4, Llama 3.1 and 3.2, Qwen2.5, Qwen2.5-Coder and Qwen3, DeepSeek-R1 and V3, Mistral 7B and Small 3.1, SmolLM2 and SmolLM3, Granite 3.3, OLMo 2, Hermes 3, Falcon 3 and gpt-oss, and the templates inside the GGUF files of Gemma 3 and Phi-3-mini. The one of Phi-3-mini's GGUF file is older than the one on Hugging Face and leaves out system messages; gopher-deep does the same as Python with it.

[Open checks](../CHECKS.md) lists what has not been compared yet, and how to do it.

## Repeat them

```sh
git clone https://github.com/breskos/gopher-deep
git clone https://github.com/breskos/gopher-deep-data
(cd gopher-deep-data && ./fetch.sh photos && ./fetch.sh activity) # optional, 155 MB
cd gopher-deep
go run ./internal/cmd/usecases -data ../gopher-deep-data
```

It takes about two minutes and prints the table above. CIFAR-10 runs only when you name it: `./fetch.sh cifar10` (162 MB) and `go run ./internal/cmd/usecases -data ../gopher-deep-data images/cifar10`. The run with the text encoder needs a model of 470 MB; [fine-tuning](finetuning.md#accuracy-on-real-reviews) has its settings. On other processors, the results can differ in the last digits.

The comparisons with reference implementations are described where they belong: [PyTorch](pytorch.md), [language models](language.md#checked-with-published-models), and the "Done" table of [open checks](../CHECKS.md#done-and-how-to-repeat-it), which also tells how to repeat the comparison of chat templates.

## Not shown yet

- `ResNet34`, `ResNet50` and `MobileNet` with their published weights; the tests check their structure and the names of their weights.
- Scores of Gemma 3, Phi 3, Mistral and the models with experts next to `transformers`.

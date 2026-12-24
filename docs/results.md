# Results on real data

What can you expect from gopher-deep? These are measurements on data that the networks have not seen, compared with a simple method that needs no network. The settings were chosen once and not tuned. Data, sources and licenses are in [gopher-deep-data](https://github.com/breskos/gopher-deep-data).

| Task | Data | Test samples | gopher-deep | Simple method | Worth it? |
| --- | --- | ---: | ---: | --- | --- |
| Ants or bees, 244 photos for training | real | 153 | 94.1 % right | 45.8 %, most frequent class of the training data | yes |
| CIFAR-10, ten kinds of things on small photos | real | 10,000 | 90.1 % right | 27.7 %, most similar mean image | yes |
| Movements from smartphone sensors | real | 2,947 | 93.1 % right | 72.7 %, mean and strength of the signals | yes |
| Rented bikes, three hours ahead | real | 91 days | off by 37 bikes | off by 76, same hour one week before | yes |
| Positive or negative reviews | real | 593 | 84.5 % right | 81.1 %, counting words | a little |
| The same reviews, pretrained text encoder with LoRA | real | 593 | 93.9 % right | 81.1 %, counting words | yes |
| Next character of fairy tales | real | | 56.9 % right | **60.9 %**, counting what follows the last 7 characters | **no** |
| Digits | generated | 2,000 | 100 % right | 73.0 %, most similar mean image | yes |
| Machine faults from vibration | generated | 1,000 | 85.5 % right | 46.8 %, mean and strength of the signal | yes |
| Unusual machines, trained without any fault | generated | 1,000 | 82.5 % of pairs in the right order | 80.6 %, strength of the signal | a little |

The ants and bees come from a pretrained ResNet-18 of which only the last layer was trained, and the text encoder is `multilingual-e5-small`; see [fine-tuning](finetuning.md). All other networks were trained from scratch, in 1 to 30 seconds on an Apple M4, except for CIFAR-10, which took an hour.

## How to read them

- **The calculations are right.** With the same weights, ResNet-18 gives the same probabilities as PyTorch, up to one millionth, see the [comparison](pytorch.md).
- **CIFAR-10 can be compared.** It is a well-known benchmark. The authors of the [paper on residual networks](https://arxiv.org/abs/1512.03385) report 91.25 % for a network of the same size, 272,474 parameters, trained about five times as long.
- **Small tests are uncertain.** 94.1 % of the photos are 144 of 153. The true value can be anywhere between 89 % and 97 %. For the reviews it is 81 % to 87 %, so the lead of three points can partly be luck.
- **Generated data is easy.** The digits and machine faults show that everything works, not how good a network is on yours.
- **A network is not always the answer.** Half a million characters are not enough for a transformer, and counting is better. Try a simple method first.

## Not shown yet

- `ResNet34`, `ResNet50` and `MobileNet` with their public weights; the tests check their structure and names

## Repeat them

```
git clone https://github.com/breskos/gopher-deep
git clone https://github.com/breskos/gopher-deep-data
(cd gopher-deep-data && ./fetch.sh photos && ./fetch.sh activity) # optional, 155 MB
cd gopher-deep
go run ./internal/cmd/usecases -data ../gopher-deep-data
```

The run with the text encoder is not part of it, because the model has 470 MB; [fine-tuning](finetuning.md#accuracy-on-real-reviews) has the settings.

CIFAR-10 is left out unless you name it: `./fetch.sh cifar10` (162 MB) and `go run ./internal/cmd/usecases -data ../gopher-deep-data images/cifar10`.

It takes about two minutes and prints the scores next to the simple methods. All seeds are fixed. CIFAR-10 and the text encoder take long and were measured with 1.4; the others with 1.5. On other types of processors, the results can differ in the last digits. The code of every task is in [internal/usecases](../internal/usecases).

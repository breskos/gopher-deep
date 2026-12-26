# Fine-tuning

A network that has learned a similar task needs far less data for a new one. Load its weights and continue training.

## By name

```go
net, err := hub.Photos(ctx, "resnet18", hub.PhotoConfig{Labels: []string{"ant", "bee"}})
```

This downloads the weights, checks them and prepares the network for your classes; only the last layer learns. See [ready-made networks](pretrained.md) for the list. The next sections show the same by hand, for files of your own.

## Load weights

```go
net, err := nn.New(cfg) // the same layers, perhaps with a new last one
missing, err := persist.LoadPretrained("digits.safetensors", net, func(param string) string {
	if strings.HasPrefix(param, "10.") {
		return "" // the last layer is new
	}
	return param // the name in the file
})
```

`missing` lists the parameters that keep their random start values. Check it: a wrong name is not an error.

The file can come from any program that writes safetensors. `persist.Tensors(path)` lists names, types and shapes, so you can write the function that maps the names. float16 and bfloat16 values are converted to float32. Layers and shapes must be the same as in the other program.

## Classify photos with ResNet-18

The ImageNet weights of `models.ResNet18` have learned from 1.2 million photos to recognize shapes and surfaces. With its weights, a new last layer can learn your own classes. Download `model.safetensors` (47 MB, BSD 3-Clause license) from [timm/resnet18.tv_in1k](https://huggingface.co/timm/resnet18.tv_in1k).

```go
size := data.ImageSize{Width: 224, Height: 224, Crop: true}
set, labels, err := data.ImageFolder("pets", size) // one subfolder per class

net, err := nn.New(nn.Config{Input: size.Shape(), Layers: models.ResNet18(len(labels)), Labels: labels})
_, err = persist.LoadPretrained("model.safetensors", net, models.ResNet18Names(false)) // without the old last layer
err = net.Freeze()
err = net.Unfreeze(models.ResNet18Head)
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
	Epochs: 10, BatchSize: 8, LearningRate: 0.002,
	CacheFrozen: true, // compute the frozen layers only once per photo
})
```

For the 1,000 classes of ImageNet, use `ResNet18(1000)` and `ResNet18Names(true)`.

`ResNet34`, `ResNet50` and `MobileNet` are built to load the weights of torchvision, and all three also those of timm; their structure and names are tested, their outputs with published weights not yet. The names are mapped by `ResNet34Names`, `ResNet50Names` and `MobileNetNames`, and by `MobileNetTimmNames` for the weights of timm. `EfficientNet` with `EfficientNetNames` takes the timm weights of efficientnet_b0. `MobileNet` is the fastest, `EfficientNet` the most accurate of them.

Measured on an Apple M4, in a normal build and without [assembly](performance.md#kernels-for-each-processor):

| | Normal | Plain Go |
| --- | ---: | ---: |
| Predict one image, 1 core | 22 ms | 135 ms |
| Many predictions in parallel, per image | 16 ms | 44 ms |
| Train the last layer, per image | 25 ms | 51 ms |
| Train all layers, per image | 69 ms | 157 ms |

With `CacheFrozen`, only the first pass over the photos takes time: ten epochs with 244 photos took 6 seconds instead of about a minute, with exactly the same result. It works if the samples are the same in every epoch, so not together with random changes from `data.Apply`.

`data.InMemory` keeps 0.6 MB per image in memory and saves reading the files again.

### Accuracy on real photos

Ants or bees? Measured on 153 test photos of the [data set of a PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), which has 244 training photos. Always guessing the class that is more frequent in the training photos gives 45.8 %, the one more frequent in the test photos 54 %.

| Network | Training photos | Accuracy (mean) | Range |
| --- | ---: | ---: | --- |
| ResNet-18, last layer trained | 5 per class | 80 % | 68–88 % |
| | 10 per class | 85 % | 82–88 % |
| | 20 per class | 90 % | 88–91 % |
| | 50 per class | 93 % | 90–95 % |
| | all 244 | 94 % | 93–96 % |
| ResNet-18, all layers, 3 epochs | all 244 | 92 % | one run |
| New `models.ResNet(2, 1, 16)`, 64×64 pixels | all 244 | 74 % | 72–75 % |
| New `models.CNN(2)`, 64×64 pixels | all 244 | 71 % | 68–75 % |

Five seeds for the last layer, three for the new networks. With few photos, the result depends a lot on which ones you choose. ImageNet contains ants and bees, so other subjects can be harder.

The complete program is in [examples/photos](../examples/photos).

## Classify texts with a pretrained encoder

Text encoders such as BERT have learned from millions of texts what words mean. `persist.LoadTextEncoder` reads one from a folder of the Hugging Face hub with `config.json`, `model.safetensors` and `tokenizer.json`:

```go
words, err := data.ReadTokenizer("minilm/tokenizer.json")
net, err := persist.LoadTextEncoder("minilm", persist.TextEncoderConfig{
	Steps: 64, // tokens per text
	Head:  []nn.Layer{nn.Dense(2)}, Labels: []string{"bad", "good"},
})
train, err := words.Texts(texts, classes, 64)
history, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{Epochs: 3, BatchSize: 8, LearningRate: 0.00005})
```

Without `Head`, the network returns one row of values per text. Texts with a similar meaning have similar rows, so `explain.NewIndex` finds them.

It knows the architectures BERT, RoBERTa and XLM-RoBERTa. `data.ReadTokenizer` reads their vocabularies, also those of multilingual models. If you only want to compare texts and not train, [gopher-embed](https://github.com/breskos/gopher-embed) is the better choice.

Checked with `multilingual-e5-small` (118 million parameters): 47 German texts get the same tokens as in the original software, and their vectors differ by at most 0.00000023.

### Accuracy on real reviews

2,386 short reviews for training and 593 for testing, from [gopher-deep-data](https://github.com/breskos/gopher-deep-data), measured on an Apple M4:

| Method | Trained values | Right | Time |
| --- | ---: | ---: | ---: |
| Counting words (naive Bayes) | | 81.1 % | |
| Small network from scratch | 0.1 million | 84.5 % | 1 s |
| `multilingual-e5-small`, only a new last layer | 770 | 91.4 % | 27 s |
| `multilingual-e5-small`, LoRA with rank 8 | 667,410 | **93.9 %** | about 3 min |

If only the last layer learns, compute the encoder once and not in every epoch. That needs an encoder without dropout:

```go
net, err := persist.LoadTextEncoder("e5-small", persist.TextEncoderConfig{
	Steps: 48, Head: []nn.Layer{nn.Dense(2)}, Labels: []string{"negative", "positive"},
	Dropout: -1, // none
})
last := net.Layers()[len(net.Layers())-1].Name
err = net.Freeze()
err = net.Unfreeze(last)
history, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{
	Epochs: 30, BatchSize: 16, LearningRate: 0.01, CacheFrozen: true,
})
```

For LoRA, call `net.AddLoRA(8, rng)` and `net.Unfreeze(last)` instead of `Freeze`, and train two epochs with a learning rate of 0.0005, `WarmupSteps: 50` and `ClipNorm: 1`. One run each; with 593 test reviews, the true values can be two points higher or lower.

Models of the E5 family expect `query: ` in front of every text; read the description of your model.

Networks in the ONNX format can be fine-tuned too, see [ONNX](onnx.md#train-it-for-your-own-task).

## Choose what to train

| Method | Code | Use it when |
| --- | --- | --- |
| Everything | nothing to do; use a learning rate of about a tenth | You have a fair amount of data |
| Last layers only | `net.Freeze("0", "3")`, the layers with weights before the head | You have little data; training is faster |
| Different rates | `FitConfig.RateFor` | The new layers should learn faster than the old ones |
| LoRA | `net.AddLoRA(8, rng)` | You have little data and dense or attention layers |

Names select a layer (`"0"`, `"2.body"`) or a parameter (`"0.weight"`); `net.Params()` lists them. A frozen `BatchNorm` keeps its running averages. If the first layers are frozen, `FitConfig.CacheFrozen` makes training many times faster.

## LoRA

`AddLoRA` freezes the network and adds a small trained correction to every dense layer, also inside `Attention`:

```go
err := net.AddLoRA(4, rng)
err = net.Unfreeze("10") // only if the last layer is new
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{})
net.MergeLoRA()
err = persist.SaveNetwork("adapted.safetensors", net)
```

`MergeLoRA` adds the corrections to the weights. The result is an ordinary network without extra cost.

## When it helps

Fine-tuning helps if the old and the new data have something in common. A small CNN learned 2,000 generated digits and was then trained on 60 images with a different look. Accuracy on 1,000 test images, mean of three seeds:

| Method | Pale images | Inverted images |
| --- | ---: | ---: |
| Without further training | 20 % | 10 % |
| New network, 60 images | 56 % | 53 % |
| Fine-tuning, all layers | 90 % | 18 % |
| Fine-tuning, frozen convolutions | 86 % | 10 % |
| Fine-tuning, LoRA | 94 % | 10 % |

Inverted images hardly activate the learned filters, and fine-tuning is much worse than a new start. Invert such images before instead. Always compare with a new network.

The complete program is in [examples/finetune](../examples/finetune).

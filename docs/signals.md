# Signals and streams

Sensors and microphones never stop. This guide shows how to follow them value by value, how to turn sound into something a network understands, and how to notice that something is unusual.

## One step at a time

A network for sequences reads a window of steps. For a stream, computing the whole window again for every new value is a waste. A `Stepper` remembers what it needs of the earlier steps:

```go
s, err := net.NewStepper()
for values := range measurements {
	y, err := s.Step(values...)
}
```

The result is the same as that of `Predict` for all steps so far, except for rounding.

| Layer | What it remembers |
| --- | --- |
| `GRU`, `LSTM` | its state |
| `Conv1D` with `PastOnly` | the last inputs that its filters cover |
| `Attention` with `Causal` | all steps, so call `Reset` from time to time |
| `Dense`, activations, `LayerNorm`, `BatchNorm(OverSteps())`, `Normalize`, `Embedding`, `Dropout` | nothing |
| `LastStep`, `MeanSteps`, `MaxSteps` | the result for all steps so far |

Layers that look into the future cannot work this way; `NewStepper` names them.

`models.TCN` is made for streams. Its filters see only the past and leave larger and larger gaps, so a few layers cover a long time:

```go
net, err := nn.New(nn.Config{Input: []int{128, 6}, Layers: models.TCN(4, 32, 5)}) // sees 125 steps
```

`GRU` remembers without a fixed limit and is smaller. `TCN` trains faster and forgets reliably. Try both. Your own layers can use the same options: `nn.Conv1D(32, 3, nn.PastOnly(), nn.Dilation(4))`.

## Sound

Package `sound` reads WAV files and computes how strong every band of frequencies is, 100 times per second by default. Low frequencies get narrow bands and high ones wide bands, like in human hearing (mel scale).

```go
f, err := sound.NewFeatures(sound.Config{Rate: 8000, Step: 20 * time.Millisecond, Bands: 32})
set, labels, err := sound.Folder("words", f, time.Second) // one subfolder of WAV files per word
mean, deviation, err := data.Moments(set)

net, err := nn.New(nn.Config{
	Input: f.Shape(time.Second), Labels: labels,
	Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, models.TCN(len(labels), 32, 4)...),
})
varied := data.Apply(set, rng, sound.Delay(5), sound.Mask(8, 4))
history, err := nn.Fit(ctx, net, varied, nil, nn.FitConfig{Epochs: 20})
```

- Recordings with other rates are converted, several channels averaged. `Load`, `Save` and `Resample` do it for single files. For MP3 and other formats, convert the files first.
- `Delay` moves the word a little, and `Mask` hides moments and frequencies. Both help a lot with few recordings.
- `sound.AllFrequencies` as `Bands` keeps every frequency. That suits machines better than human hearing does.

To listen all the time, connect a stream of sound with a `Stepper`:

```go
stream := f.NewStream()
stepper, err := net.NewStepper()
err = stream.Write(samples, func(row []float32) error { // samples: whatever has arrived
	scores, err := stepper.Step(row...)
	// react to the scores
	return err
})
```

The program in [examples/words](../examples/words) trains and listens. It uses artificial words, or your recordings with `-data`.

**How good is it?** Artificial words are all recognized, which says little. As a check with real language, 24 computer voices spoke eight English words at four speeds. After 5 seconds of training, the network recognized 83 % of the same words from five other voices; guessing gives 13 %. Computer voices speak more clearly than people. For a real product, collect recordings of many people in the rooms where it will be used, also without any word.

For whole sentences instead of single words, see [write down speech](speech.md).

## Unusual signals

Faults are rare, and the next one is never like the last. Package `detect` therefore learns only from normal data: a small network squeezes every sample into a few numbers and draws it again. What it draws badly is unusual.

```go
windows, err := data.Windows(series, 24, 1) // the last 24 steps of all sensors
d, err := detect.Train(ctx, windows, detect.Config{})
err = d.Save("pump.safetensors")

stream, err := d.NewStream()
for values := range measurements {
	r, ok, err := stream.Step(values...)
	if ok && r.Unusual {
		// r.Score: 1 is the limit; r.Values has one score per sensor
	}
}
```

The limit comes from the last quarter of the data, which the network does not see in training. `Alarms` is the share of normal samples that may exceed it, 1 % by default. Expect more in practice, because the future is never quite like the past.

In a test with a simulated plant, every sensor always stayed within its usual range, so limits for single values would find nothing:

| What happens | Samples judged unusual |
| --- | ---: |
| Nothing | 1.5 % |
| The temperature is stuck | 100 % |
| The pressure falls when the temperature rises | 100 % |
| The temperature trembles | 100 % |
| The temperature changes at another speed | 100 % |

It is not always better than a simple rule. For the [machine faults](results.md) of gopher-deep-data, a detector that knows only healthy machines judges a faulty one as more unusual than a healthy one in 82.5 % of the cases. The mere strength of the vibration reaches 80.6 %. If you have examples of the faults, train a network to recognize them: it is much better.

- **Show it everything normal:** day and night, summer and winter, starting and stopping. What it has not seen is unusual.
- **Give it related sensors together.** It learns how they depend on each other.
- **Turn vibration and sound into frequencies first,** see above.
- For images, pass `models.Autoencoder` as `Config.Layers`.

## On small devices

All of this allocates little and needs one core. Measured on an Apple M4: 4 µs per step for the network that recognizes words, 3.6 µs per window for the frequencies, 1.5 µs per step for a detector of three sensors. How to measure your device: [small devices](small-devices.md#measure-your-device).

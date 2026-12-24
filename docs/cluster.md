# Several computers

Two or more computers can train one network together. Every one computes a part of each batch, they add up their results, and all take the same step. Package `cluster` connects them; it needs no other software.

One computer leads, the others join it:

```go
cfg := cluster.Config{Secret: os.Getenv("CLUSTER_SECRET")}

team, err := cluster.Lead(ctx, ":7070", 3, cfg)               // on one of three computers
team, err := cluster.Join(ctx, "192.168.1.10:7070", cfg)      // on the two others
```

After that, all run the same line, with the same network, data and settings:

```go
defer team.Close()
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Team: team})
```

In the end, all have the same weights. Save them on any of them. The [example](../examples/cluster) is a complete program that you can try with two terminals on one computer.

## Does it pay off?

After every step, each computer sends its gradients: 4 bytes per weight with two computers, up to 8 with many. The network cable has to be fast compared with the computing.

| Weights | Data per step, two computers | Time with 1 Gbit/s | With 10 Gbit/s |
| ---: | ---: | ---: | ---: |
| 100,000 | 0.4 MB | 3 ms | 0.3 ms |
| 1 million | 4 MB | 32 ms | 3 ms |
| 11.7 million, ResNet-18 | 47 MB | 370 ms | 37 ms |
| 100 million | 400 MB | 3.2 s | 0.3 s |

These times are calculated from the speed of the cable. Compare them with the time of a step on one computer, which `Progress` shows per epoch: a step that takes 1.5 seconds alone and 0.4 seconds to send is worth it, one that takes 20 ms is not.

- **Larger batches** need fewer steps and less traffic. `BatchSize` is the batch of all computers together, so with four computers, a batch four times as large gives each one the same work as before. The learning rate usually has to grow with it.
- **`Compress`** sends half as much, with 16 bits per value. In our tests, networks learned as well with it.
- **Wi-Fi** is rarely fast enough. Use a cable.
- **First use what you have:** all cores work [by themselves](performance.md#many-cores), and a [graphics card](gpu.md) can bring more than a second computer.

What we measured: two programs with two cores each, on one Apple M4, train a small ResNet in 8.1 instead of 13.3 seconds, 1.6 times as fast as one of them alone. For five different starts, both recognize 99.9 to 100 % of the test images. We have not measured computers with a cable between them yet, see [open checks](../CHECKS.md).

## Computers of different speed

The slowest one sets the pace. `Power` gives each the work it can do: a computer with `Power: 2` computes twice as many samples as one with 1. Mixed teams are fine, such as a Mac with a card and a Linux server without one; each sets its own `Device` and `Workers`.

## What must be the same

`Fit` compares the number of samples, the shape of the network and the settings before it starts, and names the first difference. It cannot see these:

- **The data** must be the same everywhere, in the same order. Every computer needs all of it, because every epoch divides it anew. Copy the files, or use a shared folder.
- **Functions** such as `Schedule` and `Loss` must do the same.

The weights at the start and the seed come from the computer that leads. Random changes to images from `data.Apply` may differ, and should: give every computer another seed for them.

## When something goes wrong

If one computer stops, all others end with an error instead of waiting forever: at once if its program ends, and after about a minute if its power or its cable is gone. Give the one that leads a checkpoint, connect again and continue after the last finished epoch, also with more or fewer computers:

```go
cfg := nn.FitConfig{Team: team, Checkpoint: persist.Checkpoint("training.ckpt")}
```

The others need no checkpoint; they receive its content. When `OnStep` or `OnEpoch` returns false on one computer, all stop together without an error.

## Security

All connections are encrypted with TLS 1.3, and only programs that know the secret get in. Everyone who knows it can read and change the training, so make it long and random (`openssl rand -hex 16`) and pass it in the environment, not in the code or on the command line.

The one that leads needs one open port. With three or more computers, some of the others also wait for one connection; if a firewall allows only certain ports, set `Listen`.

## Is the result the same as on one computer?

Up to the last digits, with the same batches. Three things differ:

- `BatchNorm` measures only the samples of its own computer. With few samples each, use `GroupNorm` or `LayerNorm`.
- `Dropout` leaves out other values.
- Losses that compare the samples of a batch with each other, such as `nn.Contrastive`, see only those on their own computer.

The same team with the same seed gives the same result again, bit for bit, if the computers are of the same kind.

## Training loops of your own

`nn.NewTrainer` takes a `Team`, too. Every computer calls `Step` with its own samples, and the step follows the mean of their gradients.

For everything else, `Team.Sum` adds up numbers over all computers, and `Team.Share` sends something from the one that leads to all others.

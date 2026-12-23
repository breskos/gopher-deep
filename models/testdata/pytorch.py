"""Writes pytorch.safetensors, the reference values of TestPyTorch.

Only needed to change the reference values; the tests do not need Python:

    pip install torch safetensors numpy packaging
    python models/testdata/pytorch.py

PyTorch computes in float64, so the references are more precise than the
float32 results that are compared with them.
"""

import os

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

torch.manual_seed(1)
out = {}


def put(name, x):
    out[name] = x.detach().to(torch.float32).contiguous().clone()


def rand(*shape):
    # Inputs and parameters are exact float32 values.
    return torch.randn(*shape, dtype=torch.float32).double()


def case(name, x, params, forward, buffers=None, tokens=False):
    """Stores the inputs, the output and the gradients of sum(output * c).

    params maps the names of gopher-deep to tensors and functions that bring
    values and gradients into its order.
    """
    params = {k: v if isinstance(v, tuple) else (v, lambda t: t) for k, v in params.items()}
    if not tokens:
        x = x.clone().requires_grad_()
    put(f"{name}/x", x)
    for k, (p, order) in params.items():
        put(f"{name}/param/{k}", order(p))
        p.requires_grad_()
    for k, b in (buffers or {}).items():
        put(f"{name}/param/{k}", b)
    y = forward(x)
    c = rand(*y.shape)
    (y * c).sum().backward()
    put(f"{name}/c", c)
    put(f"{name}/y", y)
    if not tokens:
        put(f"{name}/grad/x", x.grad)
    for k, (p, order) in params.items():
        put(f"{name}/grad/{k}", order(p.grad))
    for k, b in (buffers or {}).items():
        put(f"{name}/after/{k}", b)


def module(m):
    m = m.double()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(rand(*p.shape) * 0.5)
    return m


# Activations and dense layers.
for name, f in {"relu": F.relu, "gelu": F.gelu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}.items():
    m = module(nn.Linear(5, 4))
    case(name, rand(3, 5), {"0.weight": m.weight, "0.bias": m.bias}, lambda x: f(m(x)))

# Images.
conv = module(nn.Conv2d(3, 4, 3, padding=1))
case("conv", rand(2, 3, 7, 6), {"0.weight": conv.weight, "0.bias": conv.bias}, conv)
wide = module(nn.Conv2d(3, 4, 5, stride=2, padding=1, bias=False))
case("conv_stride", rand(2, 3, 11, 10), {"0.weight": wide.weight}, wide)
case("maxpool", rand(2, 3, 9, 8), {}, lambda x: F.max_pool2d(x, 3, 2, 1))
case("avgpool", rand(2, 3, 6, 8), {}, lambda x: F.avg_pool2d(x, 2))
case("globalavgpool", rand(2, 3, 5, 6), {}, lambda x: x.mean((2, 3)))

for training in (True, False):
    norm = module(nn.BatchNorm2d(3)).train(training)
    norm.running_mean.copy_(rand(3))
    norm.running_var.copy_(rand(3).abs() + 0.5)
    case(
        "batchnorm" if training else "batchnorm_predict",
        rand(4, 3, 5, 2) * 2 + 1,
        {"0.gain": norm.weight, "0.shift": norm.bias},
        norm,
        {"0.mean": norm.running_mean, "0.variance": norm.running_var},
    )

# Sequences.
for name, cls in {"gru": nn.GRU, "lstm": nn.LSTM}.items():
    m = module(cls(4, 5, batch_first=True))
    p = {"0.input_weight": m.weight_ih_l0, "0.state_weight": m.weight_hh_l0, "0.input_bias": m.bias_ih_l0, "0.state_bias": m.bias_hh_l0}
    case(name, rand(3, 6, 4), p, lambda x: m(x)[0])

conv1 = module(nn.Conv1d(4, 5, 3, stride=2, padding=1))
steps = lambda t: t.transpose(1, 2).flatten(1)  # gopher-deep stores a filter step by step
case(
    "conv1d",
    rand(2, 9, 4),
    {"0.weight": (conv1.weight, steps), "0.bias": conv1.bias},
    lambda x: conv1(x.transpose(1, 2)).transpose(1, 2),
)

table = module(nn.Embedding(7, 4))
places = rand(5, 4)
case(
    "embedding",
    torch.randint(0, 7, (3, 5)),
    {"0.weight": table.weight, "1.weight": places},
    lambda x: table(x) + places,
    tokens=True,
)

norm = module(nn.LayerNorm(6))
case("layernorm", rand(2, 3, 6) * 3 + 1, {"0.gain": norm.weight, "0.shift": norm.bias}, norm)

# A complete transformer block; its attention also covers the layer alone.
for causal in (False, True):
    width, length = 8, 5
    block = module(nn.TransformerEncoderLayer(width, 2, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True))
    a = block.self_attn
    mask = torch.triu(torch.ones(length, length, dtype=torch.bool), 1) if causal else None
    p = {
        "0.0.body.0.gain": block.norm1.weight,
        "0.0.body.0.shift": block.norm1.bias,
        "0.0.body.1.output.weight": a.out_proj.weight,
        "0.0.body.1.output.bias": a.out_proj.bias,
        "0.1.body.0.gain": block.norm2.weight,
        "0.1.body.0.shift": block.norm2.bias,
        "0.1.body.1.weight": block.linear1.weight,
        "0.1.body.1.bias": block.linear1.bias,
        "0.1.body.3.weight": block.linear2.weight,
        "0.1.body.3.bias": block.linear2.bias,
    }
    for i, k in enumerate(("query", "key", "value")):
        part = lambda t, i=i: t.chunk(3)[i]  # PyTorch keeps the three in one matrix
        p[f"0.0.body.1.{k}.weight"] = (a.in_proj_weight, part)
        p[f"0.0.body.1.{k}.bias"] = (a.in_proj_bias, part)
    case("transformer_causal" if causal else "transformer", rand(3, length, width), p, lambda x: block(x, src_mask=mask))

# Training: five steps of a small network on all samples.
x, start = rand(12, 4), [rand(6, 4), rand(6), rand(3, 6), rand(3)]
classes, values = torch.randint(0, 3, (12,)), rand(12, 3)
put("train/x", x)
put("train/classes", classes)
put("train/values", values)
names = ["0.weight", "0.bias", "2.weight", "2.bias"]
for name, p in zip(names, start):
    put(f"train/param/{name}", p)
for name, make in {
    "sgd": lambda p: torch.optim.SGD(p, 0.1),
    "momentum": lambda p: torch.optim.SGD(p, 0.1, momentum=0.9),
    "adam": lambda p: torch.optim.Adam(p, 0.01),
    "adamw": lambda p: torch.optim.AdamW(
        [{"params": p[::2], "weight_decay": 0.1}, {"params": p[1::2], "weight_decay": 0.0}], 0.01
    ),
    "clip": lambda p: torch.optim.SGD(p, 0.1),
    "mse": lambda p: torch.optim.SGD(p, 0.1),
}.items():
    p = [t.clone().requires_grad_() for t in start]
    opt = make(p)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        y = torch.tanh(x @ p[0].T + p[1]) @ p[2].T + p[3]
        loss = F.mse_loss(y, values) if name == "mse" else F.cross_entropy(y, classes)
        loss.backward()
        if name == "clip":
            nn.utils.clip_grad_norm_(p, 0.1)
        opt.step()
        losses.append(loss)
    put(f"train/{name}/loss", torch.stack(losses))
    for k, t in zip(names, p):
        put(f"train/{name}/{k}", t)

# Added later, so that the values above stay the same.
case("avgpool_stride", rand(2, 3, 7, 8), {}, lambda x: F.avg_pool2d(x, 3, 2, 1))
for name, f in {"silu": F.silu, "leakyrelu": lambda x: F.leaky_relu(x, 0.1)}.items():
    m = module(nn.Linear(5, 4))
    p = {"0.weight": m.weight, "0.bias": m.bias}
    case(name, rand(3, 5), p, lambda x: f(m(x)))
norm = module(nn.GroupNorm(2, 4))
case("groupnorm", rand(2, 4, 5, 3) * 2 + 1, {"0.gain": norm.weight, "0.shift": norm.bias}, norm)
grouped = module(nn.Conv2d(4, 6, 3, stride=2, padding=1, groups=2))
case("conv_groups", rand(2, 4, 7, 6), {"0.weight": grouped.weight, "0.bias": grouped.bias}, grouped)
large = module(nn.ConvTranspose2d(3, 4, 4, stride=2, padding=1))
case("convtranspose", rand(2, 3, 5, 4), {"0.weight": large.weight, "0.bias": large.bias}, large)
case("upsample", rand(2, 3, 3, 4), {}, lambda x: F.interpolate(x, scale_factor=2, mode="nearest"))
for name, cls in {"gru_both": nn.GRU, "lstm_both": nn.LSTM}.items():
    m = module(cls(4, 5, batch_first=True, bidirectional=True))
    p = {}
    for ours, theirs in (("0.", "_l0"), ("0.back.", "_l0_reverse")):
        for a, b in (("input_weight", "weight_ih"), ("state_weight", "weight_hh"), ("input_bias", "bias_ih"), ("state_bias", "bias_hh")):
            p[ours + a] = getattr(m, b + theirs)
    case(name, rand(3, 6, 4), p, lambda x: m(x)[0])

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pytorch.safetensors")
save_file(out, path, metadata={"torch": torch.__version__})
print(f"{len(out)} tensors, {os.path.getsize(path)} bytes")

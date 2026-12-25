"""Computes what TestPublished compares, with the transformers package of Python.

    pip install torch transformers jinja2
    go run ./internal/cmd/dequant model.gguf weights
    go test ./language -run Published -args -published model.gguf -dir out
    python3 language/testdata/reference.py weights out
    go test ./language -run Published -v -args -published model.gguf -dir out

It builds the model class of transformers for the architecture of the file and fills it with
the weights that dequant wrote, so both compute with the same numbers. The weights of the
linear layers are kept in float16 and computed in float32, so that a model of 3 billion
weights fits into 16 GB; that changes the scores by about 0.01. It also renders the chat
template of the file with Jinja, as transformers does, and divides the texts into tokens
with the tokenizers package, set up as the tokenizer.json of the model.
"""
import json
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

weights, out = sys.argv[1:3]
index = json.load(open(f"{weights}/index.json"))
values, shapes = index["values"], index["shapes"]
arch = values["general.architecture"]
run = json.load(open(f"{out}/go.json"))


def setting(key, other=None):
    return values.get(f"{arch}.{key}", other)


def tensor(name):
    return torch.from_numpy(np.memmap(f"{weights}/{name}.f32", dtype=np.float32, mode="c", shape=tuple(shapes[name])))


# The model.
common = dict(vocab_size=shapes["token_embd.weight"][0], hidden_size=setting("embedding_length"), intermediate_size=setting("feed_forward_length"),
              num_hidden_layers=setting("block_count"), num_attention_heads=setting("attention.head_count"),
              num_key_value_heads=setting("attention.head_count_kv"), rms_norm_eps=setting("attention.layer_norm_rms_epsilon"),
              rope_theta=setting("rope.freq_base", 10000.0), max_position_embeddings=setting("context_length"),
              tie_word_embeddings="output.weight" not in shapes, torch_dtype="float32")
import transformers as tf
if arch == "granite":
    config = tf.GraniteConfig(**common, embedding_multiplier=setting("embedding_scale"), residual_multiplier=setting("residual_scale"),
                              attention_multiplier=setting("attention.scale"), logits_scaling=setting("logit_scale"))
    kind = tf.GraniteForCausalLM
elif arch == "smollm3":
    config, kind = tf.SmolLM3Config(**common, no_rope_layer_interval=4), tf.SmolLM3ForCausalLM
elif arch == "olmo2":
    config, kind = tf.Olmo2Config(**common), tf.Olmo2ForCausalLM
elif arch in ("llama", "mistral"):
    config, kind = tf.LlamaConfig(**common), tf.LlamaForCausalLM
elif arch == "qwen2":
    config, kind = tf.Qwen2Config(**common), tf.Qwen2ForCausalLM
else:
    sys.exit(f"no reference for the architecture {arch}")
with torch.device("meta"):
    model = kind(config)


def unpermute(w, heads):
    # llama.cpp turns the rows of queries and keys with reshape(heads, 2, d/2).swapaxes(1, 2)
    return w.reshape(heads, w.shape[0] // heads // 2, 2, *w.shape[1:]).transpose(1, 2).reshape(w.shape)


permuted = arch in ("llama", "mistral", "granite", "smollm3")
names = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm",
         "ffn_norm": "post_attention_layernorm", "post_attention_norm": "post_attention_layernorm",
         "post_ffw_norm": "post_feedforward_layernorm", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}
state = {"model.embed_tokens.weight": tensor("token_embd.weight"), "model.norm.weight": tensor("output_norm.weight")}
state["lm_head.weight"] = tensor("output.weight") if "output.weight" in shapes else state["model.embed_tokens.weight"]
for name in shapes:
    if name.startswith("blk."):
        _, block, part, what = name.split(".")
        w = tensor(name)
        if permuted and part == "attn_q":
            w = unpermute(w, config.num_attention_heads)
        if permuted and part == "attn_k":
            w = unpermute(w, config.num_key_value_heads)
        state[f"model.layers.{block}.{names[part]}.{what}"] = w
for k in state:
    if k.endswith("proj.weight") or k == "lm_head.weight" and "output.weight" in shapes:
        state[k] = state[k].to(torch.float16)
torch.nn.Linear.forward = lambda self, x: F.linear(x, self.weight.float(), self.bias)
missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
if [m for m in missing if "rotary" not in m] or unexpected:
    sys.exit(f"weights missing {missing}, unexpected {unexpected}")
model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config)
if config.tie_word_embeddings:
    model.lm_head.weight = model.model.embed_tokens.weight
model.eval()

# The template.
environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
environment.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(jinja2.TemplateError(m))
environment.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
environment.filters["tojson"] = lambda x, indent=None, **k: json.dumps(x, indent=indent, ensure_ascii=False)
source = values["tokenizer.chat_template"].replace("{% generation %}", "").replace("{% endgeneration %}", "")
template = environment.from_string(source)
vocab = json.load(open(f"{weights}/tokenizer.json"))
token = lambda key: vocab["tokens"][values[key]] if key in values else ""
bos, eos = token("tokenizer.ggml.bos_token_id"), token("tokenizer.ggml.eos_token_id")

# The tokenizer.
ids = {s: i for i, s in enumerate(vocab["tokens"])}
merges = [tuple(m.split(" ", 1)) for m in vocab["merges"]]
llama3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
qwen = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
pre = values.get("tokenizer.ggml.pre")
if pre in ("llama3", "llama-v3", "llama-bpe", "falcon3", "dbrx", "smaug-bpe"):
    bpe, split = models.BPE(ids, merges, ignore_merges=True), [pre_tokenizers.Split(Regex(llama3), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
elif pre in ("qwen2", "deepseek-r1-qwen"):
    bpe, split = models.BPE(ids, merges), [pre_tokenizers.Split(Regex(qwen), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]
elif pre in ("refact", "smollm"):
    bpe, split = models.BPE(ids, merges), [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]
else:
    bpe, split = models.BPE(ids, merges), [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]
words = Tokenizer(bpe)
words.pre_tokenizer = pre_tokenizers.Sequence(split)

result = {"cases": {}, "texts": run["texts"], "tokens": [words.encode(t, add_special_tokens=False).ids for t in run["texts"]]}
with torch.no_grad():
    for name, case in run["cases"].items():
        prompt = template.render(messages=case["messages"], add_generation_prompt=True, bos_token=bos, eos_token=eos)
        x = torch.tensor([case["ids"]])
        logits = model(x).logits[0]
        greedy = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=40, do_sample=False,
                                eos_token_id=case["stop"] or None, pad_token_id=0)[0][x.shape[1]:].tolist()
        result["cases"][name] = {"prompt": prompt, "last": logits[-1].tolist(), "top": logits.argmax(-1).tolist(), "greedy": greedy}
        print(name, flush=True)
json.dump(result, open(f"{out}/ref.json", "w"))

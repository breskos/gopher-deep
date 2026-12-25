# Usage: python3 -I prepare.py DOWNLOADS WORK/t
# DOWNLOADS holds NAME.json (tokenizer_config.json) and, if the model has one, NAME.chat_template.jinja.
# Writes NAME.tpl and NAME.tok (bos/eos as text) from tokenizer_config.json files.
import json, sys, os
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
def text(x):
    if isinstance(x, dict): return x.get("content", "")
    return x or ""
for f in sorted(os.listdir(src)):
    if not f.endswith(".json"): continue
    n = f[:-5]
    cfg = json.load(open(os.path.join(src, f), encoding="utf-8"))
    t = cfg.get("chat_template")
    alt = os.path.join(src, n + ".chat_template.jinja")
    if os.path.exists(alt): t = open(alt, encoding="utf-8").read()
    if isinstance(t, list): t = next(x["template"] for x in t if x["name"] == "default")
    if not t: print("no template", n); continue
    open(os.path.join(dst, n + ".tpl"), "w", encoding="utf-8").write(t)
    json.dump({"bos_token": text(cfg.get("bos_token")), "eos_token": text(cfg.get("eos_token"))}, open(os.path.join(dst, n + ".tok"), "w"))
    print(n, len(t))

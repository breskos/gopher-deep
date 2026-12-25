# Usage: python3 -I reference.py WORK/t cases.json WORK/ref.json
# Renders chat templates as transformers does (ImmutableSandboxedEnvironment, trim_blocks,
# lstrip_blocks, loopcontrols, its tojson, raise_exception and strftime_now).
import json, sys, os, datetime
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.exceptions import TemplateError
import jinja2.ext
tpldir, cases, out = sys.argv[1], sys.argv[2], sys.argv[3]
def raise_exception(m): raise TemplateError(m)
def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
NOW = datetime.datetime(2026, 7, 4, 12, 0, 0)
def strftime_now(f): return NOW.strftime(f)
from jinja2 import nodes
class AssistantTracker(jinja2.ext.Extension):
    # as in transformers: {% generation %} only marks text, it writes it unchanged
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)
    def _render(self, caller):
        return caller()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[AssistantTracker, jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = strftime_now
cs = json.load(open(cases))
res = {}
for f in sorted(os.listdir(tpldir)):
    if not f.endswith(".tpl"): continue
    meta = json.load(open(os.path.join(tpldir, f[:-4] + ".tok")))
    src = open(os.path.join(tpldir, f), encoding="utf-8").read()
    t = env.from_string(src)
    for c in cs:
        v = dict(c); v.pop("name")
        v.update(meta)
        try:
            res[f + "/" + c["name"]] = {"ok": t.render(**v)}
        except Exception as e:
            res[f + "/" + c["name"]] = {"err": type(e).__name__ + ": " + str(e)}
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)

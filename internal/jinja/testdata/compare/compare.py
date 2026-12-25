# Usage: python3 -I compare.py WORK
# Sets WORK/ref.json (Python Jinja2) against WORK/go.json (TestCompare) and prints every difference.
import json, sys, difflib
r=json.load(open(sys.argv[1]+'/ref.json')); g=json.load(open(sys.argv[1]+'/go.json'))
bad=0
for k in sorted(r):
    a, b = r[k], g.get(k, {"err":"missing"})
    if ('ok' in a) != ('ok' in b): bad+=1; print("MODE", k, "| py:", str(a)[:150], "| go:", str(b)[:150]); continue
    if 'ok' in a and a['ok'] != b['ok']:
        bad+=1; print("DIFF", k)
        for l in list(difflib.unified_diff(a['ok'].splitlines(True), b['ok'].splitlines(True), 'py', 'go', n=1))[:20]: print("   ", repr(l))
print(len(r), "cases,", bad, "differ")
sys.exit(1 if bad else 0)

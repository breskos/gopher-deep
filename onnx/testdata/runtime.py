"""Runs exported models with ONNX Runtime and compares the outputs.

    pip install onnxruntime
    go test ./onnx -run Export -keep /tmp/models
    python onnx/testdata/runtime.py /tmp/models
"""
import glob
import json
import sys

import numpy as np
import onnxruntime as ort

failed = 0
for path in sorted(glob.glob(sys.argv[1] + "/*.onnx")):
    sample = json.load(open(path[:-4] + "json"))
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = session.get_inputs()[0]
    kind = np.int64 if "int64" in x.type else np.float32
    got = session.run(None, {x.name: np.array(sample["input"], dtype=kind).reshape(sample["shape"])})[0]
    want = np.array(sample["output"], dtype=np.float32).reshape(got.shape)
    worst = float(np.max(np.abs(got - want) / np.maximum(1, np.abs(want))))
    ok = worst < 2e-5
    failed += not ok
    print(f"{path.split('/')[-1]:20} {'ok' if ok else 'WRONG':6} difference {worst:.1e}")
sys.exit(failed > 0)

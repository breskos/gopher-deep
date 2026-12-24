"""Writes operators.json: small models with every operator that the reader knows,
and what ONNX Runtime computes with them.

    pip install onnx onnxruntime
    python onnx/testdata/operators.py
"""
import base64
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

rng = np.random.default_rng(1)
cases = []


def w(*shape):
    return rng.normal(size=shape).astype(np.float32) * 0.7


def i(*v):
    return np.array(v, dtype=np.int64)


def case(name, nodes, shape, constants=None, opset=17, free=True, kind=T.FLOAT, inputs=None, out="y", refused=""):
    """shape has no samples. constants are weights by name."""
    inputs = inputs or {"x": (shape, kind)}
    first = "N" if free else 1
    graph = h.make_graph(
        nodes, name,
        [h.make_tensor_value_info(n, k, [first, *s]) for n, (s, k) in inputs.items()],
        [h.make_tensor_value_info(out, T.UNDEFINED, None)],
        [v if isinstance(v, onnx.TensorProto) else nh.from_array(np.asarray(v), n) for n, v in (constants or {}).items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=8)
    for o in model.graph.output:
        o.type.Clear()
    # ONNX Runtime needs the type of the output.
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
        o = next(v for v in list(inferred.graph.value_info) + list(inferred.graph.output) if v.name == out)
        model.graph.output[0].type.tensor_type.elem_type = o.type.tensor_type.elem_type or T.FLOAT
    except StopIteration:
        model.graph.output[0].type.tensor_type.elem_type = T.FLOAT
    entry = {"name": name, "model": base64.b64encode(model.SerializeToString()).decode()}
    if refused:
        entry["refused"] = refused
        cases.append(entry)
        return
    n = 3 if free else 1
    feed, rows = {}, []
    for k, (s, t) in inputs.items():
        v = rng.integers(0, 5, size=(n, *s)) if t == T.INT64 else rng.normal(size=(n, *s)) * 1.5
        if t == T.BOOL:
            v = v > 0
        feed[k] = (v if v.dtype == bool else np.round(v, 4)).astype({T.FLOAT: np.float32, T.INT64: np.int64, T.BOOL: bool}[t])
        rows.append(feed[k].astype(np.float32).reshape(n, -1))
    y = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run([out], feed)[0]
    entry.update(input=[round(float(v), 7) for v in np.concatenate(rows, 1).ravel()], shape=list(y.shape),
                 output=[float(np.float32(v)) for v in y.astype(np.float32).ravel()], samples=n)
    cases.append(entry)


N = h.make_node

# Functions of single values.
for op in ["Relu", "Sigmoid", "Tanh", "Exp", "Abs", "Erf", "Neg", "HardSwish"]:
    case(op, [N(op, ["x"], ["y"])], [4, 3])
case("LogSqrt", [N("Abs", ["x"], ["a"]), N("Log", ["a"], ["b"]), N("Sqrt", ["a"], ["c"]), N("Add", ["b", "c"], ["y"])], [5])
case("Reciprocal", [N("Reciprocal", ["x"], ["y"])], [5])
case("LeakyRelu", [N("LeakyRelu", ["x"], ["y"], alpha=0.2)], [5])
case("HardSigmoid", [N("HardSigmoid", ["x"], ["y"], alpha=0.3, beta=0.4)], [5])
case("Clip", [N("Clip", ["x", "low", "high"], ["y"])], [6], {"low": np.float32(-0.5), "high": np.float32(1)})
case("Clip, only low", [N("Clip", ["x", "low"], ["y"])], [6], {"low": np.float32(0)})
case("Clip, only high", [N("Clip", ["x", "", "high"], ["y"])], [6], {"high": np.float32(0.3)})
case("Clip, old", [N("Clip", ["x"], ["y"], min=0.0, max=6.0)], [6], opset=9)
case("Gelu", [N("Gelu", ["x"], ["y"])], [6], opset=20)
case("Gelu, tanh", [N("Gelu", ["x"], ["y"], approximate="tanh")], [6], opset=20)
case("Softmax", [N("Softmax", ["x"], ["y"])], [3, 4])
case("Softmax, channels", [N("Softmax", ["x"], ["y"], axis=1)], [3, 2, 2])
case("Softmax, old", [N("Softmax", ["x"], ["y"])], [4], opset=11)
case("LogSoftmax", [N("LogSoftmax", ["x"], ["y"], axis=-1)], [3, 4])
case("Dropout", [N("Dropout", ["x"], ["a"]), N("Relu", ["a"], ["y"])], [3])

# Pairs of values and their shapes.
case("Add, row", [N("Add", ["x", "c"], ["y"])], [2, 3], {"c": w(3)})
case("Add, column", [N("Add", ["c", "x"], ["y"])], [2, 3], {"c": w(1, 2, 1)})
case("Add, grows", [N("Add", ["x", "c"], ["y"])], [1, 3], {"c": w(1, 4, 1)})
case("Sub, first constant", [N("Sub", ["c", "x"], ["y"])], [2, 3], {"c": w(3)})
case("Sub, twice", [N("Relu", ["x"], ["a"]), N("ReduceMean", ["x"], ["b"], axes=[1]), N("Sub", ["b", "a"], ["y"])], [2, 3])
case("Div", [N("Div", ["x", "c"], ["y"])], [2, 3], {"c": np.float32([2, 4, 5])})
case("Div, first constant", [N("Exp", ["x"], ["a"]), N("Div", ["c", "a"], ["y"])], [2, 3], {"c": w(2, 1)})
case("Mul, number", [N("Mul", ["c", "x"], ["a"]), N("Div", ["a", "d"], ["y"])], [2, 3], {"c": np.float32(3), "d": np.float32([4])})
case("Mul, one", [N("Mul", ["x", "c"], ["a"]), N("Add", ["a", "z"], ["b"]), N("Relu", ["b"], ["y"])], [3], {"c": np.float32(1), "z": np.float32(0)})
case("Pow", [N("Pow", ["x", "c"], ["y"])], [3], {"c": np.float32(2)})
case("Max Min Sum", [N("Max", ["x", "c", "d"], ["a"]), N("Min", ["a", "e"], ["b"]), N("Sum", ["a", "b", "x"], ["y"])], [2, 3],
     {"c": w(3), "d": w(2, 1), "e": np.float32(0.4)})
case("two results", [N("Tanh", ["x"], ["a"]), N("Sigmoid", ["x"], ["b"]), N("Mul", ["a", "b"], ["c"]), N("Div", ["c", "b"], ["y"])], [4])
case("comparisons", [
    N("Greater", ["x", "z"], ["a"]), N("Less", ["x", "c"], ["b"]), N("And", ["a", "b"], ["d"]), N("Or", ["a", "b"], ["e"]), N("Not", ["d"], ["f"]),
    N("GreaterOrEqual", ["x", "c"], ["g"]), N("LessOrEqual", ["x", "z"], ["k"]),
    *[N("Cast", [n], [n + "1"], to=T.FLOAT) for n in "defgk"], N("Concat", [n + "1" for n in "defgk"], ["y"], axis=1)],
    [4], {"z": np.float32(0), "c": w(4)})
case("Where", [N("Greater", ["x", "z"], ["a"]), N("Where", ["a", "x", "c"], ["y"])], [2, 3], {"z": np.float32(0), "c": w(3)})
case("Where, mask", [N("Where", ["m", "x", "inf"], ["a"]), N("Softmax", ["a"], ["y"])], [3, 3], {"m": np.tril(np.ones((3, 3), bool)), "inf": np.float32(-np.inf)})
case("IsNaN", [N("Softmax", ["x"], ["a"]), N("IsNaN", ["a"], ["b"]), N("Where", ["b", "z", "a"], ["y"])], [3, 3], {"z": np.float32(0)})

# The order of values.
case("Reshape", [N("Reshape", ["x", "s"], ["y"])], [2, 6], {"s": i(0, 3, -1)})
case("Reshape, open samples", [N("Reshape", ["x", "s"], ["y"])], [2, 6], {"s": i(-1, 4, 3)})
case("Reshape, one sample", [N("Reshape", ["x", "s"], ["y"])], [2, 6], {"s": i(1, -1)}, free=False)
case("Reshape, computed", [
    N("Shape", ["x"], ["s"]), N("Gather", ["s", "zero"], ["n"]), N("Unsqueeze", ["n", "axis"], ["n1"]), N("Concat", ["n1", "rest"], ["to"], axis=0),
    N("Reshape", ["x", "to"], ["y"])], [2, 6], {"zero": np.int64(0), "axis": i(0), "rest": i(-1)})
case("Reshape, mixed samples", [N("Reshape", ["x", "s"], ["y"])], [2, 6], {"s": i(4, -1)}, refused="samples")
case("Flatten", [N("Flatten", ["x"], ["a"]), N("Relu", ["a"], ["y"])], [2, 3, 2])
case("Squeeze Unsqueeze", [N("Unsqueeze", ["x", "a"], ["b"]), N("Tanh", ["b"], ["c"]), N("Squeeze", ["c", "d"], ["y"])], [1, 3], {"a": i(1, -1), "d": i(2)})
case("Squeeze, old", [N("Squeeze", ["x"], ["a"], axes=[1]), N("Unsqueeze", ["a"], ["y"], axes=[2])], [1, 3], opset=11)
case("Transpose", [N("Transpose", ["x"], ["y"], perm=[0, 3, 1, 2])], [2, 3, 4])
case("Transpose, samples move", [N("Transpose", ["x"], ["a"], perm=[1, 0, 2]), N("Mul", ["a", "c"], ["b"]), N("Transpose", ["b"], ["y"], perm=[1, 2, 0])],
     [2, 3], {"c": w(2, 1, 3)})
case("Slice", [N("Slice", ["x", "a", "b", "c"], ["y"])], [5, 4], {"a": i(1, -3), "b": i(9223372036854775807, -1), "c": i(1, 2)})
case("Slice, steps", [N("Slice", ["x", "a", "b", "c", "d"], ["y"])], [5, 4], {"a": i(-1, 0), "b": i(-9223372036854775807, 4), "c": i(1, -1), "d": i(-2, 2)})
case("Slice, all samples", [N("Slice", ["x", "a", "b"], ["y"])], [5], {"a": i(0, 1), "b": i(9223372036854775807, 3)})
case("Slice, samples", [N("Slice", ["x", "a", "b"], ["y"])], [5], {"a": i(0), "b": i(1)}, refused="samples")
case("Split", [N("Split", ["x", "s"], ["a", "b"], axis=1), N("Mul", ["b", "two"], ["c"]), N("Concat", ["c", "a"], ["y"], axis=-1)], [5], {"s": i(2, 3), "two": np.float32(2)})
case("Split, equal", [N("Split", ["x"], ["a", "b"], axis=-1), N("Sub", ["a", "b"], ["y"])], [2, 6])
case("Expand", [N("Expand", ["x", "s"], ["y"])], [1, 3], {"s": i(1, 4, 1)})
case("Expand, token", [
    N("Shape", ["x"], ["s"], start=0, end=1), N("Concat", ["s", "rest"], ["to"], axis=0), N("Expand", ["token", "to"], ["t"]),
    N("Concat", ["t", "x"], ["y"], axis=1)], [2, 3], {"rest": i(1, 3), "token": w(1, 1, 3)})
case("Gather, one", [N("Gather", ["x", "k"], ["y"], axis=1)], [3, 2], {"k": np.int64(-1)})
case("Gather, several", [N("Gather", ["x", "k"], ["y"], axis=2)], [3, 4], {"k": i(3, 0, 0)})
case("Gather, table", [N("Gather", ["t", "x"], ["y"])], [4], {"t": w(5, 3)}, kind=T.INT64)
case("Gather, one token", [N("Gather", ["t", "x"], ["y"])], [], {"t": w(5, 3)}, kind=T.INT64)
case("Gather, fixed table", [N("Gather", ["t", "x"], ["y"])], [4], {"t": np.eye(5, dtype=np.float32)}, kind=T.INT64)
case("Pad", [N("Pad", ["x", "p", "v"], ["y"])], [3, 2], {"p": i(0, 1, 0, 0, 0, 2), "v": np.float32(0.5)})
case("Pad, reflect", [N("Pad", ["x", "p"], ["y"], mode="reflect")], [4, 3], {"p": i(0, 1, 2, 0, 2, 0)})
case("Pad, edge", [N("Pad", ["x", "p"], ["y"], mode="edge")], [4], {"p": i(0, 1, 0, 2)})

# Values that are known before.
case("constants", [
    N("Constant", [], ["a"], value_ints=[2, 3]), N("Constant", [], ["f"], value_float=2.5), N("Constant", [], ["g"], value_floats=[1.0, 2.0, 3.0]),
    N("Constant", [], ["one"], value_int=1), N("Constant", [], ["t"], value=nh.from_array(w(2, 3))),
    N("ConstantOfShape", ["a"], ["c"], value=h.make_tensor("", T.FLOAT, [1], [0.5])), N("Range", ["zero", "six", "one"], ["r"]), N("Reshape", ["r", "a"], ["r1"]),
    N("Cast", ["r1"], ["r2"], to=T.FLOAT), N("Mul", ["c", "r2"], ["m"]), N("Add", ["m", "t"], ["n"]), N("Sin", ["n"], ["o"]), N("Div", ["o", "f"], ["p"]),
    N("Add", ["p", "g"], ["q"]), N("Transpose", ["q"], ["q1"]), N("Transpose", ["q1"], ["q2"]), N("Add", ["x", "q2"], ["y"])], [2, 3], {"zero": np.int64(0), "six": np.int64(6)})
case("mask of a decoder", [
    N("Shape", ["x"], ["s"]), N("Gather", ["s", "k1"], ["n"]), N("Range", ["k0", "n", "k1"], ["r"]), N("Unsqueeze", ["r", "a0"], ["row"]), N("Unsqueeze", ["r", "k1a"], ["col"]),
    N("Less", ["col", "row"], ["later"]), N("Where", ["later", "low", "zero"], ["m"]), N("Unsqueeze", ["m", "a0"], ["m1"]), N("Add", ["x", "m1"], ["z"]), N("Softmax", ["z"], ["y"])],
    [4, 4], {"k0": np.int64(0), "k1": np.int64(1), "a0": i(0), "k1a": i(1), "low": np.float32(-3.4028235e38), "zero": np.float32(0)})
case("Trilu", [N("Trilu", ["c"], ["a"], upper=0), N("Trilu", ["c", "one"], ["b"]), N("Mul", ["x", "a"], ["d"]), N("Add", ["d", "b"], ["y"])], [3, 3], {"c": w(3, 3), "one": np.int64(1)})
case("Size ReduceProd", [
    N("Size", ["c"], ["n"]), N("Shape", ["c"], ["s"]), N("ReduceProd", ["s"], ["p"], keepdims=0), N("Add", ["n", "p"], ["a"]), N("Cast", ["a"], ["b"], to=T.FLOAT), N("Mul", ["x", "b"], ["y"])],
    [3], {"c": w(2, 3)})

# Reductions.
for op in ["ReduceMean", "ReduceMax", "ReduceMin", "ReduceL2"]:
    case(op, [N(op, ["x"], ["y"], axes=[1, -1], keepdims=0)], [3, 2, 4])
    case(op + ", keep", [N(op, ["x"], ["y"], axes=[2])], [3, 2, 4])
case("ReduceSum", [N("ReduceSum", ["x", "a"], ["y"], keepdims=0)], [3, 4], {"a": i(1)})
case("ReduceSum, everything", [N("ReduceSum", ["x", "a"], ["y"], keepdims=0)], [3], {"a": i(1)})
case("ReduceMean, samples move", [N("Transpose", ["x"], ["a"], perm=[1, 0, 2]), N("ReduceMean", ["a"], ["y"], axes=[0], keepdims=0)], [3, 4])
case("ReduceMean, samples", [N("ReduceMean", ["x"], ["y"], axes=[0])], [3, 4], refused="samples")
case("GlobalAveragePool", [N("GlobalAveragePool", ["x"], ["a"]), N("Flatten", ["a"], ["y"])], [3, 4, 5])
case("GlobalMaxPool", [N("GlobalMaxPool", ["x"], ["y"])], [3, 4, 5])

# Layers with weights.
case("Dense", [N("MatMul", ["x", "w"], ["a"]), N("Add", ["b", "a"], ["y"])], [2, 4], {"w": w(4, 3), "b": w(3)})
case("MatMul", [N("MatMul", ["x", "w"], ["y"])], [4], {"w": w(4, 3)})
case("MatMul, first constant", [N("MatMul", ["w", "x"], ["y"])], [4, 2], {"w": w(3, 4)})
case("MatMul, two results", [N("Transpose", ["x"], ["a"], perm=[0, 1, 3, 2]), N("MatMul", ["x", "a"], ["y"])], [2, 3, 4])
case("MatMul, constants", [N("MatMul", ["v", "w"], ["c"]), N("Add", ["x", "c"], ["y"])], [2, 3], {"v": w(2, 4), "w": w(4, 3)})
case("MatMul, constant pictures", [N("MatMul", ["w", "x"], ["y"])], [2, 4, 2], {"w": w(1, 2, 3, 4)})
case("Gemm", [N("Gemm", ["x", "w", "b"], ["y"], transB=1, alpha=0.5, beta=2.0)], [4], {"w": w(3, 4), "b": w(3)})
case("Gemm, turned", [N("Gemm", ["x", "w"], ["y"])], [4], {"w": w(4, 3)})
case("Conv", [N("Conv", ["x", "w", "b"], ["y"], strides=[2, 2], pads=[1, 1, 1, 1])], [2, 7, 6], {"w": w(3, 2, 3, 3), "b": w(3)})
case("Conv, groups", [N("Conv", ["x", "w"], ["y"], group=4)], [4, 5, 5], {"w": w(4, 1, 3, 3)})
case("Conv, SAME_UPPER", [N("Conv", ["x", "w"], ["y"], auto_pad="SAME_UPPER", strides=[2, 2])], [2, 8, 7], {"w": w(3, 2, 3, 3)})
case("Conv, SAME_LOWER", [N("Conv", ["x", "w"], ["y"], auto_pad="SAME_LOWER")], [2, 6, 6], {"w": w(3, 2, 2, 2)})
case("Conv, VALID", [N("Conv", ["x", "w"], ["y"], auto_pad="VALID")], [2, 6, 6], {"w": w(3, 2, 1, 1)})
case("Conv, wide border", [N("Conv", ["x", "w"], ["y"], pads=[1, 0, 2, 3])], [2, 4, 4], {"w": w(1, 2, 2, 2)})
case("Conv, sequence", [N("Conv", ["x", "w", "b"], ["y"], pads=[2, 0])], [3, 6], {"w": w(4, 3, 3), "b": w(4)})
case("Conv, sequence with strides", [N("Conv", ["x", "w"], ["a"], pads=[1, 1], strides=[2]), N("Relu", ["a"], ["y"])], [3, 7], {"w": w(4, 3, 3)})
case("Conv, gaps", [N("Conv", ["x", "w"], ["y"], dilations=[2, 2])], [2, 7, 6], {"w": w(3, 2, 3, 3)})
case("Conv, not square", [N("Conv", ["x", "w"], ["y"])], [2, 7, 6], {"w": w(3, 2, 1, 3)})
case("ConvTranspose", [N("ConvTranspose", ["x", "w", "b"], ["y"], strides=[2, 2], pads=[1, 1, 1, 1])], [3, 3, 4], {"w": w(3, 2, 4, 4), "b": w(2)})
case("MaxPool", [N("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])], [2, 7, 6])
case("MaxPool, SAME", [N("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], auto_pad="SAME_UPPER")], [2, 8, 8])
case("MaxPool, ceil", [N("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)], [2, 8, 7])
case("MaxPool, sequence", [N("MaxPool", ["x"], ["y"], kernel_shape=[2], strides=[2])], [3, 7])
case("MaxPool, sequence with border", [N("MaxPool", ["x"], ["y"], kernel_shape=[3], strides=[1], pads=[1, 1])], [3, 5])
case("AveragePool", [N("AveragePool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])], [2, 6, 6])
case("AveragePool, border", [N("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])], [2, 7, 6])
case("AveragePool, counted border", [N("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], count_include_pad=1)], [2, 5, 6])
case("AveragePool, sequence", [N("AveragePool", ["x"], ["y"], kernel_shape=[3], strides=[3])], [2, 9])
case("Resize", [N("Resize", ["x", "", "s"], ["y"], mode="nearest", nearest_mode="floor", coordinate_transformation_mode="asymmetric")], [2, 3, 2], {"s": np.float32([1, 1, 2, 2])})
case("Resize, size", [N("Resize", ["x", "", "", "s"], ["y"], mode="nearest")], [2, 3, 2], {"s": i(1, 2, 9, 6)}, free=False)
case("Resize, linear", [N("Resize", ["x", "", "s"], ["y"], mode="linear")], [2, 3, 2], {"s": np.float32([1, 1, 2, 2])})
bn = {"g": w(3), "s": w(3), "m": w(3), "v": np.abs(w(3)) + 0.1}
case("BatchNormalization", [N("BatchNormalization", ["x", "g", "s", "m", "v"], ["y"], epsilon=1e-3)], [3, 4, 2], bn)
case("BatchNormalization, row", [N("BatchNormalization", ["x", "g", "s", "m", "v"], ["y"])], [3], bn)
case("InstanceNormalization", [N("InstanceNormalization", ["x", "g", "s"], ["y"])], [3, 4, 2], {"g": w(3), "s": w(3)})
case("InstanceNormalization, epsilon", [N("InstanceNormalization", ["x", "g", "s"], ["y"], epsilon=1e-2)], [3, 4, 2], {"g": w(3), "s": w(3)})
case("GroupNormalization", [N("GroupNormalization", ["x", "g", "s"], ["y"], num_groups=2)], [4, 3, 2], {"g": w(4), "s": w(4)}, opset=21)
case("LayerNormalization", [N("LayerNormalization", ["x", "g", "s"], ["y"])], [2, 4], {"g": w(4), "s": w(4)})
case("LayerNormalization, epsilon", [N("LayerNormalization", ["x", "g"], ["y"], epsilon=1e-12)], [2, 4], {"g": w(4)})
case("LayerNormalization, image", [N("LayerNormalization", ["x", "g", "s"], ["y"], axis=1)], [2, 3, 4], {"g": w(2, 3, 4), "s": w(2, 3, 4)})

for op, gates in [("GRU", 3), ("LSTM", 4)]:
    more = {"linear_before_reset": 1} if op == "GRU" else {}
    for direction, d in [("forward", 1), ("reverse", 1), ("bidirectional", 2)]:
        weights = {"w": w(d, gates * 4, 3), "r": w(d, gates * 4, 4), "b": w(d, 2 * gates * 4)}
        turn = N("Transpose", ["x"], ["t"], perm=[1, 0, 2])
        case(f"{op}, {direction}", [turn, N(op, ["t", "w", "r", "b"], ["a"], hidden_size=4, direction=direction, **more), N("Transpose", ["a"], ["b1"], perm=[2, 0, 1, 3]),
                                    N("Reshape", ["b1", "s"], ["y"])], [5, 3], {**weights, "s": i(0, 0, -1)})
        case(f"{op}, {direction}, last state", [turn, N(op, ["t", "w", "r"], ["", "a"], hidden_size=4, direction=direction, **more), N("Transpose", ["a"], ["y"], perm=[1, 0, 2])],
             [5, 3], {k: weights[k] for k in "wr"})
# The start of a state as PyTorch writes it: zeros for every sample.
start = [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("Shape", ["x"], ["s"]), N("Gather", ["s", "k0"], ["n"]), N("Unsqueeze", ["n", "a0"], ["n1"]),
         N("Concat", ["one", "n1", "four"], ["to"], axis=0), N("ConstantOfShape", ["to"], ["h0"])]
more = {"k0": np.int64(0), "a0": i(0), "one": i(1), "four": i(4)}
case("LSTM, start", start + [N("LSTM", ["t", "w", "r", "b", "", "h0", "h0"], ["a", "", ""], hidden_size=4), N("Squeeze", ["a", "one"], ["c"]), N("Transpose", ["c"], ["y"], perm=[1, 0, 2])],
     [5, 3], {**more, "w": w(1, 16, 3), "r": w(1, 16, 4), "b": w(1, 32)})
case("LSTM, own start", [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("LSTM", ["t", "w", "r", "", "", "h0", "h0"], ["y"], hidden_size=4)],
     [5, 3], {"h0": w(1, 1, 4), "w": w(1, 16, 3), "r": w(1, 16, 4)}, free=False, refused="start")
case("GRU, other formula", [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("GRU", ["t", "w", "r"], ["y"], hidden_size=4)], [5, 3], {"w": w(1, 12, 3), "r": w(1, 12, 4)}, refused="linear_before_reset")

# Parts of real networks, with the operators that PyTorch writes.
case("residual block", [
    N("Conv", ["x", "w1"], ["a"], pads=[1, 1, 1, 1]), N("BatchNormalization", ["a", "g", "s", "m", "v"], ["b"]), N("Relu", ["b"], ["c"]),
    N("Conv", ["c", "w2"], ["d"], pads=[1, 1, 1, 1]), N("Add", ["d", "c"], ["e"]), N("Relu", ["e"], ["f"]), N("GlobalAveragePool", ["f"], ["k"]), N("Flatten", ["k"], ["l"]),
    N("Gemm", ["l", "w3", "b3"], ["z"], transB=1), N("Softmax", ["z"], ["y"])],
    [2, 6, 6], {**bn, "w1": w(3, 2, 3, 3), "w2": w(3, 3, 3, 3), "w3": w(4, 3), "b3": w(4)})
case("squeeze and excite", [
    N("GlobalAveragePool", ["x"], ["a"]), N("Conv", ["a", "w1", "b1"], ["b"]), N("Relu", ["b"], ["c"]), N("Conv", ["c", "w2", "b2"], ["d"]), N("HardSigmoid", ["d"], ["e"], alpha=1 / 6),
    N("Mul", ["e", "x"], ["y"])], [4, 3, 3], {"w1": w(2, 4, 1, 1), "b1": w(2), "w2": w(4, 2, 1, 1), "b2": w(4)})


def attention(prefix, x, out, heads, size, mask):
    p = prefix
    c = {p + "s1": i(0, -1, heads, size // heads), p + "s2": i(0, -1, size), p + "root": np.float32((size // heads) ** 0.5)}
    nodes = []
    for k in "qkv":
        c[p + k + "w"], c[p + k + "b"] = w(size, size), w(size)
        nodes += [N("MatMul", [x, p + k + "w"], [p + k + "1"]), N("Add", [p + k + "b", p + k + "1"], [p + k + "2"]), N("Reshape", [p + k + "2", p + "s1"], [p + k + "3"]),
                  N("Transpose", [p + k + "3"], [p + k], perm=[0, 2, 3, 1] if k == "k" else [0, 2, 1, 3])]
    nodes += [N("MatMul", [p + "q", p + "k"], [p + "a"]), N("Div", [p + "a", p + "root"], [p + "b"]), N("Add", [p + "b", mask], [p + "c"]), N("Softmax", [p + "c"], [p + "d"], axis=-1),
              N("MatMul", [p + "d", p + "v"], [p + "e"]), N("Transpose", [p + "e"], [p + "f"], perm=[0, 2, 1, 3]), N("Reshape", [p + "f", p + "s2"], [p + "g"]),
              N("MatMul", [p + "g", p + "ow"], [p + "h"]), N("Add", [p + "h", p + "ob"], [out])]
    c[p + "ow"], c[p + "ob"] = w(size, size), w(size)
    return nodes, c


a1, c1 = attention("a", "e2", "a1", 2, 8, "mask")
case("text encoder", [
    N("Gather", ["words", "ids"], ["e"]), N("Shape", ["ids"], ["s"]), N("Gather", ["s", "k1"], ["n"]), N("Unsqueeze", ["n", "a0"], ["n1"]),
    N("Slice", ["all", "a0", "n1", "a1x"], ["pos"]), N("Gather", ["places", "pos"], ["p"]), N("Add", ["e", "p"], ["e1"]),
    N("LayerNormalization", ["e1", "lg", "ls"], ["e2"], epsilon=1e-12), N("Unsqueeze", ["seen", "a12"], ["m1"]), N("Cast", ["m1"], ["m2"], to=T.FLOAT), N("Sub", ["one", "m2"], ["m3"]),
    N("Mul", ["m3", "low"], ["mask"]), *a1, N("Add", ["a1", "e2"], ["r1"]), N("LayerNormalization", ["r1", "lg", "ls"], ["r2"], epsilon=1e-12),
    N("MatMul", ["r2", "f1"], ["g1"]), N("Add", ["g1", "f1b"], ["g2"]), N("Div", ["g2", "root2"], ["g3"]), N("Erf", ["g3"], ["g4"]), N("Add", ["g4", "one"], ["g5"]),
    N("Mul", ["g2", "g5"], ["g6"]), N("Mul", ["g6", "half"], ["g7"]), N("MatMul", ["g7", "f2"], ["g8"]), N("Add", ["g8", "f2b"], ["g9"]), N("Add", ["g9", "r2"], ["o"]),
    N("Unsqueeze", ["seen", "a2"], ["q1"]), N("Cast", ["q1"], ["q2"], to=T.FLOAT), N("Mul", ["o", "q2"], ["q3"]), N("ReduceSum", ["q3", "a1x"], ["q4"], keepdims=0),
    N("ReduceSum", ["q2", "a1x"], ["q5"], keepdims=0), N("Clip", ["q5", "tiny"], ["q6"]), N("Div", ["q4", "q6"], ["q7"]), N("ReduceL2", ["q7"], ["q8"], axes=[1]), N("Div", ["q7", "q8"], ["y"])],
    None, {**c1, "words": w(5, 8), "places": w(9, 8), "all": np.arange(9, dtype=np.int64)[None], "k1": np.int64(1), "a0": i(0), "a1x": i(1), "a2": i(2), "a12": i(1, 2),
           "lg": w(8), "ls": w(8), "one": np.float32(1), "low": np.float32(-3.4028235e38), "f1": w(8, 16), "f1b": w(16), "f2": w(16, 8), "f2b": w(8), "root2": np.float32(2 ** 0.5),
           "half": np.float32(0.5), "tiny": np.float32(1e-9)},
    inputs={"ids": ([6], T.INT64), "seen": ([6], T.BOOL)})

# Networks that are refused, with a word of the message.
case("unknown operator", [N("NonZero", ["x"], ["y"])], [2, 3], refused="NonZero")
case("Softmax over samples", [N("Softmax", ["x"], ["y"], axis=0)], [3], refused="samples")
case("Floor", [N("Floor", ["x"], ["y"])], [3], refused="Floor")
case("rounding", [N("Cast", ["x"], ["a"], to=T.INT64), N("Cast", ["a"], ["y"], to=T.FLOAT)], [3], refused="rounded")

# Weights of other types, packed and as single values.
c = np.float32([0.5, -1.25, 3])
case("types", [
    N("Cast", ["half"], ["a"], to=T.FLOAT), N("Cast", ["double"], ["b"], to=T.FLOAT), N("Cast", ["i32"], ["d"], to=T.FLOAT), N("Cast", ["i8"], ["e"], to=T.FLOAT),
    N("Cast", ["u8"], ["f"], to=T.FLOAT), N("Sum", ["x", "a", "b", "d", "e", "f"], ["y"])], [3],
    {"half": c.astype(np.float16), "double": c.astype(np.float64), "i32": np.int32([1, -2, 3]), "i8": np.int8([4, -5, 6]), "u8": np.uint8([200, 1, 2])})
case("types, single values", [
    N("Cast", ["half"], ["a"], to=T.FLOAT), N("Cast", ["double"], ["b"], to=T.FLOAT), N("Cast", ["i32"], ["d"], to=T.FLOAT), N("Cast", ["i64"], ["e"], to=T.FLOAT),
    N("Cast", ["brain"], ["g"], to=T.FLOAT), N("Sum", ["x", "a", "b", "d", "e", "f", "g"], ["y"])], [3],
    {"half": h.make_tensor("half", T.FLOAT16, [3], c.astype(np.float16)), "double": h.make_tensor("double", T.DOUBLE, [3], c.astype(np.float64)),
     "i32": h.make_tensor("i32", T.INT32, [3], [1, -2, 3]), "i64": h.make_tensor("i64", T.INT64, [3], [4, -5, 6]), "f": h.make_tensor("f", T.FLOAT, [3], c),
     "brain": h.make_tensor("brain", T.BFLOAT16, [3], c)})
case("casts", [
    N("Cast", ["x"], ["a"], to=T.BOOL), N("Cast", ["a"], ["b"], to=T.INT64), N("Cast", ["b"], ["d"], to=T.BOOL), N("Cast", ["d"], ["e"], to=T.BOOL), N("Cast", ["e"], ["f"], to=T.FLOAT),
    N("Cast", ["c"], ["g"], to=T.INT64), N("Cast", ["g"], ["k"], to=T.FLOAT), N("Cast", ["c"], ["l"], to=T.BOOL), N("Cast", ["l"], ["m"], to=T.FLOAT), N("Sum", ["f", "k", "m"], ["y"])],
    [3], {"c": np.float32([2.7, 0, -1.6])})
case("functions of constants", [
    N("Neg", ["c"], ["a"]), N("Clip", ["a", "low", "high"], ["b"]), N("HardSwish", ["c"], ["d"]), N("Relu", ["b"], ["e"]), N("Sigmoid", ["d"], ["f"]), N("Sign", ["c"], ["g"]),
    N("Floor", ["c"], ["k"]), N("Pow", ["c", "two"], ["l"]), N("Max", ["l", "k"], ["m"]), N("Min", ["l", "g"], ["n"]), N("ReduceMax", ["m"], ["o"]), N("ReduceMean", ["n"], ["p"], axes=[0]),
    N("ReduceSum", ["l"], ["q"], keepdims=0), N("Sum", ["x", "e", "f", "m", "n", "o", "p", "q"], ["y"])], [3], {"c": c, "low": np.float32(-1), "high": np.float32(1), "two": np.float32(2)})
case("Where, constants", [N("Greater", ["c", "zero"], ["a"]), N("Where", ["a", "c", "d"], ["b"]), N("Mul", ["x", "b"], ["y"])], [2, 3], {"c": c, "d": w(2, 1), "zero": np.float32(0)})
case("Where, numbers", [N("Greater", ["x", "zero"], ["a"]), N("Where", ["a", "one", "zero"], ["y"])], [2, 3], {"one": np.float32(1), "zero": np.float32(0)})
case("Upsample", [N("Upsample", ["x", "s"], ["y"], mode="nearest")], [2, 3, 2], {"s": np.float32([1, 1, 3, 3])}, opset=9)
case("Resize, other factors", [N("Resize", ["x", "", "s"], ["y"], mode="nearest")], [2, 3, 2], {"s": np.float32([1, 1, 2, 3])})
case("Resize, half", [N("Resize", ["x", "", "", "s"], ["y"], mode="nearest")], [2, 4, 4], {"s": i(1, 2, 2, 2)}, free=False)
case("Resize, other rounding", [N("Resize", ["x", "", "s"], ["y"], mode="nearest", coordinate_transformation_mode="align_corners")], [2, 4, 4], {"s": np.float32([1, 1, 2, 2])})
case("Slice, constants", [N("Slice", ["c", "a", "b"], ["d"]), N("Split", ["d"], ["e", "f"], axis=0), N("Add", ["x", "f"], ["g"]), N("Mul", ["g", "e"], ["y"])], [3], {"c": w(4, 3), "a": i(1), "b": i(3)})
case("Expand, both", [N("Expand", ["x", "s"], ["y"])], [2, 1], {"s": i(1, 1, 3)}, free=False)
case("Expand, constant picture", [
    N("Shape", ["x"], ["s"]), N("Expand", ["c", "s"], ["a"]), N("Add", ["x", "a"], ["b"]), N("Expand", ["d", "s"], ["e"]), N("Concat", ["b", "e"], ["y"], axis=2)], [2, 3], {"c": w(1, 1, 3), "d": w(3)})
case("Transpose, twice", [N("Transpose", ["x"], ["a"], perm=[0, 2, 3, 1]), N("Transpose", ["a"], ["b"], perm=[0, 3, 1, 2]), N("Transpose", ["b"], ["c"], perm=[0, 2, 1, 3]), N("Transpose", ["c"], ["d"], perm=[0, 3, 1, 2]), N("Relu", ["d"], ["y"])], [2, 3, 4])
case("Squeeze, everything", [N("Squeeze", ["c"], ["a"]), N("Mul", ["x", "a"], ["y"])], [3], {"c": w(1, 3, 1)})
case("Pad, some", [N("Pad", ["x", "p", "", "a"], ["y"])], [3, 2], {"p": i(1, 2), "a": i(-1)}, opset=18)
case("Gemm, one bias", [N("Gemm", ["x", "w", "b"], ["y"])], [4], {"w": w(4, 3), "b": w(1, 1)})
case("Gather, constants", [N("Gather", ["c", "k"], ["a"]), N("Add", ["x", "a"], ["y"])], [2, 3], {"c": w(4, 3), "k": i(3, -4)})
case("Gather, turned", [N("Transpose", ["x"], ["a"], perm=[1, 0, 2]), N("Gather", ["a", "k"], ["b"], axis=0), N("Transpose", ["b"], ["y"], perm=[1, 0, 2])], [4, 3], {"k": i(2, 0, 2)})
case("MatMul, turned pictures", [N("Transpose", ["x"], ["a"], perm=[1, 0, 2, 3]), N("MatMul", ["a", "c"], ["b"]), N("Transpose", ["b"], ["y"], perm=[1, 0, 2, 3])], [2, 3, 4], {"c": w(2, 1, 4, 5)})
case("mixed samples", [N("Transpose", ["x"], ["a"], perm=[1, 0]), N("Add", ["x", "a"], ["y"])], [3], refused="samples")
case("mixed samples, MatMul", [N("Transpose", ["x"], ["a"], perm=[1, 0, 2, 3]), N("MatMul", ["x", "a"], ["y"])], [3, 2, 2], refused="samples")
case("other values for every sample", [N("Add", ["x", "c"], ["y"])], [3], {"c": w(3, 3)}, refused="every sample")
case("whole numbers", [N("Div", ["x", "two"], ["a"]), N("Cast", ["a"], ["y"], to=T.FLOAT)], [3], {"two": np.int64(2)}, kind=T.INT64, refused="whole numbers")
case("many borders", [N("MaxPool", ["x"], ["y"], kernel_shape=[1, 2])], [2, 3, 4], refused="square")
case("sequence in groups", [N("Conv", ["x", "w"], ["y"], group=2)], [4, 6], {"w": w(2, 2, 3)})
case("activations", [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("LSTM", ["t", "w", "r"], ["y"], hidden_size=4, activations=["Sigmoid", "Relu", "Tanh"])], [5, 3], {"w": w(1, 16, 3), "r": w(1, 16, 4)}, refused="Relu")
case("inner state", [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("LSTM", ["t", "w", "r"], ["", "", "y"], hidden_size=4)], [5, 3], {"w": w(1, 16, 3), "r": w(1, 16, 4)}, refused="inner state")
case("clip of a state", [N("Transpose", ["x"], ["t"], perm=[1, 0, 2]), N("LSTM", ["t", "w", "r"], ["y"], hidden_size=4, clip=1.0)], [5, 3], {"w": w(1, 16, 3), "r": w(1, 16, 4)}, refused="settings")
case("MaxPool, positions", [N("MaxPool", ["x"], ["a", "b"], kernel_shape=[2, 2]), N("Cast", ["b"], ["y"], to=T.FLOAT)], [2, 4, 4], refused="positions")
case("BatchNormalization, training", [N("BatchNormalization", ["x", "g", "s", "m", "v"], ["y", "", ""], training_mode=1)], [3, 2, 2], {"g": w(3), "s": w(3), "m": w(3), "v": abs(w(3))}, refused="training mode")
case("sequence with gaps", [N("Conv", ["x", "w"], ["y"], dilations=[2], pads=[2, 2])], [2, 9], {"w": w(4, 2, 3)})
case("sequence, gaps and past", [N("Conv", ["x", "w", "b"], ["y"], dilations=[3], pads=[6, 0])], [2, 9], {"w": w(4, 2, 3), "b": w(4)})
case("sequence, gaps and other borders", [N("Conv", ["x", "w"], ["y"], dilations=[2], pads=[1, 3], strides=[2])], [2, 9], {"w": w(4, 2, 3)})

# Operators that consist of others.
for op, more in [("Elu", {"alpha": 0.7}), ("Selu", {}), ("Celu", {"alpha": 1.4}), ("Softplus", {}), ("Softsign", {}), ("ThresholdedRelu", {"alpha": 0.4})]:
    case(op, [N(op, ["x"], ["y"], **more)], [4, 3])
case("Mish", [N("Mish", ["x"], ["y"])], [6], opset=18)
case("PRelu", [N("PRelu", ["x", "s"], ["y"])], [3, 2, 2], {"s": np.abs(w(3, 1, 1))})
case("Mean", [N("Mean", ["x", "c", "x"], ["y"])], [2, 3], {"c": w(3)})
case("Xor", [N("Greater", ["x", "z"], ["a"]), N("Less", ["x", "o"], ["b"]), N("Xor", ["a", "b"], ["d"]), N("Cast", ["d"], ["y"], to=T.FLOAT)], [6], {"z": np.float32(0), "o": np.float32(0.5)})
for op in ["ReduceL1", "ReduceSumSquare", "ReduceLogSumExp"]:
    case(op, [N(op, ["x"], ["y"], axes=[1, -1], keepdims=0)], [3, 2, 4])
    case(op + ", keep", [N(op, ["x"], ["y"], axes=[2])], [3, 2, 4])
case("ReduceLogSum", [N("Exp", ["x"], ["a"]), N("ReduceLogSum", ["a"], ["y"], axes=[1])], [3, 2])
for op in ["ArgMax", "ArgMin"]:
    case(op, [N(op, ["x"], ["a"], axis=1, keepdims=0), N("Cast", ["a"], ["y"], to=T.FLOAT)], [5, 3])
    case(op + ", last", [N("Relu", ["x"], ["r"]), N(op, ["r"], ["a"], axis=-1, select_last_index=1), N("Cast", ["a"], ["y"], to=T.FLOAT)], [2, 6])
    case(op + ", first", [N("Relu", ["x"], ["r"]), N("Transpose", ["r"], ["t"], perm=[1, 0, 2]), N(op, ["t"], ["a"], axis=0), N("Cast", ["a"], ["b"], to=T.FLOAT), N("Transpose", ["b"], ["y"], perm=[1, 0, 2])], [6, 2])
for name, more in [("CumSum", {}), ("CumSum, exclusive", {"exclusive": 1}), ("CumSum, reverse", {"reverse": 1}), ("CumSum, both", {"exclusive": 1, "reverse": 1})]:
    case(name, [N("CumSum", ["x", "a"], ["y"], **more)], [4, 3], {"a": np.int64(1)})
case("Tile", [N("Tile", ["x", "r"], ["y"])], [2, 3], {"r": i(1, 3, 2)})
case("OneHot", [N("OneHot", ["x", "d", "v"], ["y"])], [4], {"d": np.int64(5), "v": np.float32([-0.5, 2])}, kind=T.INT64)
case("DepthToSpace", [N("DepthToSpace", ["x"], ["y"], blocksize=2)], [8, 2, 3])
case("DepthToSpace, CRD", [N("DepthToSpace", ["x"], ["y"], blocksize=2, mode="CRD")], [8, 2, 3])
case("SpaceToDepth", [N("SpaceToDepth", ["x"], ["y"], blocksize=2)], [2, 4, 6])
case("LpNormalization", [N("LpNormalization", ["x"], ["y"], axis=1)], [4, 3])
case("LpNormalization, 1", [N("LpNormalization", ["x"], ["y"], p=1)], [4, 3])
for name, equation, shape, other in [
        ("turned", "bij->bji", [2, 3], None), ("sum", "bijk->bj", [2, 3, 4], None), ("implicit", "acb", [2, 3], None), ("matrix", "bij,jk->bik", [2, 3], (3, 4)),
        ("attention", "bhqd,bhkd->bhqk", [2, 3, 4], "x"), ("last first", "bchw,cd->bdhw", [3, 2, 4], (3, 5)), ("outer", "bi,j->bji", [3], (4,)), ("row", "bij,bij->bi", [3, 4], "x"),
        ("other sum", "bij,jkl->bki", [2, 3], (3, 2, 4)), ("constant first", "kj,bij->bik", [2, 3], (4, 3)), ("other order", "bij,bkj->bki", [2, 3], "x")]:
    case("Einsum, " + name, [N("Einsum", ["x"] if other is None else ["x", "x"] if other == "x" else ["c", "x"] if name == "constant first" else ["x", "c"], ["y"], equation=equation)],
         shape, {} if other in (None, "x") else {"c": w(*other)})
case("Einsum, samples move", [N("Einsum", ["x", "x"], ["a"], equation="bij,bkj->ibk"), N("Transpose", ["a"], ["y"], perm=[1, 0, 2])], [2, 3])
case("Einsum, across samples", [N("Einsum", ["x"], ["y"], equation="bi->i")], [3], refused="across the samples")
case("Einsum, mixed samples", [N("Einsum", ["x", "x"], ["y"], equation="bi,cb->bic")], [3], refused="Einsum")
case("DequantizeLinear", [
    N("DequantizeLinear", ["w", "s", "z"], ["f"], axis=0), N("DequantizeLinear", ["b", "s1"], ["g"]), N("Conv", ["x", "f", "g"], ["y"])],
    [2, 4, 4], {"w": rng.integers(-127, 127, size=(3, 2, 3, 3)).astype(np.int8), "s": np.float32([0.01, 0.02, 0.005]), "z": np.int8([0, 3, -4]), "b": np.int32([100, -50, 7]), "s1": np.float32(0.01)})
case("QuantizeLinear", [N("QuantizeLinear", ["x", "s"], ["a"]), N("DequantizeLinear", ["a", "s"], ["y"])], [3], {"s": np.float32(0.1)})
case("QuantizeLinear, int8", [N("QuantizeLinear", ["x", "s", "z"], ["a"]), N("DequantizeLinear", ["a", "s", "z"], ["y"])], [3], {"s": np.float32(0.02), "z": np.int8(3)})
case("QuantizeLinear, Conv", [N("QuantizeLinear", ["x", "s", "z"], ["a"]), N("DequantizeLinear", ["a", "s", "z"], ["b"]),
                              N("DequantizeLinear", ["q", "ws"], ["w"], axis=0), N("Conv", ["b", "w"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                              N("QuantizeLinear", ["c", "s2", "z"], ["d"]), N("DequantizeLinear", ["d", "s2", "z"], ["y"])],
     [2, 4, 4], {"s": np.float32(0.03), "z": np.uint8(128), "q": rng.integers(-127, 128, (3, 2, 3, 3)).astype(np.int8),
                 "ws": np.array([0.01, 0.02, 0.015], np.float32), "s2": np.float32(0.05)})
case("QLinearMatMul", [N("QuantizeLinear", ["x", "s", "z"], ["a"]), N("QLinearMatMul", ["a", "s", "z", "q", "ws", "wz", "s2", "z"], ["b"]),
                       N("DequantizeLinear", ["b", "s2", "z"], ["y"])],
     [4], {"s": np.float32(0.03), "z": np.uint8(128), "q": rng.integers(0, 256, (4, 3)).astype(np.uint8), "ws": np.float32(0.01), "wz": np.uint8(120), "s2": np.float32(0.05)})
case("MatMulInteger", [N("DynamicQuantizeLinear", ["x"], ["a", "s", "z"]), N("MatMulInteger", ["a", "q", "z"], ["b"]), N("Cast", ["b"], ["c"], to=T.FLOAT),
                       N("Mul", ["s", "ws"], ["m"]), N("Mul", ["c", "m"], ["y"])],
     [4], {"q": rng.integers(-127, 128, (4, 3)).astype(np.int8), "ws": np.float32(0.01)})
case("TopK", [N("TopK", ["x", "k"], ["y", "i"])], [3, 5], {"k": i(2)})
case("TopK, smallest", [N("TopK", ["x", "k"], ["y", "i"], axis=1, largest=0)], [3, 5], {"k": i(2)})
for mode in ["linear", "cubic"]:
    for how in ["half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric"]:
        case(f"Resize, {mode}, {how}", [N("Resize", ["x", "", "s"], ["y"], mode=mode, coordinate_transformation_mode=how)], [2, 3, 4], {"s": np.float32([1, 1, 2.5, 3])})
    case(f"Resize, {mode}, smaller", [N("Resize", ["x", "", "", "s"], ["y"], mode=mode)], [2, 7, 6], {"s": i(1, 2, 3, 4)}, free=False)
for how in ["half_pixel", "align_corners", "asymmetric"]:
    for rounding in ["round_prefer_floor", "round_prefer_ceil", "floor", "ceil"]:
        case(f"Resize, {how}, {rounding}", [N("Resize", ["x", "", "s"], ["y"], coordinate_transformation_mode=how, nearest_mode=rounding)], [2, 3, 4], {"s": np.float32([1, 1, 2.5, 3])})
case("Conv, gaps and groups", [N("Conv", ["x", "w", "b"], ["y"], dilations=[2, 3], pads=[2, 3, 2, 3], group=4)], [4, 6, 8], {"w": w(4, 1, 3, 3), "b": w(4)})
case("Conv, wide", [N("Conv", ["x", "w"], ["y"], pads=[0, 3, 0, 3], strides=[2, 2])], [2, 6, 8], {"w": w(3, 2, 1, 7)})
case("Conv, high", [N("Conv", ["x", "w"], ["y"], pads=[1, 0, 2, 0])], [2, 6, 8], {"w": w(3, 2, 4, 1)})
case("Conv, other strides", [N("Conv", ["x", "w"], ["y"], strides=[1, 2])], [2, 6, 8], {"w": w(3, 2, 3, 3)}, refused="strides")
case("sequence, every channel", [N("Conv", ["x", "w", "b"], ["y"], group=4, pads=[2, 2], dilations=[2], strides=[2])], [4, 9], {"w": w(4, 1, 3), "b": w(4)})

folder = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(folder, "operators.json"), "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(c, separators=(",", ":")) for c in cases) + "\n]\n")
print(len(cases), "models")

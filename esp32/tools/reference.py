"""Laptop answers for the same inputs the ESP32 uses, then compare with an ESP32 log.
  python tools/reference.py serial.log
"""
import json, sys, os
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

HERE = os.path.dirname(os.path.abspath(__file__))


def fill(n, seed):
    x, o = (seed * 2654435761 + 1) & 0xFFFFFFFF, np.empty(n, np.uint8)
    for i in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        o[i] = x >> 24
    return o.view(np.int8)


def answers(model, inputs, resolver):
    it = Interpreter(f"{HERE}/../main/models/{model}.tflite", experimental_op_resolver_type=resolver); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in inputs:
        it.set_tensor(i["index"], x.reshape(i["shape"])); it.invoke()
        out.append(it.get_tensor(o["index"]).ravel().copy())
    return out


rows = [json.loads(l[l.index("ME:") + 3:]) for l in open(sys.argv[1], errors="ignore") if "ME:{" in l and l.rstrip().endswith("}")]
real = np.load(f"{HERE}/../real_inputs.npz") if os.path.exists(f"{HERE}/../real_inputs.npz") else {}
SIZE = {"kws": 490, "vww": 27648, "ic": 3072, "ad": 640}
for m in SIZE:
    for kind in ("noise", "real"):
        c = {r["input"]: np.array(bytearray.fromhex(r["output"]), np.uint8).view(np.int8) for r in rows if r["type"] == "check" and r["model"] == m and r.get("set", "noise") == kind}
        if not c:
            continue
        keys = sorted(c); got = [c[k] for k in keys]
        ref = answers(m, [fill(SIZE[m], k) if kind == "noise" else real[m][k] for k in keys], OpResolverType.BUILTIN_REF)
        same = sum(bool((a == b).all()) for a, b in zip(got, ref)); worst = max(int(abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(got, ref))
        line = f"{m} {kind}: identical to the laptop {same}/{len(c)}, largest difference {worst} of 255"
        if m != "ad":
            line += f", same top class {sum(int(a.argmax() == b.argmax()) for a, b in zip(got, ref))}/{len(c)}, different top classes seen {len({int(a.argmax()) for a in ref})}"
            if kind == "real":
                line += f", correct {sum(int(a.argmax() == real[m + '_y'][k]) for a, k in zip(got, keys))}/{len(c)}"
        print(line)

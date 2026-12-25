"""Check that a board's LiteRT predictions match the laptop's on the same photos (top-1, per model).
Usage on the board: python scripts/device_check.py data/device_check.npz models/mobilenetv2_fp32.tflite models/mobilenetv2_int8_cal.tflite
Needs only numpy + ai-edge-litert.
"""
import os
import sys

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def predict(model_path, x_uint8, threads=4):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    it = Interpreter(model_path=model_path, num_threads=threads)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for img in x_uint8:
        v = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        s, z = i["quantization"]
        if s:
            info = np.iinfo(i["dtype"])
            v = np.clip(np.round(v / s + z), info.min, info.max)
        it.set_tensor(i["index"], v.astype(i["dtype"]))
        it.invoke()
        out.append(int(it.get_tensor(o["index"]).argmax()))
    return np.array(out)


if __name__ == "__main__":
    d = np.load(sys.argv[1])
    for m in sys.argv[2:]:
        k = "pred__" + os.path.basename(m)
        p = predict(m, d["x"])
        print(f"{os.path.basename(m)}: board vs laptop top-1 match {int((p == d[k]).sum())}/{len(p)}" if k in d else f"{m}: no laptop predictions")

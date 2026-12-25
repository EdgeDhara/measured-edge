"""LiteRT (formerly TensorFlow Lite) backend, CPU with default XNNPACK delegate."""
import numpy as np

from .base import Backend


def _interpreter_class():
    """Try the current package first, then older ones."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter, "ai-edge-litert"
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter, "tflite-runtime"
    except ImportError:
        pass
    from tensorflow.lite import Interpreter  # noqa: E402
    return Interpreter, "tensorflow"


class LiteRTBackend(Backend):
    name = "litert"

    def load(self):
        Interpreter, self.pkg = _interpreter_class()
        self.itp = Interpreter(model_path=self.model_path, num_threads=int(self.threads))
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]

    def make_input(self, seed=0):
        rng = np.random.default_rng(seed)
        shape, dtype = self.inp["shape"], self.inp["dtype"]
        if np.issubdtype(dtype, np.floating):
            return rng.standard_normal(shape).astype(dtype)
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)

    def run(self, inputs):
        self.itp.set_tensor(self.inp["index"], inputs)
        self.itp.invoke()
        return self.itp.get_tensor(self.out["index"])

    def describe(self):
        return {
            "input_shape": [int(d) for d in self.inp["shape"]],
            "input_dtype": str(np.dtype(self.inp["dtype"])),
            "quantization": [float(x) for x in self.inp.get("quantization", (0.0, 0))],
            "interpreter_package": self.pkg,
        }

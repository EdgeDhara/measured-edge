"""ONNX Runtime backend (CPU)."""
import numpy as np

from .base import Backend

_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(uint8)": np.uint8,
    "tensor(int8)": np.int8,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


class OrtBackend(Backend):
    name = "onnxruntime"

    def load(self):
        import onnxruntime as ort

        self.ort = ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(self.threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        # Dynamic dimensions (None/strings) default to 1 unless an input_shape is given.
        shape = self.options.get("input_shape") or [
            d if isinstance(d, int) else 1 for d in self.inp.shape
        ]
        self.shape = [int(d) for d in shape]
        self.dtype = _DTYPES.get(self.inp.type, np.float32)

    def make_input(self, seed=0):
        rng = np.random.default_rng(seed)
        if np.issubdtype(self.dtype, np.floating):
            x = rng.standard_normal(self.shape).astype(self.dtype)
        else:
            info = np.iinfo(self.dtype)
            x = rng.integers(max(info.min, -128), min(info.max, 127), size=self.shape).astype(self.dtype)
        return {self.inp.name: x}

    def run(self, inputs):
        return self.sess.run(None, inputs)

    def describe(self):
        return {
            "input_name": self.inp.name,
            "input_shape": self.shape,
            "input_dtype": str(np.dtype(self.dtype)),
            "onnxruntime": self.ort.__version__,
        }

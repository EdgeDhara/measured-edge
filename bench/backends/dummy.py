"""Dummy backend: a NumPy matrix multiply. Used to smoke-test the harness on a new board."""
import numpy as np

from .base import Backend


class DummyBackend(Backend):
    name = "dummy"

    def load(self):
        self.size = int(self.options.get("matrix_size", 256))
        rng = np.random.default_rng(0)
        self.w = rng.standard_normal((self.size, self.size), dtype=np.float32)

    def make_input(self, seed=0):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((self.size, self.size), dtype=np.float32)

    def run(self, inputs):
        return inputs @ self.w

    def describe(self):
        return {"matrix_size": self.size, "numpy": np.__version__}

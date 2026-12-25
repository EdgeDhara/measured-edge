"""Backend registry. Each backend is imported lazily so missing runtimes don't break others."""
import importlib

_BACKENDS = {
    "dummy": "bench.backends.dummy:DummyBackend",
    "onnxruntime": "bench.backends.ort:OrtBackend",
    "litert": "bench.backends.litert:LiteRTBackend",
}


def get_backend(name):
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend '{name}'. Available: {sorted(_BACKENDS)}")
    module_name, cls_name = _BACKENDS[name].split(":")
    return getattr(importlib.import_module(module_name), cls_name)

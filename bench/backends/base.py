"""Backend interface. A backend loads a model once, then runs single inferences."""


class Backend:
    name = "base"

    def __init__(self, model_path, threads, options=None):
        self.model_path = model_path
        self.threads = threads
        self.options = options or {}

    def load(self):
        """Load the model and prepare the runtime. Not timed."""
        raise NotImplementedError

    def make_input(self, seed=0):
        """Return a fixed, seeded input matching the model's input. Not timed."""
        raise NotImplementedError

    def run(self, inputs):
        """Run exactly one inference. This call is timed."""
        raise NotImplementedError

    def describe(self):
        """Extra facts for the result file (input shape, dtype, runtime version...)."""
        return {}

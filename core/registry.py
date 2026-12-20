"""Generic registry used by the Factory pattern.

A class registers itself under a name with a decorator, and the rest of the code
creates instances from that name only (no `if name == ...` chains)."""


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._classes = {}

    def register(self, name):
        def decorator(cls):
            self._classes[name] = cls
            return cls
        return decorator

    def create(self, name, **params):
        try:
            cls = self._classes[name]
        except KeyError:
            raise ValueError(
                f"Unknown {self.kind} '{name}'. Available: {', '.join(self.names())}"
            ) from None
        return cls(**params)

    def names(self):
        return sorted(self._classes)


MODELS = Registry("model")
OPTIMIZERS = Registry("optimizer")

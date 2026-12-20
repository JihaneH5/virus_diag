"""Factory pattern: build optimizers and models from plain names / dictionaries.

    create_model("neural_network", hidden=16,
                 optimizer={"name": "adam", "lr": 0.01}, epochs=150)

Adding a new model or optimizer = writing the class with @MODELS.register(...) /
@OPTIMIZERS.register(...). Nothing else has to change."""
from core import logistic_regression, neural_network, optimizer  # noqa: F401  (registers classes)
from core.optimizer import Optimizer
from core.registry import MODELS, OPTIMIZERS


def create_optimizer(name, **params):
    return OPTIMIZERS.create(name, **params)


def create_model(name, optimizer=None, **params):
    """`optimizer` can be an Optimizer instance, a dict {"name": ..., **params}, or None."""
    if isinstance(optimizer, dict):
        spec = dict(optimizer)
        optimizer = create_optimizer(spec.pop("name"), **spec)
    elif optimizer is not None and not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be an Optimizer, a dict or None")
    return MODELS.create(name, optimizer=optimizer, **params)


def available_models():
    return MODELS.names()


def available_optimizers():
    return OPTIMIZERS.names()

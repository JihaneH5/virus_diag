"""Base class of every model (Strategy + Template Method patterns).

* Strategy        : every model exposes fit() / predict(), so Trainer, Evaluator
                    and ClinicalPredictor work with any of them.
* Template Method : fit() is the fixed mini-batch training loop. A subclass only
                    fills in the steps that differ: _init_params(), _parameters()
                    and _gradients()."""
import pickle
from abc import ABC, abstractmethod

import numpy as np


class BaseModel(ABC):
    """Contract: fit(X, y) trains, predict(X) returns probabilities in [0, 1]."""

    log_tag = "model"  # label used in the training log

    def __init__(self, optimizer, epochs, batch_size, seed):
        self.optimizer = optimizer
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.history = []

    # ---- Template Method: the algorithm skeleton, identical for all models ----
    def fit(self, X, y, verbose=False, **kwargs):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self._init_params(d, rng)
        self.history = []

        for epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                grads = self._gradients(X[idx], y[idx])
                self.optimizer.step(self._parameters(), grads)

            loss = binary_cross_entropy(y, self.predict(X))
            self.history.append(loss)
            if verbose and (epoch + 1) % 50 == 0:
                tag = f"[{self.log_tag}]"
                print(f"  {tag:<8} epoch {epoch + 1:4d}  loss={loss:.4f}")
        return self

    # ---- Steps that each model must provide ----
    @abstractmethod
    def _init_params(self, n_features, rng):
        """Create the model parameters."""

    @abstractmethod
    def _parameters(self):
        """Return the list of parameter arrays (updated in place by the optimizer)."""

    @abstractmethod
    def _gradients(self, X_batch, y_batch):
        """Return the gradients, in the same order as _parameters()."""

    @abstractmethod
    def predict(self, X):
        """Return the probability of being infected for each row of X."""

    # ---- Shared helpers ----
    def predict_class(self, X, threshold=0.5):
        return (self.predict(X) >= threshold).astype(int)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    y_prob = np.clip(y_prob, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))

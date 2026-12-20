"""Logistic regression written from scratch with numpy."""
import numpy as np

from core.model import BaseModel, sigmoid
from core.optimizer import SGD
from core.registry import MODELS


@MODELS.register("logistic_regression")
class LogisticRegression(BaseModel):
    log_tag = "logreg"

    def __init__(self, optimizer=None, epochs=200, batch_size=64, l2=1e-3, seed=0):
        super().__init__(optimizer or SGD(lr=0.1), epochs, batch_size, seed)
        self.l2 = l2
        self.w = None
        self.b = None

    def _init_params(self, n_features, rng):
        self.w = rng.normal(0, 0.01, n_features)
        self.b = np.zeros(1)

    def _parameters(self):
        return [self.w, self.b]

    def _gradients(self, Xb, yb):
        err = sigmoid(Xb @ self.w + self.b) - yb
        grad_w = Xb.T @ err / len(yb) + self.l2 * self.w
        grad_b = np.array([err.mean()])
        return [grad_w, grad_b]

    def predict(self, X):
        X = np.atleast_2d(X)
        return sigmoid(X @ self.w + self.b)

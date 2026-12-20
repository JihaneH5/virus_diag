"""Small neural network (1 hidden layer, ReLU) written from scratch with numpy."""
import numpy as np

from core.model import BaseModel, sigmoid
from core.optimizer import Adam
from core.registry import MODELS


@MODELS.register("neural_network")
class NeuralNetwork(BaseModel):
    log_tag = "nn"

    def __init__(self, hidden=16, optimizer=None, epochs=150, batch_size=64,
                 l2=1e-4, seed=0):
        super().__init__(optimizer or Adam(lr=0.01), epochs, batch_size, seed)
        self.hidden = hidden
        self.l2 = l2
        self.W1 = self.b1 = self.W2 = self.b2 = None

    def _init_params(self, n_features, rng):
        # Weights use their own generator (same seed) so the initialization does
        # not depend on how many random numbers the training loop has drawn.
        init_rng = np.random.default_rng(self.seed)
        self.W1 = init_rng.normal(0, np.sqrt(2.0 / n_features), (n_features, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = init_rng.normal(0, np.sqrt(2.0 / self.hidden), (self.hidden, 1))
        self.b2 = np.zeros(1)

    def _parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        out = sigmoid(a1 @ self.W2 + self.b2).ravel()
        return z1, a1, out

    def _gradients(self, Xb, yb):
        m = len(yb)
        z1, a1, out = self._forward(Xb)
        d_out = (out - yb).reshape(-1, 1) / m          # dL/dz2
        gW2 = a1.T @ d_out + self.l2 * self.W2
        gb2 = d_out.sum(axis=0)
        d_a1 = d_out @ self.W2.T
        d_z1 = d_a1 * (z1 > 0)
        gW1 = Xb.T @ d_z1 + self.l2 * self.W1
        gb1 = d_z1.sum(axis=0)
        return [gW1, gb1, gW2, gb2]

    def predict(self, X):
        X = np.atleast_2d(X)
        return self._forward(X)[2]

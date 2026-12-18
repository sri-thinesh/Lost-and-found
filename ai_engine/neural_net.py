"""Pure NumPy 5 -> 20 -> 1 Multi-Layer Perceptron built from scratch.

No PyTorch, TensorFlow, or scikit-learn. Exposes full layer-by-layer
activations, weights, gradients, and input sensitivities for inspection
and future neural network visualization.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class NeuralMatcher:
    """5-input -> 20-hidden (tanh) -> 1-output (sigmoid) neural network."""

    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 20,
        output_size: int = 1,
        threshold: float = 0.55,
        seed: int = 42,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.threshold = float(threshold)

        rng = np.random.default_rng(seed)
        # Xavier/Glorot initialization scaled for tanh & sigmoid
        self.W1 = rng.normal(
            0.0, np.sqrt(1.0 / input_size), size=(input_size, hidden_size)
        )
        self.b1 = np.zeros((1, hidden_size), dtype=float)
        self.W2 = rng.normal(
            0.0, np.sqrt(1.0 / hidden_size), size=(hidden_size, output_size)
        )
        self.b2 = np.zeros((1, output_size), dtype=float)

        # Adam optimizer state (persisted so staged curriculum training resumes cleanly)
        self.opt_step = 0
        self.m = {
            "W1": np.zeros_like(self.W1),
            "b1": np.zeros_like(self.b1),
            "W2": np.zeros_like(self.W2),
            "b2": np.zeros_like(self.b2),
        }
        self.v = {
            "W1": np.zeros_like(self.W1),
            "b1": np.zeros_like(self.b1),
            "W2": np.zeros_like(self.W2),
            "b2": np.zeros_like(self.b2),
        }

    def forward(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Run forward pass on X of shape (N, 5)."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        z1 = X_arr @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        p = _sigmoid(z2)
        cache = {"X": X_arr, "z1": z1, "a1": a1, "z2": z2, "p": p}
        return p, cache

    @staticmethod
    def compute_loss(y_true: np.ndarray, p_pred: np.ndarray) -> float:
        """Binary Cross-Entropy loss."""
        eps = 1e-12
        p_safe = np.clip(p_pred, eps, 1.0 - eps)
        loss = -np.mean(
            y_true * np.log(p_safe) + (1.0 - y_true) * np.log(1.0 - p_safe)
        )
        return float(loss)

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute loss, accuracy, precision, recall, F1 on (X, y)."""
        if len(X) == 0:
            return {
                "count": 0,
                "loss": 0.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
        thresh = self.threshold if threshold is None else float(threshold)
        y_col = np.asarray(y, dtype=float).reshape(-1, 1)
        p, _ = self.forward(X)
        loss = self.compute_loss(y_col, p)

        preds = (p >= thresh).astype(int)
        truth = (y_col >= 0.5).astype(int)

        tp = int(np.sum((preds == 1) & (truth == 1)))
        fp = int(np.sum((preds == 1) & (truth == 0)))
        fn = int(np.sum((preds == 0) & (truth == 1)))
        tn = int(np.sum((preds == 0) & (truth == 0)))

        total = len(y_col)
        accuracy = (tp + tn) / total
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "count": total,
            "loss": round(loss, 6),
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    def train_epochs(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 120,
        lr: float = 0.03,
        l2: float = 1e-3,
        optimizer: str = "adam",
    ) -> List[Dict[str, float]]:
        """Train network using pure NumPy backpropagation."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_col = np.asarray(y, dtype=float).reshape(-1, 1)
        n = float(len(X_arr))
        if n == 0:
            return []

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            p, cache = self.forward(X_arr)
            loss = self.compute_loss(y_col, p)

            # Backpropagation: dL/dz2 for BCE + sigmoid is cleanly (p - y) / n
            dz2 = (p - y_col) / n
            dW2 = cache["a1"].T @ dz2 + l2 * self.W2
            db2 = np.sum(dz2, axis=0, keepdims=True)

            da1 = dz2 @ self.W2.T
            dz1 = da1 * (1.0 - cache["a1"] ** 2)  # derivative of tanh
            dW1 = X_arr.T @ dz1 + l2 * self.W1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

            if optimizer == "adam":
                self.opt_step += 1
                t = self.opt_step
                for key, grad in grads.items():
                    self.m[key] = beta1 * self.m[key] + (1.0 - beta1) * grad
                    self.v[key] = beta2 * self.v[key] + (1.0 - beta2) * (grad ** 2)
                    m_hat = self.m[key] / (1.0 - beta1 ** t)
                    v_hat = self.v[key] / (1.0 - beta2 ** t)
                    param = getattr(self, key)
                    setattr(
                        self,
                        key,
                        param - lr * m_hat / (np.sqrt(v_hat) + eps),
                    )
            else:
                for key, grad in grads.items():
                    param = getattr(self, key)
                    setattr(self, key, param - lr * grad)

            if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
                acc = float(np.mean(((p >= self.threshold).astype(int) == y_col)))
                history.append(
                    {
                        "epoch": epoch,
                        "loss": round(loss, 6),
                        "accuracy": round(acc, 4),
                    }
                )

        return history

    def inspect_single(
        self,
        x_row: Sequence[float],
        feature_names: Sequence[str],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run forward pass for 1 pair and expose every neuron & sensitivity."""
        thresh = self.threshold if threshold is None else float(threshold)
        x_arr = np.asarray(x_row, dtype=float).reshape(1, self.input_size)
        p, cache = self.forward(x_arr)
        prob = float(p[0, 0])
        z1 = cache["z1"][0]
        a1 = cache["a1"][0]
        z2 = float(cache["z2"][0, 0])

        # Local input sensitivity dP / dx_i via chain rule
        dp_dz2 = prob * (1.0 - prob)
        dtanh = 1.0 - (a1 ** 2)
        dlogit_dx = (self.W1 @ (self.W2[:, 0] * dtanh))
        dp_dx = dp_dz2 * dlogit_dx

        input_neurons = [
            {
                "index": i,
                "name": feature_names[i] if i < len(feature_names) else f"Input {i+1}",
                "value": round(float(x_arr[0, i]), 4),
                "sensitivity_dP_dx": round(float(dp_dx[i]), 4),
                "logit_sensitivity": round(float(dlogit_dx[i]), 4),
            }
            for i in range(self.input_size)
        ]

        hidden_neurons = [
            {
                "index": j,
                "pre_activation": round(float(z1[j]), 4),
                "activation": round(float(a1[j]), 4),
                "bias": round(float(self.b1[0, j]), 4),
                "output_weight": round(float(self.W2[j, 0]), 4),
                "contribution_to_logit": round(float(a1[j] * self.W2[j, 0]), 4),
                "incoming_weights": [
                    round(float(self.W1[i, j]), 4) for i in range(self.input_size)
                ],
            }
            for j in range(self.hidden_size)
        ]

        return {
            "architecture": {
                "input_neurons": self.input_size,
                "hidden_neurons": self.hidden_size,
                "output_neurons": self.output_size,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
            },
            "input_neurons": input_neurons,
            "hidden_neurons": hidden_neurons,
            "output_neuron": {
                "bias": round(float(self.b2[0, 0]), 4),
                "logit": round(z2, 4),
                "probability": round(prob, 4),
                "likelihood_pct": round(prob * 100.0, 2),
                "threshold": round(thresh, 4),
                "notify": bool(prob >= thresh),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": {
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "output_size": self.output_size,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
            },
            "threshold": self.threshold,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "optimizer": {
                "name": "adam",
                "step": self.opt_step,
                "m": {k: v.tolist() for k, v in self.m.items()},
                "v": {k: v.tolist() for k, v in self.v.items()},
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeuralMatcher":
        arch = data.get("architecture", {})
        net = cls(
            input_size=int(arch.get("input_size", 5)),
            hidden_size=int(arch.get("hidden_size", 20)),
            output_size=int(arch.get("output_size", 1)),
            threshold=float(data.get("threshold", 0.55)),
        )
        net.W1 = np.asarray(data["W1"], dtype=float)
        net.b1 = np.asarray(data["b1"], dtype=float)
        net.W2 = np.asarray(data["W2"], dtype=float)
        net.b2 = np.asarray(data["b2"], dtype=float)
        opt = data.get("optimizer", {})
        net.opt_step = int(opt.get("step", 0))
        if "m" in opt and "v" in opt:
            for key in ("W1", "b1", "W2", "b2"):
                if key in opt["m"]:
                    net.m[key] = np.asarray(opt["m"][key], dtype=float)
                if key in opt["v"]:
                    net.v[key] = np.asarray(opt["v"][key], dtype=float)
        return net

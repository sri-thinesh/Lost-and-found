"""Pure NumPy pre-feature neural typo corrector (128 -> 64 -> K softmax).

Converts a noisy/misspelled token into deterministic character n-gram +
first-letter + length features and predicts the intended canonical word.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

INPUT_DIM = 128
NGRAM_BUCKETS = 96

TYPO_INPUT_GROUPS: List[Tuple[str, str, int, int]] = [
    ("N-Gram Hash 0–15", "0–15", 0, 16),
    ("N-Gram Hash 16–31", "16–31", 16, 32),
    ("N-Gram Hash 32–47", "32–47", 32, 48),
    ("N-Gram Hash 48–63", "48–63", 48, 64),
    ("N-Gram Hash 64–79", "64–79", 64, 80),
    ("N-Gram Hash 80–95", "80–95", 80, 96),
    ("First Letter (A–Z)", "96–121", 96, 122),
    ("Length & Ending", "122–127", 122, 128),
]

DEFAULT_TARGET_WORDS: List[str] = [
    # Items & parts
    "bottle", "flask", "thermos", "tumbler", "mug", "can",
    "phone", "smartphone", "mobile", "earbuds", "airpods", "earphones", "headphones",
    "wallet", "purse", "cardholder", "keys", "keychain", "badge", "card",
    "backpack", "bag", "satchel", "laptop", "macbook", "tablet",
    "ram", "memory", "ssd", "battery", "keyboard", "mouse", "motherboard",
    "cover", "case", "sleeve", "shell", "protector", "glass", "strap", "lid", "part",
    "charger", "adapter", "cable", "powerbank", "watch", "smartwatch",
    "glasses", "spectacles", "sunglasses", "umbrella", "calculator",
    "notebook", "book", "textbook", "jacket", "hoodie", "sweater",
    "lunchbox", "tiffin", "box", "pouch", "pendrive", "helmet", "pen",
    "tv", "speaker", "capacitor", "monitor", "tripod", "router", "guitar",
    # Colours
    "black", "white", "silver", "gray", "blue", "navy", "red", "crimson",
    "maroon", "green", "olive", "yellow", "gold", "orange", "pink",
    "purple", "violet", "brown", "beige", "transparent",
    # Locations & attributes
    "library", "cafeteria", "canteen", "laboratory", "auditorium", "gym",
    "hostel", "dorm", "parking", "gate", "classroom", "corridor",
    "office", "restroom", "washroom", "staircase", "courtyard", "garden",
    "university", "floor", "first", "second", "third",
    "water", "polarized", "stainless", "insulated", "wireless",
    "leather", "plastic", "cracked", "broken", "metal",
]


def _stable_bucket(token: str, buckets: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % buckets


def encode_word(word: str) -> np.ndarray:
    """Encode a word into a 128-dim deterministic character-feature vector."""
    w = word.lower().strip()
    vec = np.zeros(INPUT_DIM, dtype=float)
    if not w:
        return vec

    # Normalize -ise/-ize suffix before encoding so UK/US variants align cleanly
    if len(w) >= 5:
        for src, dst in (
            ("isation", "ization"),
            ("ising", "izing"),
            ("ised", "ized"),
            ("ise", "ize"),
        ):
            if w.endswith(src):
                w = w[: -len(src)] + dst
                break

    padded = f"^{w}$"
    # Unigrams
    for ch in w:
        vec[_stable_bucket(f"1:{ch}", NGRAM_BUCKETS)] += 0.6
    # Bigrams
    for i in range(len(padded) - 1):
        bg = padded[i : i + 2]
        weight = 1.4 if (i == 0 or i == len(padded) - 2) else 1.0
        vec[_stable_bucket(f"2:{bg}", NGRAM_BUCKETS)] += weight
    # Trigrams
    for i in range(len(padded) - 2):
        tg = padded[i : i + 3]
        vec[_stable_bucket(f"3:{tg}", NGRAM_BUCKETS)] += 1.2

    # First-letter one-hot (indices 96..121) — enforces user rule #1
    first_c = w[0]
    if "a" <= first_c <= "z":
        vec[NGRAM_BUCKETS + (ord(first_c) - ord("a"))] = 2.0

    # Length & ending cues (indices 122..127)
    vec[122] = min(1.0, len(w) / 14.0)
    last_c = w[-1]
    if "a" <= last_c <= "z":
        vec[123 + (ord(last_c) % 5)] = 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class TypoCorrectionNet:
    """Small pure-NumPy 128 -> 64 (tanh) -> K (softmax) neural typo corrector."""

    def __init__(
        self,
        target_words: Optional[Sequence[str]] = None,
        hidden_size: int = 64,
        confidence_threshold: float = 0.72,
        seed: int = 17,
    ) -> None:
        self.target_words: List[str] = list(target_words or DEFAULT_TARGET_WORDS)
        self.word_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.target_words)}
        self.input_size = INPUT_DIM
        self.hidden_size = hidden_size
        self.num_classes = len(self.target_words)
        self.confidence_threshold = float(confidence_threshold)

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / self.input_size), (self.input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size), dtype=float)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_size), (hidden_size, self.num_classes))
        self.b2 = np.zeros((1, self.num_classes), dtype=float)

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

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        z1 = X_arr @ self.W1 + self.b1
        a1 = np.tanh(z1)
        logits = a1 @ self.W2 + self.b2
        probs = _softmax(logits)
        return probs, {"X": X_arr, "a1": a1, "probs": probs}

    def train_batch(
        self,
        words: Sequence[str],
        targets: Sequence[str],
        epochs: int = 80,
        lr: float = 0.02,
        l2: float = 1e-4,
        batch_size: int = 128,
        seed: int = 42,
    ) -> List[Dict[str, float]]:
        X_list: List[np.ndarray] = []
        y_indices: List[int] = []
        for noisy, clean in zip(words, targets):
            idx = self.word_to_idx.get(clean.lower().strip())
            if idx is None:
                continue
            X_list.append(encode_word(noisy))
            y_indices.append(idx)

        if not X_list:
            return []

        X = np.vstack(X_list)
        y_idx = np.asarray(y_indices, dtype=int)
        n_samples = len(X)
        rng = np.random.default_rng(seed)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                Xb = X[batch_idx]
                yb = y_idx[batch_idx]
                m_b = float(len(Xb))

                probs, cache = self.forward(Xb)
                dz2 = probs.copy()
                dz2[np.arange(len(Xb)), yb] -= 1.0
                dz2 /= m_b

                dW2 = cache["a1"].T @ dz2 + l2 * self.W2
                db2 = np.sum(dz2, axis=0, keepdims=True)

                da1 = dz2 @ self.W2.T
                dz1 = da1 * (1.0 - cache["a1"] ** 2)
                dW1 = Xb.T @ dz1 + l2 * self.W1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
                self.opt_step += 1
                t = self.opt_step
                for key, grad in grads.items():
                    self.m[key] = beta1 * self.m[key] + (1.0 - beta1) * grad
                    self.v[key] = beta2 * self.v[key] + (1.0 - beta2) * (grad ** 2)
                    m_hat = self.m[key] / (1.0 - beta1 ** t)
                    v_hat = self.v[key] / (1.0 - beta2 ** t)
                    param = getattr(self, key)
                    setattr(self, key, param - lr * m_hat / (np.sqrt(v_hat) + eps))

            if epoch == 1 or epoch % max(1, epochs // 8) == 0 or epoch == epochs:
                probs_all, _ = self.forward(X)
                p_true = np.clip(probs_all[np.arange(n_samples), y_idx], 1e-12, 1.0)
                loss = float(-np.mean(np.log(p_true)))
                acc = float(np.mean(np.argmax(probs_all, axis=1) == y_idx))
                history.append({"epoch": epoch, "loss": round(loss, 5), "accuracy": round(acc, 4)})

        return history

    def evaluate(self, words: Sequence[str], targets: Sequence[str]) -> Dict[str, float]:
        X_list: List[np.ndarray] = []
        y_indices: List[int] = []
        for noisy, clean in zip(words, targets):
            idx = self.word_to_idx.get(clean.lower().strip())
            if idx is None:
                continue
            X_list.append(encode_word(noisy))
            y_indices.append(idx)
        if not X_list:
            return {"count": 0, "accuracy": 0.0, "loss": 0.0}
        X = np.vstack(X_list)
        y_idx = np.asarray(y_indices, dtype=int)
        probs, _ = self.forward(X)
        p_true = np.clip(probs[np.arange(len(X)), y_idx], 1e-12, 1.0)
        loss = float(-np.mean(np.log(p_true)))
        acc = float(np.mean(np.argmax(probs, axis=1) == y_idx))
        return {"count": len(X), "accuracy": round(acc, 4), "loss": round(loss, 5)}

    def predict_word(self, token: str) -> Tuple[str, float]:
        """Return (predicted_word, confidence) for a single word."""
        vec = encode_word(token).reshape(1, self.input_size)
        probs, _ = self.forward(vec)
        best_idx = int(np.argmax(probs[0]))
        return self.target_words[best_idx], float(probs[0, best_idx])

    def inspect_word(self, token: str, top_k: int = 5) -> Dict[str, Any]:
        """Run forward pass for 1 token and expose grouped 128->64->K telemetry."""
        raw_w = token.lower().strip()
        vec = encode_word(token).reshape(1, self.input_size)
        z1 = vec @ self.W1 + self.b1
        a1 = np.tanh(z1)
        logits = a1 @ self.W2 + self.b2
        probs = _softmax(logits)

        prob_vec = probs[0]
        logit_vec = logits[0]
        top_idx = int(np.argmax(prob_vec))
        top_word = self.target_words[top_idx]
        top_prob = float(prob_vec[top_idx])

        # Chain-rule sensitivity of P(top_word) w.r.t. each of the 128 input dims
        dtanh = 1.0 - (a1[0] ** 2)
        w2_centered = self.W2[:, top_idx] - (self.W2 @ prob_vec)
        dp_dx = top_prob * (self.W1 @ (w2_centered * dtanh))

        input_groups: List[Dict[str, Any]] = []
        for g_idx, (name, dim_range, start, end) in enumerate(TYPO_INPUT_GROUPS):
            sub_x = vec[0, start:end]
            l2_val = float(np.linalg.norm(sub_x))
            active_dims = int(np.sum(np.abs(sub_x) > 1e-9))
            energy_pct = float(np.sum(sub_x ** 2)) * 100.0
            if l2_val > 1e-12:
                unit_dir = sub_x / l2_val
                sens = float(np.dot(dp_dx[start:end], unit_dir))
            else:
                sens = float(np.mean(dp_dx[start:end]))

            if g_idx == 6:
                first_ch = raw_w[0] if raw_w else "?"
                reason = (
                    f"First letter '{first_ch}' active ({active_dims}/26 dims · "
                    f"energy {energy_pct:.1f}%)"
                )
            elif g_idx == 7:
                last_ch = raw_w[-1] if raw_w else "?"
                reason = (
                    f"len={len(raw_w)} (idx122={vec[0, 122]:.2f}), end='{last_ch}' · "
                    f"energy {energy_pct:.1f}%"
                )
            else:
                reason = f"{active_dims}/16 n-gram buckets active · energy {energy_pct:.1f}%"

            input_groups.append(
                {
                    "index": g_idx,
                    "name": name,
                    "dim_range": dim_range,
                    "value": round(l2_val, 4),
                    "active_dims": active_dims,
                    "energy_pct": round(energy_pct, 1),
                    "sensitivity_dP_dx": round(sens, 4),
                    "reason": reason,
                }
            )

        hidden_neurons = [
            {
                "index": j,
                "pre_activation": round(float(z1[0, j]), 4),
                "activation": round(float(a1[0, j]), 4),
                "bias": round(float(self.b1[0, j]), 4),
                "output_weight": round(float(self.W2[j, top_idx]), 4),
                "contribution_to_logit": round(float(a1[0, j] * self.W2[j, top_idx]), 4),
                "incoming_group_weights": [
                    round(float(np.mean(self.W1[s:e, j])), 4)
                    for _, _, s, e in TYPO_INPUT_GROUPS
                ],
            }
            for j in range(self.hidden_size)
        ]

        sorted_indices = np.argsort(-prob_vec)[: max(1, top_k)]
        top_predictions = [
            {
                "index": int(k),
                "word": self.target_words[int(k)],
                "bias": round(float(self.b2[0, int(k)]), 4),
                "logit": round(float(logit_vec[int(k)]), 4),
                "probability": round(float(prob_vec[int(k)]), 4),
                "confidence_pct": round(float(prob_vec[int(k)]) * 100.0, 2),
            }
            for k in sorted_indices
        ]

        return {
            "architecture": {
                "input_neurons": self.input_size,
                "input_groups": len(TYPO_INPUT_GROUPS),
                "hidden_neurons": self.hidden_size,
                "output_classes": self.num_classes,
                "hidden_activation": "tanh",
                "output_activation": "softmax",
            },
            "token": token,
            "input_groups": input_groups,
            "hidden_neurons": hidden_neurons,
            "output_neuron": {
                "target_word": top_word,
                "target_index": top_idx,
                "bias": round(float(self.b2[0, top_idx]), 4),
                "logit": round(float(logit_vec[top_idx]), 4),
                "probability": round(top_prob, 4),
                "likelihood_pct": round(top_prob * 100.0, 2),
                "threshold": round(max(0.75, self.confidence_threshold), 4),
                "num_classes": self.num_classes,
            },
            "top_predictions": top_predictions,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "architecture": {
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "num_classes": self.num_classes,
                "hidden_activation": "tanh",
                "output_activation": "softmax",
            },
            "confidence_threshold": self.confidence_threshold,
            "target_words": self.target_words,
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
    def from_dict(cls, data: Dict[str, Any]) -> "TypoCorrectionNet":
        arch = data.get("architecture", {})
        net = cls(
            target_words=data["target_words"],
            hidden_size=int(arch.get("hidden_size", 64)),
            confidence_threshold=float(data.get("confidence_threshold", 0.72)),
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

    @classmethod
    def load_default(cls, path: Optional[Path] = None) -> Optional["TypoCorrectionNet"]:
        model_path = path or (Path(__file__).resolve().parent.parent / "trained_typo_model.json")
        if not model_path.exists():
            return None
        with model_path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

"""Pure NumPy pre-feature neural gibberish & nonsense detector (80 -> 32 -> 1).

Trained from scratch on natural English/campus words vs random gibberish,
keyboard mashes, and 1-2 character fragments so identical gibberish like
'sfdi sdifaisdf iganoir' cannot trick exact-match similarity.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

NGRAM_DIM = 64
STRUCT_DIM = 16
INPUT_DIM = NGRAM_DIM + STRUCT_DIM

_VOWELS = set("aeiouy")
_RARE_LETTERS = set("qxzjk")
_LEFT_HAND_KEYS = set("qwertasdfgzxcvb")
_HOME_ROW_KEYS = set("asdfghjkl")
_GOOD_VOWEL_DIGRAPHS = {"ea", "ee", "oo", "ai", "ay", "oi", "oy", "ou", "ow", "au", "aw", "ei", "ie", "oa", "ui"}
_COMMON_ENGLISH_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or",
    "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha",
    "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne",
    "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si", "om", "ur", "ca", "el",
    "ta", "la", "ns", "di", "fo", "ho", "pe", "ec", "pr", "no", "ct", "us", "ac",
    "ot", "il", "tr", "ly", "nc", "et", "ut", "ss", "so", "rs", "un", "lo", "wa",
    "ge", "ie", "wh", "ee", "wi", "em", "ol", "rt", "po", "we", "na", "ul", "ni",
    "ts", "ow", "ke", "ay", "ir", "ak", "oo", "ck", "sh", "pl", "bl", "br", "cr",
    "dr", "fr", "gr", "sp", "sw", "qu", "ph", "pa", "ba", "bo", "bu", "cu", "ki",
    "mi", "mo", "mu", "pi", "su", "tu", "wo", "bi", "gl", "fl", "cl", "sl", "sm",
    "sn", "sc", "sk", "tw", "mp", "nk", "pt", "ld", "lt", "rd", "rk", "rm", "rn",
    "rp", "ft", "xt", "ph", "gu", "ru", "pu", "da", "do", "ga", "go", "ha", "la",
    "ap", "am", "id", "ig", "op", "ob", "ok", "ov", "ub", "up", "ud", "ug", "um",
}
_RARE_START_CLUSTERS = {
    "sf", "sd", "fd", "gn", "zr", "xq", "jk", "fg", "zx", "df", "cv", "bn",
    "lk", "kj", "hg", "qw", "vc", "xz", "qz", "kq", "gf", "ds", "ad", "nr",
}
_RARE_END_CLUSTERS = {
    "nr", "df", "sf", "fd", "jk", "xz", "qw", "zx", "gn", "oi", "gf", "hj",
    "lk", "vb", "nm", "fg", "qs", "zq", "ro", "ae", "ao",
}
_KEYBOARD_RUNS = (
    "qwe", "wer", "ert", "rty", "tyu", "yui", "uio", "iop",
    "asd", "sdf", "dfg", "fgh", "ghj", "hjk", "jkl",
    "zxc", "xcv", "cvb", "vbn", "bnm",
    "poi", "oiu", "iuy", "uyt", "ytr", "tre", "rew", "ewq",
    "lkj", "kjh", "jhg", "hgf", "gfd", "fds", "dsa",
    "mnb", "nbv", "bvc", "vcx", "cxz",
)


def _bucket(key: str, mod: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % mod


def _max_run(word: str, chars: set[str], match_in: bool) -> int:
    best = 0
    cur = 0
    for ch in word:
        cond = (ch in chars) if match_in else (ch not in chars)
        if cond:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def encode_validity_word(word: str) -> np.ndarray:
    """Encode a token into 80 character-fluency + structural features."""
    w = re.sub(r"[^a-z]", "", word.lower().strip())
    vec = np.zeros(INPUT_DIM, dtype=float)
    if not w:
        return vec

    padded = f"^{w}$"
    # Character 2-grams and 3-grams capture natural syllable transitions
    ngram_part = np.zeros(NGRAM_DIM, dtype=float)
    for i in range(len(padded) - 1):
        ngram_part[_bucket(f"2:{padded[i:i+2]}", NGRAM_DIM)] += 1.0
    for i in range(len(padded) - 2):
        ngram_part[_bucket(f"3:{padded[i:i+3]}", NGRAM_DIM)] += 1.3
    ng_norm = float(np.linalg.norm(ngram_part))
    if ng_norm > 0.0:
        ngram_part /= ng_norm
    vec[:NGRAM_DIM] = ngram_part

    # Phonotactic fluency cues (indices 64..79)
    n = float(len(w))
    v_count = sum(1 for c in w if c in _VOWELS)
    max_cons_run = _max_run(w, _VOWELS, match_in=False)
    max_vowel_run = _max_run(w, _VOWELS, match_in=True)
    kb_hits = sum(1 for run in _KEYBOARD_RUNS if run in w)
    bigrams = [w[i : i + 2] for i in range(len(w) - 1)]
    nbg = float(max(1, len(bigrams)))
    common_bg_ratio = sum(1 for bg in bigrams if bg in _COMMON_ENGLISH_BIGRAMS) / nbg
    odd_vowel_pairs = sum(
        1 for bg in bigrams if (bg[0] in _VOWELS and bg[1] in _VOWELS and bg not in _GOOD_VOWEL_DIGRAPHS)
    ) / nbg
    left_ratio = sum(1 for c in w if c in _LEFT_HAND_KEYS) / n
    home_ratio = sum(1 for c in w if c in _HOME_ROW_KEYS) / n

    s = NGRAM_DIM
    vec[s + 0] = min(1.0, n / 14.0)
    vec[s + 1] = 1.0 if len(w) <= 2 else 0.0
    vec[s + 2] = v_count / n
    vec[s + 3] = 1.0 if v_count == 0 else 0.0
    vec[s + 4] = min(1.0, max_cons_run / 5.0)
    vec[s + 5] = min(1.0, max_vowel_run / 4.0)
    vec[s + 6] = len(set(w)) / n
    vec[s + 7] = 1.0 if len(w) >= 2 and w[:2] in _RARE_START_CLUSTERS else 0.0
    vec[s + 8] = 1.0 if len(w) >= 2 and w[-2:] in _RARE_END_CLUSTERS else 0.0
    vec[s + 9] = min(1.0, kb_hits / 2.0)
    vec[s + 10] = sum(1 for c in w if c in _RARE_LETTERS) / n
    vec[s + 11] = 1.0 if re.search(r"(.)\1\1", w) else 0.0
    vec[s + 12] = 1.0 if (len(w) >= 4 and max_cons_run >= 3 and w[:2] not in {"sc", "sh", "sp", "st", "str", "scr", "spl", "spr", "th", "ch", "ph", "bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "tr", "sw", "sm", "sn", "sl"}) else 0.0
    vec[s + 13] = common_bg_ratio
    vec[s + 14] = odd_vowel_pairs
    vec[s + 15] = 0.5 * left_ratio + 0.5 * home_ratio
    return vec


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class ValidityNet:
    """Pure NumPy 80 -> 32 (tanh) -> 1 (sigmoid) real-word vs gibberish classifier."""

    def __init__(
        self,
        hidden_size: int = 32,
        threshold: float = 0.50,
        seed: int = 29,
    ) -> None:
        self.input_size = INPUT_DIM
        self.hidden_size = hidden_size
        self.threshold = float(threshold)

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / self.input_size), (self.input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size), dtype=float)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_size), (hidden_size, 1))
        self.b2 = np.zeros((1, 1), dtype=float)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        z1 = X_arr @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        p = _sigmoid(z2)
        return p, {"X": X_arr, "a1": a1, "p": p}

    def train_batch(
        self,
        words: Sequence[str],
        labels: Sequence[float],
        epochs: int = 120,
        lr: float = 0.025,
        l2: float = 1e-3,
        seed: int = 29,
    ) -> List[Dict[str, float]]:
        X = np.vstack([encode_validity_word(w) for w in words])
        y = np.asarray(labels, dtype=float).reshape(-1, 1)
        n = float(len(X))
        if n == 0:
            return []

        m = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}
        v = {k: np.zeros_like(getattr(self, k)) for k in ("W1", "b1", "W2", "b2")}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: List[Dict[str, float]] = []

        rng = np.random.default_rng(seed)
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(len(X))
            Xp, yp = X[perm], y[perm]
            p, cache = self.forward(Xp)
            p_safe = np.clip(p, 1e-12, 1.0 - 1e-12)
            loss = float(-np.mean(yp * np.log(p_safe) + (1.0 - yp) * np.log(1.0 - p_safe)))

            dz2 = (p - yp) / n
            dW2 = cache["a1"].T @ dz2 + l2 * self.W2
            db2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ self.W2.T
            dz1 = da1 * (1.0 - cache["a1"] ** 2)
            dW1 = Xp.T @ dz1 + l2 * self.W1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
            for key, grad in grads.items():
                m[key] = beta1 * m[key] + (1.0 - beta1) * grad
                v[key] = beta2 * v[key] + (1.0 - beta2) * (grad ** 2)
                m_hat = m[key] / (1.0 - beta1 ** epoch)
                v_hat = v[key] / (1.0 - beta2 ** epoch)
                setattr(
                    self,
                    key,
                    getattr(self, key) - lr * m_hat / (np.sqrt(v_hat) + eps),
                )

            if epoch == 1 or epoch % max(1, epochs // 8) == 0 or epoch == epochs:
                acc = float(np.mean(((p >= self.threshold).astype(int) == yp)))
                history.append({"epoch": epoch, "loss": round(loss, 5), "accuracy": round(acc, 4)})
        return history

    def score_word(self, word: str) -> float:
        vec = encode_validity_word(word).reshape(1, self.input_size)
        p, _ = self.forward(vec)
        return float(p[0, 0])

    def evaluate(self, words: Sequence[str], labels: Sequence[float]) -> Dict[str, float]:
        if not words:
            return {"count": 0, "accuracy": 0.0, "loss": 0.0}
        X = np.vstack([encode_validity_word(w) for w in words])
        y = np.asarray(labels, dtype=float).reshape(-1, 1)
        p, _ = self.forward(X)
        p_safe = np.clip(p, 1e-12, 1.0 - 1e-12)
        loss = float(-np.mean(y * np.log(p_safe) + (1.0 - y) * np.log(1.0 - p_safe)))
        acc = float(np.mean(((p >= self.threshold).astype(int) == y)))
        return {"count": len(X), "accuracy": round(acc, 4), "loss": round(loss, 5)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "architecture": {
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "output_size": 1,
                "hidden_activation": "tanh",
                "output_activation": "sigmoid",
            },
            "threshold": self.threshold,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValidityNet":
        arch = data.get("architecture", {})
        net = cls(
            hidden_size=int(arch.get("hidden_size", 32)),
            threshold=float(data.get("threshold", 0.50)),
        )
        net.W1 = np.asarray(data["W1"], dtype=float)
        net.b1 = np.asarray(data["b1"], dtype=float)
        net.W2 = np.asarray(data["W2"], dtype=float)
        net.b2 = np.asarray(data["b2"], dtype=float)
        return net

    @classmethod
    def load_default(cls, path: Optional[Path] = None) -> Optional["ValidityNet"]:
        model_path = path or (Path(__file__).resolve().parent.parent / "trained_validity_model.json")
        if not model_path.exists():
            return None
        with model_path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

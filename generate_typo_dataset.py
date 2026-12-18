"""Generate 3,000 categorized typo training examples (1000 easy, 1000 moderate, 1000 hard).

Models realistic keyboard slips (QWERTY neighbors), dropped vowels/double letters,
letter swaps, and -ise/-ize variants while preserving first-letter dominance.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List

from ai_engine.typo_net import DEFAULT_TARGET_WORDS

DATA_DIR = Path(__file__).resolve().parent / "data"

QWERTY_NEIGHBORS: Dict[str, str] = {
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy",
    "y": "tghu", "u": "yhji", "i": "ujko", "o": "iklp", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn",
    "n": "bhjm", "m": "njk",
}

VOWELS = set("aeiou")


def _keyboard_slip(word: str, rng: random.Random, start_idx: int = 1) -> str:
    if len(word) <= start_idx:
        return word
    candidates = [i for i in range(start_idx, len(word)) if word[i] in QWERTY_NEIGHBORS]
    if not candidates:
        return word
    idx = rng.choice(candidates)
    rep = rng.choice(QWERTY_NEIGHBORS[word[idx]])
    return word[:idx] + rep + word[idx + 1 :]


def _drop_char(word: str, rng: random.Random, prefer_vowels: bool = False) -> str:
    if len(word) <= 3:
        return word
    indices = [i for i in range(1, len(word))]
    if prefer_vowels:
        v_idx = [i for i in indices if word[i] in VOWELS]
        if v_idx:
            indices = v_idx
    idx = rng.choice(indices)
    return word[:idx] + word[idx + 1 :]


def _swap_adjacent(word: str, rng: random.Random) -> str:
    if len(word) <= 3:
        return word
    idx = rng.randint(1, len(word) - 2)
    return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]


def _fat_finger_insert(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    idx = rng.randint(1, len(word) - 1)
    ch = word[idx]
    extra = rng.choice(QWERTY_NEIGHBORS.get(ch, ch))
    return word[:idx] + extra + word[idx:]


def _corrupt_easy(word: str, rng: random.Random) -> str:
    if word == "polarized" and rng.random() < 0.5:
        return "polarised"
    if len(word) <= 2:
        return word
    mode = rng.choice(["clean", "slip", "drop", "swap"])
    if mode == "clean" or len(word) <= 3:
        return word
    if mode == "slip":
        return _keyboard_slip(word, rng, start_idx=1)
    if mode == "drop":
        return _drop_char(word, rng, prefer_vowels=False)
    return _swap_adjacent(word, rng)


def _corrupt_moderate(word: str, rng: random.Random) -> str:
    if word == "polarized" and rng.random() < 0.3:
        return rng.choice(["polarised", "polariised", "polerised"])
    if len(word) <= 2:
        return word
    out = word
    ops = 2 if len(word) >= 6 else 1
    for _ in range(ops):
        op = rng.choice(["drop_vowel", "slip", "swap", "fat_finger"])
        if op == "drop_vowel":
            out = _drop_char(out, rng, prefer_vowels=True)
        elif op == "slip":
            out = _keyboard_slip(out, rng, start_idx=1)
        elif op == "swap":
            out = _swap_adjacent(out, rng)
        else:
            out = _fat_finger_insert(out, rng)
    return out


def _corrupt_hard(word: str, rng: random.Random) -> str:
    if len(word) <= 2:
        return word
    out = word
    if word == "polarized" and rng.random() < 0.3:
        out = "polrised"
    steps = 3 if len(word) >= 7 else (2 if len(word) >= 5 else 1)
    for _ in range(steps):
        op = rng.choice(["drop_vowel", "drop_any", "slip", "swap", "fat_finger"])
        if op == "drop_vowel":
            out = _drop_char(out, rng, prefer_vowels=True)
        elif op == "drop_any":
            out = _drop_char(out, rng, prefer_vowels=False)
        elif op == "slip":
            out = _keyboard_slip(out, rng, start_idx=1)
        elif op == "swap":
            out = _swap_adjacent(out, rng)
        else:
            out = _fat_finger_insert(out, rng)
    return out


def generate_typo_tier(tier: str, count: int, seed: int) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    corruptor = {
        "easy": _corrupt_easy,
        "moderate": _corrupt_moderate,
        "hard": _corrupt_hard,
    }[tier]

    rows: List[Dict[str, str]] = []
    # Filter to words >= 3 chars for typo training (2-char words like 'tv' stay exact)
    eligible = [w for w in DEFAULT_TARGET_WORDS if len(w) >= 3]
    for i in range(count):
        target = rng.choice(eligible)
        noisy = corruptor(target, rng)
        rows.append({
            "typo_id": f"typo_{tier}_{i+1:04d}",
            "difficulty": tier,
            "noisy_word": noisy,
            "target_word": target,
        })
    return rows


def save_typo_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["typo_id", "difficulty", "noisy_word", "target_word"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    specs = [("easy", 1000, 401), ("moderate", 1000, 502), ("hard", 1000, 603)]
    for tier, count, seed in specs:
        rows = generate_typo_tier(tier, count, seed)
        out = DATA_DIR / f"typo_{tier}.csv"
        save_typo_csv(out, rows)
        print(f"Generated {out.name}: total={len(rows)}")


if __name__ == "__main__":
    main()

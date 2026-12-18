"""Train the pre-feature TypoCorrectionNet on categorized typo datasets (1000 per tier)."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import numpy as np

from ai_engine.typo_net import DEFAULT_TARGET_WORDS, TypoCorrectionNet

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TYPO_MODEL_PATH = BASE_DIR / "trained_typo_model.json"
TIERS = ("easy", "moderate", "hard")


def load_typo_csv(tier: str) -> List[Dict[str, str]]:
    path = DATA_DIR / f"typo_{tier}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing typo dataset: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pre-feature TypoCorrectionNet")
    parser.add_argument("--easy", type=int, default=1000)
    parser.add_argument("--moderate", type=int, default=1000)
    parser.add_argument("--hard", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--fresh", action="store_true", help="Reset typo net from scratch")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    counts = {"easy": args.easy, "moderate": args.moderate, "hard": args.hard}
    all_rows = {t: load_typo_csv(t) for t in TIERS}

    if not args.fresh and TYPO_MODEL_PATH.exists():
        with TYPO_MODEL_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        net = TypoCorrectionNet.from_dict(raw)
        consumed = {t: int(raw.get("consumed_counts", {}).get(t, 0)) for t in TIERS}
    else:
        net = TypoCorrectionNet(target_words=DEFAULT_TARGET_WORDS, hidden_size=64, seed=args.seed)
        consumed = {t: 0 for t in TIERS}

    train_words: List[str] = []
    train_targets: List[str] = []

    # Always include clean identity anchor examples so exact words stay 100% crisp
    for clean_word in DEFAULT_TARGET_WORDS:
        train_words.append(clean_word)
        train_targets.append(clean_word)

    for tier in TIERS:
        want = counts[tier]
        if want <= 0:
            continue
        start = consumed[tier] if not args.fresh else 0
        slice_rows = all_rows[tier][start : start + want]
        if not slice_rows:
            continue
        consumed[tier] = start + len(slice_rows)
        for row in slice_rows:
            train_words.append(row["noisy_word"])
            train_targets.append(row["target_word"])

    # Also keep previously consumed replay rows so earlier easy/moderate typos aren't forgotten
    if not args.fresh:
        for tier in TIERS:
            prev_end = max(0, consumed[tier] - counts[tier])
            for row in all_rows[tier][:prev_end]:
                train_words.append(row["noisy_word"])
                train_targets.append(row["target_word"])

    history = net.train_batch(
        train_words, train_targets, epochs=args.epochs, lr=args.lr, seed=args.seed
    )

    tier_evals = {}
    for tier in TIERS:
        tier_rows = all_rows[tier]
        tier_evals[tier] = net.evaluate(
            [r["noisy_word"] for r in tier_rows],
            [r["target_word"] for r in tier_rows],
        )

    payload = net.to_dict()
    payload["trained_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["consumed_counts"] = consumed
    payload["history"] = history
    payload["tier_metrics"] = tier_evals

    with TYPO_MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== TypoCorrectionNet Training Complete ===")
    print(f"Consumed: easy={consumed['easy']}/1000, moderate={consumed['moderate']}/1000, hard={consumed['hard']}/1000")
    for tier in TIERS:
        m = tier_evals[tier]
        print(f"  - typo_{tier:<8} ({m['count']} words): acc={m['accuracy']*100:.1f}% | loss={m['loss']:.4f}")
    print(f"Saved typo model -> {TYPO_MODEL_PATH}")


if __name__ == "__main__":
    main()

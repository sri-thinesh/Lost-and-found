"""Staged curriculum trainer for the Lost & Found 5 -> 20 -> 1 AI engine.

Examples:
  python train.py --easy 200 --fresh
  python train.py --easy 200
  python train.py --moderate 300 --hard 100
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from ai_engine.feature_engine import FeatureEngine, INPUT_FEATURE_NAMES
from ai_engine.neural_net import NeuralMatcher

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "trained_model.json"
TIERS = ("easy", "moderate", "hard")


def load_csv_rows(tier: str) -> List[Dict[str, str]]:
    path = DATA_DIR / f"{tier}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_to_reports(row: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str], float]:
    lost = {
        "category": row.get("lost_category", ""),
        "description": row.get("lost_description", ""),
        "colour": row.get("lost_colour", ""),
        "location": row.get("lost_location", ""),
        "datetime": row.get("lost_datetime", ""),
    }
    found = {
        "category": row.get("found_category", ""),
        "description": row.get("found_description", ""),
        "colour": row.get("found_colour", ""),
        "location": row.get("found_location", ""),
        "datetime": row.get("found_datetime", ""),
    }
    label = float(row["label"])
    return lost, found, label


def build_matrix(
    engine: FeatureEngine, rows: List[Dict[str, str]]
) -> Tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.zeros((0, 5), dtype=float), np.zeros((0, 1), dtype=float)
    X_list: List[List[float]] = []
    y_list: List[float] = []
    for row in rows:
        lost, found, label = row_to_reports(row)
        vec, _ = engine.compute_features(lost, found)
        X_list.append(vec)
        y_list.append(label)
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=float).reshape(-1, 1)


def load_state(
    fresh: bool, threshold: float, seed: int
) -> Tuple[NeuralMatcher, FeatureEngine, Dict[str, int], List[Dict[str, Any]]]:
    if not fresh and MODEL_PATH.exists():
        with MODEL_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        net = NeuralMatcher.from_dict(raw["model"])
        if threshold is not None:
            net.threshold = float(threshold)
        engine = FeatureEngine.from_dict(raw.get("feature_engine"))
        consumed = {t: int(raw.get("consumed_counts", {}).get(t, 0)) for t in TIERS}
        rounds = list(raw.get("training_rounds", []))
        return net, engine, consumed, rounds

    net = NeuralMatcher(input_size=5, hidden_size=20, output_size=1, threshold=threshold, seed=seed)
    engine = FeatureEngine()
    consumed = {t: 0 for t in TIERS}
    rounds = []
    return net, engine, consumed, rounds


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged curriculum trainer for Search & Found AI")
    parser.add_argument("--easy", type=int, default=0, help="Number of new easy pairs to feed")
    parser.add_argument("--moderate", type=int, default=0, help="Number of new moderate pairs to feed")
    parser.add_argument("--hard", type=int, default=0, help="Number of new hard pairs to feed")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs for this stage")
    parser.add_argument("--lr", type=float, default=0.03, help="Learning rate")
    parser.add_argument("--threshold", type=float, default=0.55, help="Notification threshold")
    parser.add_argument("--fresh", action="store_true", help="Reset weights and consumed counts from zero")
    parser.add_argument("--no-replay", action="store_true", help="Train only on newly added rows without replay buffer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    requested = {"easy": args.easy, "moderate": args.moderate, "hard": args.hard}
    if sum(requested.values()) <= 0:
        parser.error("Specify at least one non-zero batch: --easy N, --moderate N, or --hard N")

    net, engine, consumed, rounds = load_state(args.fresh, args.threshold, args.seed)
    all_rows = {tier: load_csv_rows(tier) for tier in TIERS}

    new_rows: List[Dict[str, str]] = []
    replay_rows: List[Dict[str, str]] = []
    added_summary: Dict[str, int] = {}

    for tier in TIERS:
        want = requested[tier]
        start = consumed[tier]
        available = len(all_rows[tier]) - start
        if want > available:
            raise ValueError(
                f"Requested {want} from {tier}, but only {available} unused rows remain (already used {start}/1000)."
            )
        if start > 0 and not args.no_replay:
            replay_rows.extend(all_rows[tier][:start])
        if want > 0:
            slice_rows = all_rows[tier][start : start + want]
            new_rows.extend(slice_rows)
            consumed[tier] = start + want
        added_summary[tier] = want

    # Update TF-IDF corpus using newly added descriptions & locations
    corpus_texts: List[str] = []
    for row in new_rows:
        corpus_texts.extend([
            row.get("lost_description", ""),
            row.get("found_description", ""),
            row.get("lost_location", ""),
            row.get("found_location", ""),
        ])
    engine.fit_idf(corpus_texts, incremental=not args.fresh)

    # Combine new batch + optional replay of previously learned samples to prevent forgetting
    rng = np.random.default_rng(args.seed + len(rounds))
    train_rows = list(new_rows)
    if replay_rows and not args.no_replay:
        replay_cap = min(len(replay_rows), max(len(new_rows), 200))
        idx = rng.choice(len(replay_rows), size=replay_cap, replace=False)
        train_rows.extend(replay_rows[int(i)] for i in idx)

    perm = rng.permutation(len(train_rows))
    train_rows = [train_rows[int(i)] for i in perm]

    X_train, y_train = build_matrix(engine, train_rows)
    epoch_curve = net.train_epochs(X_train, y_train, epochs=args.epochs, lr=args.lr)

    # Evaluate on the newly fed rows + unseen probe slices (last 100 rows of each tier if still unused)
    X_new, y_new = build_matrix(engine, new_rows)
    new_metrics = net.evaluate(X_new, y_new)

    probe_metrics: Dict[str, Dict[str, Any]] = {}
    for tier in TIERS:
        # Use unused tail rows as an unseen diagnostic probe without training on them
        tail_start = max(consumed[tier], len(all_rows[tier]) - 100)
        probe_slice = all_rows[tier][tail_start:]
        if probe_slice:
            Xp, yp = build_matrix(engine, probe_slice)
            probe_metrics[tier] = net.evaluate(Xp, yp)
        else:
            probe_metrics[tier] = {"count": 0, "note": "all 1000 rows consumed"}

    round_record = {
        "round": len(rounds) + 1,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "added": added_summary,
        "cumulative_consumed": dict(consumed),
        "epochs": args.epochs,
        "lr": args.lr,
        "train_samples_used": len(train_rows),
        "new_batch_metrics": new_metrics,
        "unseen_probe_metrics": probe_metrics,
        "epoch_curve": epoch_curve,
    }
    rounds.append(round_record)

    payload = {
        "schema_version": 1,
        "feature_names": INPUT_FEATURE_NAMES,
        "consumed_counts": consumed,
        "total_available": {t: len(all_rows[t]) for t in TIERS},
        "feature_engine": engine.to_dict(),
        "model": net.to_dict(),
        "training_rounds": rounds,
    }
    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"=== Training Round {round_record['round']} Complete ===")
    print(f"Added this round : easy={added_summary['easy']}, moderate={added_summary['moderate']}, hard={added_summary['hard']}")
    print(f"Total consumed   : easy={consumed['easy']}/1000, moderate={consumed['moderate']}/1000, hard={consumed['hard']}/1000")
    print(
        f"New batch metrics: loss={new_metrics['loss']:.4f} | acc={new_metrics['accuracy']*100:.1f}% "
        f"| prec={new_metrics['precision']*100:.1f}% | recall={new_metrics['recall']*100:.1f}%"
    )
    print("Unseen probe across tiers (not trained on):")
    for tier in TIERS:
        pm = probe_metrics[tier]
        if pm.get("count", 0) > 0:
            print(
                f"  - {tier:<8} ({pm['count']} unseen): acc={pm['accuracy']*100:.1f}% "
                f"| prec={pm['precision']*100:.1f}% | recall={pm['recall']*100:.1f}% | loss={pm['loss']:.4f}"
            )
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()

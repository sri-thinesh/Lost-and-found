"""Inference & neural inspection CLI for Search & Found 5 -> 20 -> 1 AI engine.

Supports:
  1. Single-shot free-text comparison:
     python predict.py --lost "Black water bottle, probably left near the library." --found "Black bottle found outside the library."
  2. Structured comparison:
     python predict.py --lost-cat "water bottle" --lost-desc "..." --lost-col "black" --lost-loc "library" --lost-time "2026-12-14 14:00" ...
  3. Interactive testing loop:
     python predict.py
  4. JSON telemetry mode (--json) for future frontend/backend integration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from ai_engine.feature_engine import FeatureEngine, INPUT_FEATURE_NAMES
from ai_engine.neural_net import NeuralMatcher

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model.json"


def load_engine_and_model(
    model_path: Path = MODEL_PATH, threshold_override: Optional[float] = None
) -> tuple[FeatureEngine, NeuralMatcher, Dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first, e.g.: python train.py --easy 200"
        )
    with model_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    engine = FeatureEngine.from_dict(raw.get("feature_engine"))
    net = NeuralMatcher.from_dict(raw["model"])
    if threshold_override is not None:
        net.threshold = float(threshold_override)
    return engine, net, raw


def evaluate_pair(
    engine: FeatureEngine,
    net: NeuralMatcher,
    lost_report: Any,
    found_report: Any,
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    features, feat_details = engine.compute_features(lost_report, found_report)
    nn_trace = net.inspect_single(
        features, INPUT_FEATURE_NAMES, threshold=threshold_override
    )
    return {
        "typo_corrections": feat_details.get("typo_corrections", {"lost": [], "found": []}),
        "typo_traces": engine.inspect_typo_tokens(lost_report, found_report, feat_details),
        "normalized_lost": feat_details["normalized_lost"],
        "normalized_found": feat_details["normalized_found"],
        "feature_breakdown": feat_details["features"],
        "neural_trace": nn_trace,
    }


def print_human_report(result: Dict[str, Any]) -> None:
    out = result["neural_trace"]["output_neuron"]
    verdict = "NOTIFY (PROMISING MATCH)" if out["notify"] else "NO NOTIFICATION (BELOW THRESHOLD)"

    typos = result.get("typo_corrections", {})
    if typos.get("lost") or typos.get("found"):
        print("\n--- Pre-Feature Typo Neural Net ---")
        if typos.get("lost"):
            print("  Lost fixes :", typos["lost"])
        if typos.get("found"):
            print("  Found fixes:", typos["found"])

    print("\n--- Normalized Fields ---")
    print("Lost :", result["normalized_lost"])
    print("Found:", result["normalized_found"])

    print("\n--- 5 Input Neurons ---")
    inputs = result["neural_trace"]["input_neurons"]
    for idx, feat in enumerate(result["feature_breakdown"]):
        sens = inputs[idx]["sensitivity_dP_dx"]
        print(
            f"  I{idx+1} {feat['name']:<26}: {feat['value']:.4f} "
            f"(dP/dx={sens:+.3f}) | {feat['reason']}"
        )

    hidden_count = len(result["neural_trace"]["hidden_neurons"])
    print(f"\n--- {hidden_count} Hidden Neurons (tanh) ---")
    for h in result["neural_trace"]["hidden_neurons"]:
        print(
            f"  H{h['index']+1:<2}: a={h['activation']:+.4f} "
            f"* W2={h['output_weight']:+.3f} => contrib={h['contribution_to_logit']:+.4f}"
        )

    print("\n--- Output Neuron (sigmoid) ---")
    print(f"  Logit      : {out['logit']:+.4f} (bias={out['bias']:+.4f})")
    print(f"  Likelihood : {out['likelihood_pct']:.2f}% (p={out['probability']:.4f})")
    print(f"  Threshold  : {out['threshold']:.2f}")
    print(f"  Decision   : {verdict}\n")


def interactive_loop(
    engine: FeatureEngine, net: NeuralMatcher, threshold_override: Optional[float]
) -> None:
    print("Interactive Lost & Found AI Tester (type 'quit' to exit)")
    print("Tip: leave optional fields blank to auto-extract from description or score as neutral 0.5.\n")
    while True:
        lost_desc = input("Lost description (or full sentence): ").strip()
        if lost_desc.lower() in {"quit", "exit", "q"}:
            break
        lost_cat = input("  Lost category (optional): ").strip()
        lost_col = input("  Lost colour (optional): ").strip()
        lost_loc = input("  Lost location (optional): ").strip()
        lost_dt = input("  Lost date/time YYYY-MM-DD HH:MM (optional): ").strip()

        found_desc = input("Found description (or full sentence): ").strip()
        if found_desc.lower() in {"quit", "exit", "q"}:
            break
        found_cat = input("  Found category (optional): ").strip()
        found_col = input("  Found colour (optional): ").strip()
        found_loc = input("  Found location (optional): ").strip()
        found_dt = input("  Found date/time YYYY-MM-DD HH:MM (optional): ").strip()

        lost = {
            "category": lost_cat,
            "description": lost_desc,
            "colour": lost_col,
            "location": lost_loc,
            "datetime": lost_dt,
        }
        found = {
            "category": found_cat,
            "description": found_desc,
            "colour": found_col,
            "location": found_loc,
            "datetime": found_dt,
        }
        res = evaluate_pair(engine, net, lost, found, threshold_override)
        print_human_report(res)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and predict with Search & Found AI")
    parser.add_argument("--lost", type=str, default="", help="Free-text lost report")
    parser.add_argument("--found", type=str, default="", help="Free-text found report")
    parser.add_argument("--lost-cat", type=str, default="")
    parser.add_argument("--lost-desc", type=str, default="")
    parser.add_argument("--lost-col", type=str, default="")
    parser.add_argument("--lost-loc", type=str, default="")
    parser.add_argument("--lost-time", type=str, default="")
    parser.add_argument("--found-cat", type=str, default="")
    parser.add_argument("--found-desc", type=str, default="")
    parser.add_argument("--found-col", type=str, default="")
    parser.add_argument("--found-loc", type=str, default="")
    parser.add_argument("--found-time", type=str, default="")
    parser.add_argument("--threshold", type=float, default=None, help="Override notification threshold")
    parser.add_argument("--json", action="store_true", help="Output full JSON telemetry")
    args = parser.parse_args()

    engine, net, _ = load_engine_and_model(threshold_override=args.threshold)

    has_cli_inputs = any([
        args.lost, args.found, args.lost_desc, args.found_desc,
        args.lost_cat, args.found_cat,
    ])

    if not has_cli_inputs:
        interactive_loop(engine, net, args.threshold)
        return

    lost = {
        "category": args.lost_cat,
        "description": args.lost_desc or args.lost,
        "colour": args.lost_col,
        "location": args.lost_loc,
        "datetime": args.lost_time,
        "raw_text": args.lost,
    }
    found = {
        "category": args.found_cat,
        "description": args.found_desc or args.found,
        "colour": args.found_col,
        "location": args.found_loc,
        "datetime": args.found_time,
        "raw_text": args.found,
    }
    result = evaluate_pair(engine, net, lost, found, args.threshold)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_human_report(result)


if __name__ == "__main__":
    main()

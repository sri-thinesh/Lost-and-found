"""Unit tests for the Search & Found 5 -> 20 -> 1 pure NumPy AI engine."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path
import numpy as np

from ai_engine.feature_engine import FeatureEngine, INPUT_FEATURE_NAMES
from ai_engine.neural_net import NeuralMatcher
from ai_engine.typo_net import TypoCorrectionNet
from ai_engine.validity_net import ValidityNet
from predict import evaluate_pair, load_engine_and_model

BASE_DIR = Path(__file__).resolve().parent


class TestFeatureEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FeatureEngine()
        self.engine.fit_idf([
            "black water bottle probably left near the library",
            "black bottle found outside the library",
            "red umbrella dropped near cafeteria",
        ])

    def test_free_text_fallback_and_bottle_match(self) -> None:
        vec, details = self.engine.compute_features(
            "Black water bottle, probably left near the library.",
            "Black bottle found outside the library.",
        )
        self.assertEqual(len(vec), 5)
        self.assertEqual(vec[0], 1.0)  # both normalize to water bottle
        self.assertGreater(vec[1], 0.5)  # strong description overlap
        self.assertEqual(vec[2], 1.0)  # black == black
        self.assertEqual(vec[3], 1.0)  # library == library
        self.assertEqual(vec[4], 0.5)  # missing datetime -> neutral 0.5
        self.assertEqual(details["normalized_lost"]["category"], "water bottle")

    def test_missing_fields_neutral(self) -> None:
        vec, _ = self.engine.compute_features(
            {"category": "wallet", "description": "leather wallet", "colour": "", "location": "", "datetime": ""},
            {"category": "wallet", "description": "leather wallet", "colour": "brown", "location": "gym", "datetime": "2026-12-01 10:00"},
        )
        self.assertEqual(vec[2], 0.5)
        self.assertEqual(vec[3], 0.5)
        self.assertEqual(vec[4], 0.5)

    def test_found_before_lost_penalty(self) -> None:
        s, _ = self.engine.datetime_similarity("2026-12-10 14:00", "2026-12-09 10:00")
        self.assertLess(s, 0.05)

    def test_zero_division_guard(self) -> None:
        s, _ = self.engine.description_similarity("!!!", "???")
        self.assertEqual(s, 0.5)  # empty after punctuation strip -> neutral 0.5
        s2, _ = self.engine.description_similarity("zzzqqq", "xxxyyy")
        self.assertEqual(s2, 0.0)

    def test_possessive_decoy_and_messy_grammar(self) -> None:
        vec, details = self.engine.compute_features(
            "i lost my laptop's 8 gb ram in first floor of library",
            "i found a laptop's cover in first floor of library",
        )
        self.assertEqual(details["normalized_lost"]["category"], "ram")
        self.assertEqual(details["normalized_found"]["category"], "cover")
        self.assertEqual(vec[0], 0.0)  # ram vs cover must NOT collide!

        vec2, details2 = self.engine.compute_features(
            "i lost my laptops 8 gb ram near library",
            "found 8 gb ram for laptop at library",
        )
        self.assertEqual(details2["normalized_lost"]["category"], "ram")
        self.assertEqual(details2["normalized_found"]["category"], "ram")
        self.assertEqual(vec2[0], 1.0)

    def test_open_unseen_nouns_and_chained_possessives(self) -> None:
        vec_tv, det_tv = self.engine.compute_features(
            "i lost a black tv near library",
            "i found a black tv near library",
        )
        self.assertEqual(det_tv["normalized_lost"]["category"], "tv")
        self.assertEqual(vec_tv[0], 1.0)

        vec_cap, det_cap = self.engine.compute_features(
            "i lost a fan's capacitor near library",
            "i found a fan's capacitor near library",
        )
        self.assertEqual(det_cap["normalized_lost"]["category"], "capacitor")
        self.assertEqual(vec_cap[0], 1.0)

        vec_spk, det_spk = self.engine.compute_features(
            "i lost a TV's mother board's speaker in library",
            "i found a speaker",
        )
        self.assertEqual(det_spk["normalized_lost"]["category"], "speaker")
        self.assertEqual(det_spk["normalized_found"]["category"], "speaker")
        self.assertEqual(vec_spk[0], 1.0)

        vec_diff, _ = self.engine.compute_features(
            "i lost a black tv",
            "i found a black chair",
        )
        self.assertEqual(vec_diff[0], 0.0)

    def test_water_can_and_typo_rules(self) -> None:
        vec_wc, det_wc = self.engine.compute_features(
            "i lost a water can",
            "i found a bottle of water",
        )
        self.assertEqual(det_wc["normalized_lost"]["category"], "water can")
        self.assertEqual(det_wc["normalized_found"]["category"], "bottle")
        self.assertEqual(vec_wc[0], 1.0)

        # Rule-based fallback (typo_net disabled): adjacent ('bpttle') passes, far ('bzttle') fails
        rule_engine = FeatureEngine(enable_typo_net=False)
        _, det_adj = rule_engine.compute_features("i lost a bpttle", "i found a bottle")
        self.assertEqual(det_adj["normalized_lost"]["category"], "bottle")
        _, det_far = rule_engine.compute_features("i lost a bzttle", "i found a bottle")
        self.assertNotEqual(det_far["normalized_lost"]["category"], "bottle")
        # First-letter mismatch ('zottle') is also blocked even with typo_net enabled
        _, det_first = self.engine.compute_features("i lost a zottle", "i found a bottle")
        self.assertNotEqual(det_first["normalized_lost"]["category"], "bottle")

        # -ise / -ize normalization
        vec_ise, _ = self.engine.compute_features(
            {"category": "glasses", "description": "polarised sunglasses"},
            {"category": "glasses", "description": "polarized sunglasses"},
        )
        self.assertGreater(vec_ise[1], 0.90)


class TestNeuralMatcher(unittest.TestCase):
    def test_shapes_and_telemetry(self) -> None:
        net = NeuralMatcher(seed=7)
        self.assertEqual(net.W1.shape, (5, 20))
        self.assertEqual(net.b1.shape, (1, 20))
        self.assertEqual(net.W2.shape, (20, 1))
        self.assertEqual(net.b2.shape, (1, 1))

        trace = net.inspect_single([0.9, 0.8, 1.0, 0.9, 0.85], INPUT_FEATURE_NAMES)
        self.assertEqual(len(trace["input_neurons"]), 5)
        self.assertEqual(len(trace["hidden_neurons"]), 20)
        self.assertIn("probability", trace["output_neuron"])

    def test_gradient_check_and_convergence(self) -> None:
        net = NeuralMatcher(seed=11)
        X = np.array([
            [1.0, 0.9, 1.0, 1.0, 0.9],
            [0.0, 0.8, 1.0, 1.0, 0.9],  # category mismatch trap
            [1.0, 0.8, 1.0, 1.0, 0.0],  # timeline trap
            [0.0, 0.1, 0.0, 0.0, 0.1],
        ])
        y = np.array([[1.0], [0.0], [0.0], [0.0]])

        # Numerical gradient check on W1[0, 0]
        eps = 1e-6
        p, cache = net.forward(X)
        dz2 = (p - y) / len(X)
        da1 = dz2 @ net.W2.T
        dz1 = da1 * (1.0 - cache["a1"] ** 2)
        dW1_analytic = (X.T @ dz1)[0, 0]

        orig = net.W1[0, 0]
        net.W1[0, 0] = orig + eps
        l_plus = net.compute_loss(y, net.forward(X)[0])
        net.W1[0, 0] = orig - eps
        l_minus = net.compute_loss(y, net.forward(X)[0])
        net.W1[0, 0] = orig
        dW1_num = (l_plus - l_minus) / (2 * eps)
        self.assertAlmostEqual(float(dW1_analytic), float(dW1_num), places=5)

        hist = net.train_epochs(X, y, epochs=150, lr=0.05)
        self.assertLess(hist[-1]["loss"], 0.1)
        metrics = net.evaluate(X, y)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_roundtrip_dict(self) -> None:
        net = NeuralMatcher(seed=3)
        raw = net.to_dict()
        restored = NeuralMatcher.from_dict(raw)
        x = np.array([[0.8, 0.7, 0.5, 0.9, 0.6]])
        p1, _ = net.forward(x)
        p2, _ = restored.forward(x)
        self.assertAlmostEqual(float(p1[0, 0]), float(p2[0, 0]), places=7)


class TestDatasets(unittest.TestCase):
    def test_three_tiers_have_1000_balanced_rows(self) -> None:
        for tier in ("easy", "moderate", "hard"):
            path = BASE_DIR / "data" / f"{tier}.csv"
            self.assertTrue(path.exists())
            with path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1000)
            pos = sum(1 for r in rows if r["label"] == "1")
            self.assertEqual(pos, 500)

            typo_path = BASE_DIR / "data" / f"typo_{tier}.csv"
            self.assertTrue(typo_path.exists())
            with typo_path.open("r", encoding="utf-8") as f:
                trows = list(csv.DictReader(f))
            self.assertEqual(len(trows), 1000)


class TestTypoCorrectionNet(unittest.TestCase):
    def test_pre_feature_typo_net_integration(self) -> None:
        typo_net = TypoCorrectionNet.load_default(BASE_DIR / "trained_typo_model.json")
        self.assertIsNotNone(typo_net)
        engine = FeatureEngine(typo_net=typo_net)
        vec, details = engine.compute_features(
            "i lost my bckpck near lbrry",
            "i found a backpack outside library",
        )
        self.assertEqual(details["normalized_lost"]["category"], "backpack")
        self.assertEqual(details["normalized_lost"]["location"], "library")
        self.assertEqual(vec[0], 1.0)
        self.assertEqual(vec[3], 1.0)
        self.assertGreaterEqual(len(details["typo_corrections"]["lost"]), 2)

        # Ensure valid short/unseen words stay safe
        _, details2 = engine.compute_features(
            "i lost a black tv in sastra university",
            "i found a black tv in sastra university",
        )
        self.assertEqual(details2["normalized_lost"]["category"], "tv")
        self.assertEqual(details2["normalized_lost"]["location"], "sastra university")
        self.assertEqual(details2["typo_corrections"]["lost"], [])

    def test_typo_net_inspect_word_and_evaluate_pair_traces(self) -> None:
        typo_net = TypoCorrectionNet.load_default(BASE_DIR / "trained_typo_model.json")
        self.assertIsNotNone(typo_net)
        trace = typo_net.inspect_word("bckpck")
        self.assertEqual(trace["architecture"]["input_neurons"], 128)
        self.assertEqual(trace["architecture"]["hidden_neurons"], 64)
        self.assertEqual(len(trace["input_groups"]), 8)
        self.assertEqual(len(trace["hidden_neurons"]), 64)
        self.assertEqual(trace["output_neuron"]["target_word"], "backpack")
        self.assertGreater(trace["output_neuron"]["probability"], 0.9)
        self.assertGreaterEqual(len(trace["top_predictions"]), 5)

        prod_engine, net, _ = load_engine_and_model(BASE_DIR / "trained_model.json")
        pair = evaluate_pair(
            prod_engine,
            net,
            "i lost my bckpck near lbrry",
            "i found a backpack outside library",
        )
        self.assertIn("typo_traces", pair)
        corrected_tokens = [t["token"].lower() for t in pair["typo_traces"] if t["gate_status"] == "corrected"]
        self.assertIn("bckpck", corrected_tokens)
        self.assertIn("lbrry", corrected_tokens)

        clean_pair = evaluate_pair(prod_engine, net, "i lost a black bottle", "i found a bottle")
        self.assertGreaterEqual(len(clean_pair["typo_traces"]), 1)
        self.assertEqual(clean_pair["typo_traces"][0]["gate_status"], "verified_clean")


class TestValidityNet(unittest.TestCase):
    def test_validity_dataset_balanced(self) -> None:
        path = BASE_DIR / "data" / "validity_dataset.csv"
        self.assertTrue(path.exists())
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3000)
        pos = sum(1 for r in rows if r["is_valid"] == "1")
        self.assertEqual(pos, 1500)

    def test_gibberish_and_short_fragments_rejected_while_real_items_pass(self) -> None:
        validity_net = ValidityNet.load_default(BASE_DIR / "trained_validity_model.json")
        self.assertIsNotNone(validity_net)
        self.assertGreater(validity_net.score_word("camera"), 0.5)
        self.assertGreater(validity_net.score_word("capacitor"), 0.5)
        self.assertLess(validity_net.score_word("sfdi"), 0.5)
        self.assertLess(validity_net.score_word("sdifaisdf"), 0.5)
        self.assertLess(validity_net.score_word("ab"), 0.5)
        self.assertLess(validity_net.score_word("x"), 0.5)

        typo_net = TypoCorrectionNet.load_default(BASE_DIR / "trained_typo_model.json")
        engine = FeatureEngine(typo_net=typo_net, validity_net=validity_net)
        prod_engine, net, _ = load_engine_and_model(BASE_DIR / "trained_model.json")

        for gib_a, gib_b in [
            ("sfdi sdifaisdf iganoir", "sfdi sdifaisdf iganoir"),
            ("adfae af a foerfianro g", "adfae af a foerfianro g"),
            ("i lost a foerfianro", "i found a foerfianro"),
            ("aodsinf ongoaenf oiaoroa r oioagnr", "aodsinf ongoaenf oiaoroa r oioagnr"),
            ("ab", "ab"),
            ("i lost a x", "i found x"),
        ]:
            vec, details = engine.compute_features(gib_a, gib_b)
            self.assertEqual(vec[0], 0.0, msg=f"Expected I1=0 for {gib_a!r}")
            self.assertEqual(vec[1], 0.0, msg=f"Expected I2=0 for {gib_a!r}")
            self.assertFalse(details["validity"]["lost_valid"], msg=f"Expected invalid lost for {gib_a!r}")
            self.assertFalse(details["validity"]["found_valid"], msg=f"Expected invalid found for {gib_b!r}")
            trace = evaluate_pair(prod_engine, net, gib_a, gib_b)
            out = trace["neural_trace"]["output_neuron"]
            self.assertFalse(out["notify"], msg=f"Expected no notify for {gib_a!r}")
            self.assertLess(out["probability"], 0.05)

        # Valid 2-letter real item ('tv') and unseen longer items still match cleanly
        for real_a, real_b in [
            ("i lost a black tv", "i found a black tv"),
            ("i lost a camera lens", "i found a lens"),
            ("i lost my bckpck near lbrry", "i found a backpack outside library"),
        ]:
            vec, details = engine.compute_features(real_a, real_b)
            self.assertEqual(vec[0], 1.0, msg=f"Expected I1=1 for {real_a!r}")
            self.assertTrue(details["validity"]["lost_valid"], msg=f"Expected valid lost for {real_a!r}")
            self.assertTrue(details["validity"]["found_valid"], msg=f"Expected valid found for {real_b!r}")
            trace = evaluate_pair(prod_engine, net, real_a, real_b)
            out = trace["neural_trace"]["output_neuron"]
            self.assertTrue(out["notify"], msg=f"Expected notify for {real_a!r} vs {real_b!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

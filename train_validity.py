"""Generate categorized real-vs-gibberish word dataset & train ValidityNet."""

from __future__ import annotations

import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from ai_engine.typo_net import DEFAULT_TARGET_WORDS
from ai_engine.validity_net import ValidityNet

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "validity_dataset.csv"
MODEL_PATH = BASE_DIR / "trained_validity_model.json"

REAL_WORDS_EXTRA: List[str] = [
    # Unseen realistic objects & everyday words
    "camera", "lens", "tripod", "microphone", "webcam", "projector", "printer",
    "scanner", "joystick", "remote", "thermostat", "microscope", "voltmeter",
    "multimeter", "breadboard", "resistor", "transistor", "inductor", "diode",
    "screwdriver", "wrench", "pliers", "hammer", "compass", "ruler", "eraser",
    "sharpener", "marker", "highlighter", "stapler", "scissors", "folder",
    "binder", "clipboard", "envelope", "diary", "journal", "novel", "dictionary",
    "passport", "license", "ticket", "boarding", "voucher", "receipt", "coupon",
    "bracelet", "necklace", "ring", "earring", "pendant", "bangle", "chain",
    "hairpin", "comb", "brush", "mirror", "perfume", "sunscreen", "lotion",
    "medicine", "inhaler", "tablets", "retainer", "bandage", "sanitizer",
    "gloves", "scarf", "beanie", "shoes", "sneakers", "sandals", "slippers",
    "socks", "belt", "buckle", "tie", "blazer", "coat", "raincoat", "poncho",
    "suitcase", "duffel", "briefcase", "handbag", "clutch", "tote", "luggage",
    "thermos", "canteen", "jug", "flask", "container", "tupperware", "spoon",
    "fork", "plate", "cup", "saucer", "napkin", "towel", "handkerchief",
    "bicycle", "cycle", "scooter", "skateboard", "helmet", "lock", "padlock",
    "violin", "flute", "drums", "ukulele", "harmonica", "piano", "cricket",
    "badminton", "racket", "shuttle", "football", "basketball", "tennis",
    "mat", "dumbbell", "rope", "whistle", "trophy", "medal", "certificate",
    "document", "file", "sheet", "notes", "assignment", "labcoat", "apron",
    "goggles", "mask", "badge", "lanyard", "ribbon", "sticker", "tag",
    "antenna", "router", "modem", "switch", "dongle", "ethernet", "hdmi",
    "stylus", "tablet", "kindle", "reader", "console", "controller", "headset",
    "earpiece", "charger", "battery", "cell", "power", "bank", "extension",
    "socket", "plug", "fuse", "motor", "fan", "blade", "stand", "holder",
    "tripod", "gimbal", "drone", "propeller", "memory", "card", "sd", "chip",
    # Places & campus terms
    "university", "college", "campus", "school", "institute", "department",
    "building", "block", "floor", "ground", "terrace", "balcony", "stairs",
    "staircase", "elevator", "lift", "corridor", "hallway", "lobby", "foyer",
    "reception", "counter", "desk", "bench", "table", "chair", "stool",
    "locker", "shelf", "rack", "cabinet", "drawer", "corner", "entrance",
    "exit", "gate", "pathway", "sidewalk", "road", "bridge", "tunnel",
    "canteen", "bakery", "coffee", "shop", "store", "stationery", "bookstore",
    "clinic", "dispensary", "hostel", "room", "mess", "kitchen", "laundry",
    "seminar", "conference", "theater", "stage", "ground", "stadium", "court",
    "pool", "track", "field", "lawn", "park", "garden", "fountain",
    "sastra", "thanjavur", "chennai", "madurai", "trichy", "coimbatore",
    "bangalore", "hyderabad", "mumbai", "delhi", "kolkata", "pune", "vellore",
    # Common descriptive / sentence words
    "lost", "found", "missing", "left", "dropped", "forgot", "misplaced",
    "picked", "spotted", "noticed", "seen", "turned", "handed", "someone",
    "anyone", "please", "help", "return", "contact", "owner", "inside",
    "outside", "near", "beside", "behind", "front", "under", "above",
    "around", "between", "opposite", "broken", "cracked", "scratched",
    "dented", "torn", "faded", "shiny", "matte", "glossy", "wooden",
    "plastic", "metallic", "steel", "aluminum", "copper", "leather", "canvas",
    "cotton", "denim", "nylon", "rubber", "silicone", "glass", "ceramic",
    "small", "tiny", "mini", "medium", "large", "heavy", "light", "slim",
    "thick", "round", "square", "rectangular", "oval", "curved", "folded",
    "empty", "filled", "brand", "new", "old", "used", "clean", "dirty",
    "today", "yesterday", "morning", "afternoon", "evening", "night",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]

VALID_REAL_POOL = sorted(set(DEFAULT_TARGET_WORDS) | set(REAL_WORDS_EXTRA))

EXPLICIT_GIBBERISH_SAMPLES: List[str] = [
    "sfdi", "sdifaisdf", "iganoir", "aodsinf", "ongoaenf", "oioagnr", "oiaoroa",
    "asdf", "asdfg", "asdfgh", "qwer", "qwerty", "zxcv", "zxcvb", "hjkl",
    "jklm", "fghj", "dfgh", "tyui", "uiop", "vbnm", "mnbv", "lkjh", "poiu",
    "xqkz", "brtp", "kltmn", "zqxw", "pqrst", "vbnmz", "xzczx", "sdfdsf",
    "qweasd", "rtyfgh", "fghvbn", "aaabbb", "xxxzzz", "jjjkkk", "aeiuoa",
    "ouiea", "aioue", "bcfg", "dfghj", "klmnp", "pqrs", "vwxyz", "ghjkl",
    "a", "b", "c", "x", "y", "z", "q", "k", "j", "m", "n", "p", "r", "s",
    "ab", "xy", "zz", "qq", "df", "rk", "fg", "hj", "kl", "zx", "cv", "bn",
    "aa", "bb", "xx", "yy", "mm", "nn", "pp", "tt", "uu", "vv", "ww",
]


def _make_gibberish_word(rng: random.Random) -> str:
    mode = rng.choice(["short_1_2", "kb_mash", "cons_soup", "vowel_soup", "mixed_junk", "left_hand_mash", "pseudo_mash"])
    if mode == "short_1_2":
        length = rng.choice([1, 2])
        # Avoid 'tv', 'pc', 'id'
        while True:
            w = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(length))
            if w not in {"tv", "pc", "id", "my", "in", "at", "on", "to", "of", "is", "it", "an", "or"}:
                return w
    if mode == "kb_mash":
        rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "poiuytrewq", "lkjhgfdsa", "mnbvcxz"]
        row = rng.choice(rows)
        start = rng.randint(0, len(row) - 4)
        piece = row[start : start + rng.randint(4, min(7, len(row) - start))]
        if rng.random() < 0.5:
            piece = piece + rng.choice("sdfghjklzxcv")
        return piece
    if mode == "left_hand_mash":
        left = "asdfgqwertzxcvb"
        length = rng.randint(4, 8)
        return "".join(rng.choice(left) for _ in range(length))
    if mode == "pseudo_mash":
        # Two-hand alternating pronounceable gibberish (random CV + weird vowel pairs)
        odd_clusters = ["rf", "nr", "df", "sf", "gn", "fn", "kr", "vr", "zb", "bn", "rg"]
        odd_vowels = ["ae", "oe", "ia", "ao", "iu", "oa", "eu", "ai", "oi"]
        parts = [
            rng.choice("sdfgnrkpvb") + rng.choice(odd_vowels),
            rng.choice(odd_clusters) + rng.choice(odd_vowels),
            rng.choice(["nro", "gnr", "dnf", "rfa", "sdf", "oir"]),
        ]
        return "".join(parts[: rng.choice([2, 3])])
    if mode == "cons_soup":
        cons = "bcdfghjklmnpqrstvwxz"
        vowels = "aeiou"
        out = [rng.choice(cons) for _ in range(rng.randint(3, 5))]
        if rng.random() < 0.6:
            out.insert(rng.randint(1, len(out)), rng.choice(vowels))
        if rng.random() < 0.5:
            out.extend(rng.choice(cons) for _ in range(2))
        return "".join(out)
    if mode == "vowel_soup":
        vowels = "aeiou"
        cons = "dfgnrsxzk"
        length = rng.randint(5, 9)
        return "".join(rng.choice(vowels if rng.random() < 0.68 else cons) for _ in range(length))

    # mixed_junk like 'sdifaisdf', 'aodsinf', 'iganoir'
    clusters = ["sf", "sd", "fd", "gn", "nr", "oi", "oa", "ia", "df", "zk", "xq", "jk", "vb", "ds", "nf"]
    parts = [rng.choice(clusters) for _ in range(rng.randint(2, 4))]
    if rng.random() < 0.5:
        parts.insert(1, rng.choice("aeiou"))
    return "".join(parts)


def build_dataset(seed: int = 77) -> List[Tuple[str, float]]:
    rng = random.Random(seed)
    pairs: List[Tuple[str, float]] = []

    # Real words (~1,500 samples including natural variations / plurals)
    real_samples: List[str] = list(VALID_REAL_POOL)
    for w in VALID_REAL_POOL:
        if len(w) >= 4 and not w.endswith("s"):
            real_samples.append(w + "s")
    rng.shuffle(real_samples)
    while len(real_samples) < 1500:
        real_samples.append(rng.choice(VALID_REAL_POOL))
    real_samples = real_samples[:1500]

    # Gibberish & invalid 1-2 letter samples (~1,500 samples)
    gib_samples: List[str] = list(EXPLICIT_GIBBERISH_SAMPLES)
    while len(gib_samples) < 1500:
        w = _make_gibberish_word(rng)
        if w not in VALID_REAL_POOL:
            gib_samples.append(w)

    for w in real_samples:
        pairs.append((w, 1.0))
    for w in gib_samples:
        pairs.append((w, 0.0))

    rng.shuffle(pairs)
    return pairs


def main() -> None:
    pairs = build_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "is_valid"])
        writer.writeheader()
        for w, lbl in pairs:
            writer.writerow({"word": w, "is_valid": int(lbl)})

    split = int(len(pairs) * 0.85)
    train_pairs = pairs[:split]
    val_pairs = pairs[split:]

    net = ValidityNet(hidden_size=32, threshold=0.50, seed=29)
    history = net.train_batch(
        [w for w, _ in train_pairs],
        [lbl for _, lbl in train_pairs],
        epochs=160,
        lr=0.025,
    )
    train_metrics = net.evaluate([w for w, _ in train_pairs], [lbl for _, lbl in train_pairs])
    val_metrics = net.evaluate([w for w, _ in val_pairs], [lbl for _, lbl in val_pairs])

    payload = net.to_dict()
    payload["trained_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["train_metrics"] = train_metrics
    payload["val_metrics"] = val_metrics
    payload["history"] = history
    MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== ValidityNet Training Complete ===")
    print(f"Dataset size : {len(pairs)} words ({len(train_pairs)} train / {len(val_pairs)} val)")
    print(f"Train metrics: acc={train_metrics['accuracy']*100:.1f}% | loss={train_metrics['loss']:.4f}")
    print(f"Val metrics  : acc={val_metrics['accuracy']*100:.1f}% | loss={val_metrics['loss']:.4f}")
    for probe in [
        "camera", "lens", "capacitor", "speaker", "tv",
        "flashlight", "binoculars", "sfdi", "sdifaisdf",
        "iganoir", "foerfianro", "adfae", "aodsinf", "oioagnr", "ab", "x",
    ]:
        print(f"  score({probe:<11}) = {net.score_word(probe):.4f}")


if __name__ == "__main__":
    main()

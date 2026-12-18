"""Generate 3,000 categorized Lost & Found report pairs (1000 easy, 1000 moderate, 1000 hard).

Each CSV contains 500 positive matches (label=1) and 500 negative pairs (label=0),
interleaved/shuffled deterministically so taking any prefix (e.g. first 200 rows)
yields a balanced curriculum training slice.
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"

# (canonical_category, synonyms, sample_details)
ITEMS: List[Tuple[str, List[str], List[str]]] = [
    ("water bottle", ["water bottle", "bottle", "flask", "thermos", "tumbler"], [
        "insulated stainless steel", "matte finish with dent on base",
        "wide mouth flip cap", "with campus sticker on side", "metal screw lid",
        "clear plastic sports grip", "750ml gym style", "with carrying loop",
    ]),
    ("phone", ["phone", "smartphone", "mobile", "iphone"], [
        "cracked corner on screen protector", "silicone protective case",
        "dual camera back", "with sticker inside clear case",
        "tempered glass guard", "pop socket on back",
    ]),
    ("earbuds", ["earbuds", "airpods", "earphones", "headphones"], [
        "wireless charging case", "small scratch on lid",
        "silicone ear tips", "carabiner clip on case",
        "bluetooth neckband style", "left bud has slight scuff",
    ]),
    ("wallet", ["wallet", "purse", "cardholder"], [
        "bifold leather zip pocket", "contains student transit card",
        "slim magnetic snap", "worn edges and small button",
        "fabric velcro pouch inside", "zippered coin slot",
    ]),
    ("keys", ["keys", "keychain", "key"], [
        "two metal keys on brass ring", "with mini flashlight tag",
        "room key and bike lock key", "rubber anime keychain attached",
        "silver keyring with tag", "three keys and locker fob",
    ]),
    ("backpack", ["backpack", "bag", "satchel", "rucksack"], [
        "padded laptop sleeve inside", "broken front zipper pull",
        "two side mesh pockets", "canvas straps with pin badge",
        "waterproof rain cover", "reflective strip on front",
    ]),
    ("laptop", ["laptop", "macbook"], [
        "14 inch metal body", "stickers on top lid",
        "inside padded sleeve", "small dent near hinge",
        "with matte screen film", "usb dongle plugged in",
    ]),
    ("charger", ["charger", "adapter", "charging brick"], [
        "fast charging usb-c brick", "braided white cable wrapped",
        "compact 65w dual port", "tiny scratch near prongs",
        "black folding plug adapter", "labelled with initials",
    ]),
    ("watch", ["watch", "smartwatch"], [
        "silicone sport strap", "round metal dial",
        "digital display minor scratch", "magnetic loop band",
        "leather strap buckle clasp", "fitness tracker style",
    ]),
    ("glasses", ["glasses", "spectacles", "sunglasses"], [
        "thin metal frame", "inside hard clamshell case",
        "rectangular prescription frame", "anti-glare lens",
        "lightweight tortoiseshell frame", "nose pad slightly bent",
    ]),
    ("umbrella", ["umbrella"], [
        "compact folding windproof", "wooden curved handle",
        "push button auto open", "inside fabric sleeve",
        "broken velcro tie strap", "lightweight travel size",
    ]),
    ("calculator", ["calculator"], [
        "scientific dual line display", "slide-on protective cover",
        "solar strip at top", "name scratched on back",
        "graphing buttons worn", "casio style model",
    ]),
    ("notebook", ["notebook", "book", "textbook"], [
        "spiral bound ruled pages", "physics formulas written inside",
        "hardcover with bookmark ribbon", "sticky notes sticking out",
        "lab manual with folded cover", "name on first page",
    ]),
    ("jacket", ["jacket", "hoodie", "sweater"], [
        "zip-up fleece lining", "drawstring missing on hood",
        "front kangaroo pocket", "medium size cotton blend",
        "denim collar button style", "light windbreaker",
    ]),
    ("lunchbox", ["lunchbox", "tiffin", "box"], [
        "stainless steel clip lid", "two compartment container",
        "insulated zip lunch bag", "plastic snap lock lid",
        "microwave safe rectangular box", "rubber gasket inside",
    ]),
    ("id card", ["id card", "student id", "badge"], [
        "laminated card on blue lanyard", "clear plastic holder",
        "barcode sticker on back", "magnetic swipe strip",
        "campus access smart card", "holder with metal clip",
    ]),
    ("usb drive", ["usb drive", "pendrive", "flash drive"], [
        "metal swivel 64gb drive", "attached to red string",
        "tiny capless usb stick", "scratched silver casing",
        "dual usb-c and usb-a connector", "label taped on side",
    ]),
    ("helmet", ["helmet"], [
        "matte visor half face", "chin strap quick buckle",
        "scratch on left side shell", "reflective stripe on back",
        "lightweight cycling vent style", "removable inner pad",
    ]),
]

# Confusable traps that share colors/locations/details
TRAP_PAIRS: List[Tuple[str, str]] = [
    ("water bottle", "lunchbox"),
    ("water bottle", "umbrella"),
    ("phone", "charger"),
    ("phone", "calculator"),
    ("wallet", "id card"),
    ("wallet", "glasses"),
    ("notebook", "laptop"),
    ("earbuds", "usb drive"),
    ("watch", "keys"),
    ("jacket", "backpack"),
]

OPEN_NOUN_ITEMS: List[Tuple[str, str]] = [
    ("tv", "monitor"),
    ("speaker", "mic"),
    ("capacitor", "resistor"),
    ("tripod", "monopod"),
    ("stylus", "marker"),
    ("drone", "remote"),
    ("router", "modem"),
    ("guitar", "violin"),
    ("fan", "motor"),
    ("projector", "webcam"),
]

EXTERNAL_PLACES: List[str] = [
    "sastra university", "city bus stand", "railway station",
    "north campus block", "engineering annex", "science block",
]

# (host_device, part_a, part_b) for possessive decoy traps like "laptop's ram" vs "laptop's cover"
POSSESSIVE_DECOYS: List[Tuple[str, str, str]] = [
    ("laptop", "8 gb ram", "cover"),
    ("laptop", "battery", "sleeve"),
    ("laptop", "keyboard", "charger"),
    ("phone", "screen protector", "case"),
    ("phone", "battery", "cable"),
    ("water bottle", "cap", "strap"),
    ("watch", "strap", "charger"),
    ("earbuds", "case", "cable"),
]

COLOURS: List[Tuple[str, List[str]]] = [
    ("black", ["black", "matte black", "charcoal", "dark"]),
    ("blue", ["blue", "navy", "dark blue", "sky blue"]),
    ("silver", ["silver", "grey", "gray", "metallic"]),
    ("red", ["red", "crimson", "maroon"]),
    ("white", ["white", "cream", "off-white", "beige"]),
    ("green", ["green", "olive", "dark green"]),
    ("brown", ["brown", "tan", "khaki"]),
    ("pink", ["pink", "rose"]),
    ("yellow", ["yellow", "gold"]),
    ("orange", ["orange", "peach"]),
]

LOCATIONS: List[Tuple[str, List[str]]] = [
    ("library", ["library", "library entrance", "library 2nd floor", "reading hall library", "library steps"]),
    ("cafeteria", ["cafeteria", "canteen", "food court", "cafeteria tables", "canteen counter"]),
    ("lab", ["lab", "computer lab", "electronics lab", "lab block", "lab corridor"]),
    ("auditorium", ["auditorium", "audi", "seminar hall", "auditorium lobby"]),
    ("gym", ["gym", "sports complex", "gym locker area", "gym entrance"]),
    ("hostel", ["hostel", "dorm", "hostel lobby", "hostel gate"]),
    ("parking", ["parking", "bike parking", "parking lot", "parking gate"]),
    ("main gate", ["main gate", "campus gate", "bus stop", "main gate security"]),
    ("block a", ["block a", "block a 1st floor", "block a corridor", "lecture hall block a"]),
    ("courtyard", ["courtyard", "quad", "garden", "central courtyard benches"]),
]

PREPOSITIONS_LOST = ["probably left near", "dropped near", "forgot at", "left around", "last seen at"]
PREPOSITIONS_FOUND = ["found outside", "picked up near", "found inside", "spotted at", "turned in from"]


def _format_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def _introduce_typo(word: str, rng: random.Random) -> str:
    if len(word) <= 4:
        return word
    idx = rng.randint(1, len(word) - 2)
    return word[:idx] + word[idx + 1 :]


def _make_easy_pair(rng: random.Random, is_match: bool) -> Dict[str, str]:
    base_dt = datetime(2026, 11, 1, 8, 0) + timedelta(
        days=rng.randint(0, 40), hours=rng.randint(0, 14), minutes=rng.choice([0, 15, 30, 45])
    )
    item_a, syns_a, dets_a = rng.choice(ITEMS)
    col_a, _ = rng.choice(COLOURS)
    loc_a, _ = rng.choice(LOCATIONS)
    det_a = rng.choice(dets_a)

    lost_desc = f"{col_a.title()} {item_a}, {det_a}, {rng.choice(PREPOSITIONS_LOST)} the {loc_a}."

    if is_match:
        found_dt = base_dt + timedelta(hours=rng.uniform(0.25, 8.0))
        found_desc = f"{col_a.title()} {item_a} {det_a} {rng.choice(PREPOSITIONS_FOUND)} the {loc_a}."
        return {
            "label": "1",
            "lost_category": item_a,
            "lost_description": lost_desc,
            "lost_colour": col_a,
            "lost_location": f"near {loc_a}",
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_a,
            "found_description": found_desc,
            "found_colour": col_a,
            "found_location": f"outside {loc_a}",
            "found_datetime": _format_dt(found_dt),
        }

    # Clearly different item, color, location, and far-off date
    item_b, _, dets_b = rng.choice([it for it in ITEMS if it[0] != item_a])
    col_b, _ = rng.choice([c for c in COLOURS if c[0] != col_a])
    loc_b, _ = rng.choice([l for l in LOCATIONS if l[0] != loc_a])
    det_b = rng.choice(dets_b)
    found_dt = base_dt + timedelta(days=rng.randint(4, 14), hours=rng.randint(1, 12))
    found_desc = f"{col_b.title()} {item_b} {det_b} {rng.choice(PREPOSITIONS_FOUND)} the {loc_b}."
    return {
        "label": "0",
        "lost_category": item_a,
        "lost_description": lost_desc,
        "lost_colour": col_a,
        "lost_location": f"near {loc_a}",
        "lost_datetime": _format_dt(base_dt),
        "found_category": item_b,
        "found_description": found_desc,
        "found_colour": col_b,
        "found_location": f"at {loc_b}",
        "found_datetime": _format_dt(found_dt),
    }


def _make_moderate_pair(rng: random.Random, is_match: bool) -> Dict[str, str]:
    base_dt = datetime(2026, 11, 1, 8, 0) + timedelta(
        days=rng.randint(0, 40), hours=rng.randint(0, 14), minutes=rng.choice([0, 10, 20, 40])
    )
    item_a, syns_a, dets_a = rng.choice(ITEMS)
    col_a_base, col_a_vars = rng.choice(COLOURS)
    loc_a_base, loc_a_vars = rng.choice(LOCATIONS)
    det_a1, det_a2 = rng.sample(dets_a, 2)

    lost_col = rng.choice(col_a_vars)
    lost_loc = rng.choice(loc_a_vars)
    lost_desc = f"{lost_col} {item_a}, {det_a1}, {rng.choice(PREPOSITIONS_LOST)} {lost_loc}."

    if is_match:
        if rng.random() < 0.22:
            # Sparse free-text match with 1-2 omitted optional fields & unseen open nouns
            noun_a, _ = rng.choice(OPEN_NOUN_ITEMS)
            col_a, col_vars = rng.choice(COLOURS)
            loc_a, loc_vars = rng.choice(LOCATIONS)
            use_col = rng.choice(col_vars) if rng.random() > 0.45 else ""
            use_loc = rng.choice(loc_vars) if rng.random() > 0.30 else ""
            use_dt = rng.random() > 0.50
            found_dt = base_dt + timedelta(hours=rng.uniform(0.5, 18.0))
            col_txt = f"{use_col} " if use_col else ""
            loc_lost_txt = f" near {use_loc}" if use_loc else ""
            loc_found_txt = f" near {use_loc}" if use_loc else ""
            return {
                "label": "1",
                "lost_category": "",
                "lost_description": f"i lost a {col_txt}{noun_a}{loc_lost_txt}".strip(),
                "lost_colour": use_col,
                "lost_location": use_loc,
                "lost_datetime": _format_dt(base_dt) if use_dt else "",
                "found_category": "",
                "found_description": f"i found a {col_txt}{noun_a}{loc_found_txt}".strip(),
                "found_colour": use_col,
                "found_location": use_loc,
                "found_datetime": _format_dt(found_dt) if use_dt else "",
            }

        found_col = rng.choice(col_a_vars) if rng.random() > 0.2 else ""
        found_loc = rng.choice(loc_a_vars)
        found_cat = item_a if rng.random() > 0.25 else syns_a[0]
        # Slightly altered wording / partial overlap
        det_words = det_a1.split()
        partial_det = " ".join(det_words[: max(2, len(det_words) - 1)])
        if rng.random() < 0.35:
            partial_det = f"{partial_det} {det_a2.split()[0]}"
        found_dt = base_dt + timedelta(hours=rng.uniform(0.5, 42.0))
        found_dt_str = _format_dt(found_dt) if rng.random() > 0.15 else ""
        found_desc = f"{found_col or 'Item'} {found_cat} {partial_det} {rng.choice(PREPOSITIONS_FOUND)} {found_loc}."
        return {
            "label": "1",
            "lost_category": item_a,
            "lost_description": lost_desc,
            "lost_colour": lost_col,
            "lost_location": lost_loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": found_cat,
            "found_description": found_desc,
            "found_colour": found_col,
            "found_location": found_loc,
            "found_datetime": found_dt_str,
        }

    # Moderate non-match: shares 1 or 2 signals (e.g., same location/time or same category/different place+color)
    mode = rng.choice(["same_loc_diff_item", "same_item_diff_loc_col", "same_col_diff_item"])
    if mode == "same_loc_diff_item":
        item_b, _, dets_b = rng.choice([it for it in ITEMS if it[0] != item_a])
        col_b, _ = rng.choice([c for c in COLOURS if c[0] != col_a_base])
        found_loc = rng.choice(loc_a_vars)
        found_dt = base_dt + timedelta(hours=rng.uniform(1.0, 18.0))
        found_desc = f"{col_b} {item_b} {rng.choice(dets_b)} {rng.choice(PREPOSITIONS_FOUND)} {found_loc}."
        return {
            "label": "0",
            "lost_category": item_a,
            "lost_description": lost_desc,
            "lost_colour": lost_col,
            "lost_location": lost_loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_b,
            "found_description": found_desc,
            "found_colour": col_b,
            "found_location": found_loc,
            "found_datetime": _format_dt(found_dt),
        }
    elif mode == "same_item_diff_loc_col":
        col_b, col_b_vars = rng.choice([c for c in COLOURS if c[0] != col_a_base])
        loc_b, loc_b_vars = rng.choice([l for l in LOCATIONS if l[0] != loc_a_base])
        found_col = rng.choice(col_b_vars)
        found_loc = rng.choice(loc_b_vars)
        found_dt = base_dt + timedelta(days=rng.randint(3, 10))
        found_desc = f"{found_col} {item_a} {det_a2} {rng.choice(PREPOSITIONS_FOUND)} {found_loc}."
        return {
            "label": "0",
            "lost_category": item_a,
            "lost_description": lost_desc,
            "lost_colour": lost_col,
            "lost_location": lost_loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_a,
            "found_description": found_desc,
            "found_colour": found_col,
            "found_location": found_loc,
            "found_datetime": _format_dt(found_dt),
        }
    else:
        item_b, _, dets_b = rng.choice([it for it in ITEMS if it[0] != item_a])
        loc_b, loc_b_vars = rng.choice([l for l in LOCATIONS if l[0] != loc_a_base])
        found_loc = rng.choice(loc_b_vars)
        found_dt = base_dt + timedelta(hours=rng.uniform(2.0, 36.0))
        found_desc = f"{lost_col} {item_b} {rng.choice(dets_b)} {rng.choice(PREPOSITIONS_FOUND)} {found_loc}."
        return {
            "label": "0",
            "lost_category": item_a,
            "lost_description": lost_desc,
            "lost_colour": lost_col,
            "lost_location": lost_loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_b,
            "found_description": found_desc,
            "found_colour": lost_col,
            "found_location": found_loc,
            "found_datetime": _format_dt(found_dt),
        }


def _make_hard_pair(rng: random.Random, is_match: bool) -> Dict[str, str]:
    base_dt = datetime(2026, 11, 1, 8, 0) + timedelta(
        days=rng.randint(0, 40), hours=rng.randint(0, 14), minutes=rng.choice([0, 15, 30, 45])
    )
    items_map = {name: (syns, dets) for name, syns, dets in ITEMS}

    if is_match:
        roll = rng.random()
        if roll < 0.18:
            # Unseen open-noun & chained-possessive match with missing optional fields
            noun_a, _ = rng.choice(OPEN_NOUN_ITEMS)
            host_a, _ = rng.choice(OPEN_NOUN_ITEMS)
            col_base, col_vars = rng.choice(COLOURS)
            loc_base, loc_vars = rng.choice(LOCATIONS)
            use_col = rng.choice(col_vars) if rng.random() > 0.55 else ""
            lost_loc_u = rng.choice(loc_vars) if rng.random() > 0.35 else ""
            found_loc_u = lost_loc_u if (lost_loc_u and rng.random() > 0.30) else ""
            use_dt = rng.random() > 0.55
            found_dt = base_dt + timedelta(hours=rng.uniform(0.5, 24.0))
            col_txt = f"{use_col} " if use_col else ""
            loc_lost_txt = f" near {lost_loc_u}" if lost_loc_u else ""
            loc_found_txt = f" near {found_loc_u}" if found_loc_u else ""
            if rng.random() < 0.5:
                lost_d = f"i lost a {col_txt}{host_a}'s {noun_a}{loc_lost_txt}".strip()
                found_d = f"i found a {col_txt}{host_a}'s {noun_a}{loc_found_txt}".strip()
            else:
                lost_d = f"i lost a {col_txt}{noun_a}{loc_lost_txt}".strip()
                found_d = f"i found a {col_txt}{noun_a}{loc_found_txt}".strip()
            return {
                "label": "1",
                "lost_category": "",
                "lost_description": lost_d,
                "lost_colour": use_col,
                "lost_location": lost_loc_u,
                "lost_datetime": _format_dt(base_dt) if use_dt else "",
                "found_category": "",
                "found_description": found_d,
                "found_colour": use_col,
                "found_location": found_loc_u,
                "found_datetime": _format_dt(found_dt) if use_dt else "",
            }

        if roll < 0.36:
            host, part_a, _ = rng.choice(POSSESSIVE_DECOYS)
            col_base, col_vars = rng.choice(COLOURS)
            loc_base, loc_vars = rng.choice(LOCATIONS)
            col = rng.choice(col_vars) if rng.random() > 0.35 else ""
            loc = rng.choice(loc_vars)
            found_dt = base_dt + timedelta(hours=rng.uniform(0.5, 24.0))
            messy_host = rng.choice([f"{host}'s", f"{host}s", host])
            return {
                "label": "1",
                "lost_category": "",
                "lost_description": f"i lost my {col} {messy_host} {part_a} in {loc}".replace("  ", " "),
                "lost_colour": col,
                "lost_location": loc,
                "lost_datetime": _format_dt(base_dt),
                "found_category": "",
                "found_description": f"found {col} {part_a} for {host} at {loc}".replace("  ", " "),
                "found_colour": col,
                "found_location": loc,
                "found_datetime": _format_dt(found_dt),
            }

        # Pick items with real synonyms or missing/noisy attributes
        candidates = [it for it in ITEMS if len(it[1]) > 1]
        item_a, syns_a, dets_a = rng.choice(candidates)
        col_a_base, col_a_vars = rng.choice(COLOURS)
        loc_a_base, loc_a_vars = rng.choice(LOCATIONS)

        lost_col = rng.choice(col_a_vars)
        found_col = rng.choice(col_a_vars) if rng.random() > 0.35 else ""
        lost_loc = rng.choice(loc_a_vars)
        found_loc = rng.choice(loc_a_vars) if rng.random() > 0.15 else ""
        found_syn = rng.choice([s for s in syns_a if s != item_a] or syns_a)

        det_1, det_2 = rng.sample(dets_a, 2)
        typo_syn = _introduce_typo(found_syn, rng) if rng.random() < 0.25 else found_syn

        lost_desc = f"{lost_col} {item_a}, {det_1}, probably near {lost_loc}"
        found_desc = f"{found_col} {typo_syn}, {det_2.split()[0]} style, {rng.choice(PREPOSITIONS_FOUND)} {found_loc or loc_a_base}"
        # Realistic delay (including slight 20 min clock offset occasionally)
        offset_h = rng.choice([-0.4, 1.5, 6.0, 24.0, 52.0, 80.0])
        found_dt = base_dt + timedelta(hours=offset_h)

        # Sometimes omit structured category/colour on one side so fallback/neutral is tested
        lost_cat_field = item_a if rng.random() > 0.25 else ""
        found_cat_field = found_syn if rng.random() > 0.25 else ""

        return {
            "label": "1",
            "lost_category": lost_cat_field,
            "lost_description": lost_desc.strip(),
            "lost_colour": lost_col if rng.random() > 0.2 else "",
            "lost_location": lost_loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": found_cat_field,
            "found_description": found_desc.strip(),
            "found_colour": found_col,
            "found_location": found_loc,
            "found_datetime": _format_dt(found_dt) if rng.random() > 0.15 else "",
        }

    # Hard negative traps!
    trap_type = rng.choice([
        "same_color_loc_time_diff_cat",
        "found_before_lost_timeline",
        "opposite_color_same_item_loc",
        "same_cat_far_loc_far_time",
        "possessive_part_decoy",
        "sparse_location_contradiction",
    ])

    if trap_type == "sparse_location_contradiction":
        noun_a, _ = rng.choice(OPEN_NOUN_ITEMS)
        host_a, _ = rng.choice(OPEN_NOUN_ITEMS)
        loc_base, loc_vars = rng.choice(LOCATIONS)
        loc_lost = rng.choice(loc_vars)
        loc_found = rng.choice(EXTERNAL_PLACES)
        return {
            "label": "0",
            "lost_category": "",
            "lost_description": f"i lost a {host_a}'s {noun_a} in {loc_lost}",
            "lost_colour": "",
            "lost_location": loc_lost,
            "lost_datetime": "",
            "found_category": "",
            "found_description": f"i found a {noun_a} in {loc_found}",
            "found_colour": "",
            "found_location": loc_found,
            "found_datetime": "",
        }

    if trap_type == "possessive_part_decoy":
        host, part_a, part_b = rng.choice(POSSESSIVE_DECOYS)
        if rng.random() < 0.5:
            part_a, part_b = part_b, part_a
        col_base, col_vars = rng.choice(COLOURS)
        loc_base, loc_vars = rng.choice(LOCATIONS)
        col = rng.choice(col_vars) if rng.random() > 0.35 else ""
        loc = rng.choice(loc_vars)
        found_dt = base_dt + timedelta(hours=rng.uniform(0.25, 4.0))
        messy_host = rng.choice([f"{host}'s", f"{host}s"])
        return {
            "label": "0",
            "lost_category": "",
            "lost_description": f"i lost my {col} {messy_host} {part_a} in {loc}".replace("  ", " "),
            "lost_colour": col,
            "lost_location": loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": "",
            "found_description": f"i found a {col} {host}'s {part_b} in {loc}".replace("  ", " "),
            "found_colour": col,
            "found_location": loc,
            "found_datetime": _format_dt(found_dt),
        }

    if trap_type == "same_color_loc_time_diff_cat":
        cat_a, cat_b = rng.choice(TRAP_PAIRS)
        if rng.random() < 0.5:
            cat_a, cat_b = cat_b, cat_a
        col_base, col_vars = rng.choice(COLOURS)
        loc_base, loc_vars = rng.choice(LOCATIONS)
        col = rng.choice(col_vars)
        loc = rng.choice(loc_vars)
        det_a = rng.choice(items_map[cat_a][1])
        det_b = rng.choice(items_map[cat_b][1])
        found_dt = base_dt + timedelta(hours=rng.uniform(0.3, 3.0))
        return {
            "label": "0",
            "lost_category": cat_a,
            "lost_description": f"{col} {cat_a} {det_a} near {loc}",
            "lost_colour": col,
            "lost_location": loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": cat_b,
            "found_description": f"{col} {cat_b} {det_b} outside {loc}",
            "found_colour": col,
            "found_location": loc,
            "found_datetime": _format_dt(found_dt),
        }

    if trap_type == "found_before_lost_timeline":
        item_a, _, dets_a = rng.choice(ITEMS)
        col_base, col_vars = rng.choice(COLOURS)
        loc_base, loc_vars = rng.choice(LOCATIONS)
        col = rng.choice(col_vars)
        loc = rng.choice(loc_vars)
        det = rng.choice(dets_a)
        # Found 8 to 72 hours BEFORE it was even lost!
        found_dt = base_dt - timedelta(hours=rng.uniform(8.0, 72.0))
        return {
            "label": "0",
            "lost_category": item_a,
            "lost_description": f"{col} {item_a} {det} near {loc}",
            "lost_colour": col,
            "lost_location": loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_a,
            "found_description": f"{col} {item_a} {det} found at {loc}",
            "found_colour": col,
            "found_location": loc,
            "found_datetime": _format_dt(found_dt),
        }

    if trap_type == "opposite_color_same_item_loc":
        item_a, _, dets_a = rng.choice(ITEMS)
        col_a_base, col_a_vars = rng.choice(COLOURS)
        col_b_base, col_b_vars = rng.choice([c for c in COLOURS if c[0] != col_a_base])
        loc_base, loc_vars = rng.choice(LOCATIONS)
        col_a = rng.choice(col_a_vars)
        col_b = rng.choice(col_b_vars)
        loc = rng.choice(loc_vars)
        det = rng.choice(dets_a)
        found_dt = base_dt + timedelta(hours=rng.uniform(0.5, 4.0))
        return {
            "label": "0",
            "lost_category": item_a,
            "lost_description": f"{col_a} {item_a} {det} near {loc}",
            "lost_colour": col_a,
            "lost_location": loc,
            "lost_datetime": _format_dt(base_dt),
            "found_category": item_a,
            "found_description": f"{col_b} {item_a} {det} outside {loc}",
            "found_colour": col_b,
            "found_location": loc,
            "found_datetime": _format_dt(found_dt),
        }

    # same_cat_far_loc_far_time
    item_a, _, dets_a = rng.choice(ITEMS)
    col_a_base, col_a_vars = rng.choice(COLOURS)
    loc_a_base, loc_a_vars = rng.choice(LOCATIONS)
    loc_b_base, loc_b_vars = rng.choice([l for l in LOCATIONS if l[0] != loc_a_base])
    col = rng.choice(col_a_vars)
    found_dt = base_dt + timedelta(days=rng.randint(8, 20))
    return {
        "label": "0",
        "lost_category": item_a,
        "lost_description": f"{col} {item_a} {rng.choice(dets_a)} near {rng.choice(loc_a_vars)}",
        "lost_colour": col,
        "lost_location": rng.choice(loc_a_vars),
        "lost_datetime": _format_dt(base_dt),
        "found_category": item_a,
        "found_description": f"{col} {item_a} {rng.choice(dets_a)} at {rng.choice(loc_b_vars)}",
        "found_colour": col,
        "found_location": rng.choice(loc_b_vars),
        "found_datetime": _format_dt(found_dt),
    }


def generate_tier(difficulty: str, count: int, seed: int) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    half = count // 2
    rows: List[Dict[str, str]] = []
    maker = {
        "easy": _make_easy_pair,
        "moderate": _make_moderate_pair,
        "hard": _make_hard_pair,
    }[difficulty]

    for i in range(half):
        rows.append(maker(rng, True))
        rows.append(maker(rng, False))

    rng.shuffle(rows)
    for idx, row in enumerate(rows, start=1):
        row["pair_id"] = f"{difficulty}_{idx:04d}"
        row["difficulty"] = difficulty
    return rows


def save_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    fieldnames = [
        "pair_id",
        "difficulty",
        "label",
        "lost_category",
        "lost_description",
        "lost_colour",
        "lost_location",
        "lost_datetime",
        "found_category",
        "found_description",
        "found_colour",
        "found_location",
        "found_datetime",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    specs = [("easy", 1000, 101), ("moderate", 1000, 202), ("hard", 1000, 303)]
    for difficulty, count, seed in specs:
        rows = generate_tier(difficulty, count, seed)
        out_path = DATA_DIR / f"{difficulty}.csv"
        save_csv(out_path, rows)
        pos = sum(1 for r in rows if r["label"] == "1")
        neg = len(rows) - pos
        print(f"Generated {out_path.name}: total={len(rows)} (match={pos}, no_match={neg})")


if __name__ == "__main__":
    main()

"""Pure-Python feature similarity engine for Lost & Found report pairs.

Converts two Lost & Found reports (structured dicts or free-text strings)
into 5 normalized similarity scores in [0.0, 1.0]:
  1. Item category similarity
  2. Description similarity (corpus-learned TF-IDF + char n-gram cosine)
  3. Colour similarity
  4. Location similarity
  5. Date/time similarity
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .typo_net import DEFAULT_TARGET_WORDS, TypoCorrectionNet
from .validity_net import ValidityNet

INPUT_FEATURE_NAMES: List[str] = [
    "Item category similarity",
    "Description similarity",
    "Colour similarity",
    "Location similarity",
    "Date/time similarity",
]

_DESC_STOPWORDS = {
    "a", "an", "the", "is", "was", "are", "were", "be", "been",
    "it", "its", "my", "our", "your", "i", "we", "someone", "some",
    "to", "of", "and", "or", "in", "on", "at", "by", "for", "with",
    "near", "outside", "inside", "around", "probably", "maybe",
    "possibly", "left", "forgot", "dropped", "lost", "found",
    "item", "thing", "object", "something", "looks", "like",
}

_LOC_STOPWORDS = {
    "a", "an", "the", "at", "in", "on", "by", "near", "outside",
    "inside", "behind", "beside", "next", "to", "of", "around",
    "front", "area", "side", "spot", "just",
}

# Canonical category mapping -> (canonical_item, semantic_group)
_CATEGORY_TABLE: Dict[str, Tuple[str, str]] = {
    "water bottle": ("water bottle", "drinkware"),
    "water can": ("water bottle", "drinkware"),
    "bottle": ("water bottle", "drinkware"),
    "flask": ("flask", "drinkware"),
    "thermos": ("flask", "drinkware"),
    "tumbler": ("tumbler", "drinkware"),
    "sipper": ("water bottle", "drinkware"),
    "mug": ("mug", "drinkware"),
    "phone": ("phone", "mobile_tech"),
    "smartphone": ("phone", "mobile_tech"),
    "mobile": ("phone", "mobile_tech"),
    "iphone": ("phone", "mobile_tech"),
    "android": ("phone", "mobile_tech"),
    "earbuds": ("earbuds", "audio"),
    "airpods": ("earbuds", "audio"),
    "earphones": ("earbuds", "audio"),
    "headphones": ("headphones", "audio"),
    "headset": ("headphones", "audio"),
    "wallet": ("wallet", "pocket_carry"),
    "purse": ("purse", "pocket_carry"),
    "cardholder": ("wallet", "pocket_carry"),
    "keys": ("keys", "keys_access"),
    "key": ("keys", "keys_access"),
    "keychain": ("keys", "keys_access"),
    "id card": ("id card", "cards"),
    "student id": ("id card", "cards"),
    "badge": ("id card", "cards"),
    "smart card": ("id card", "cards"),
    "metro card": ("id card", "cards"),
    "backpack": ("backpack", "bags"),
    "bag": ("backpack", "bags"),
    "rucksack": ("backpack", "bags"),
    "satchel": ("bag", "bags"),
    "tote": ("bag", "bags"),
    "laptop": ("laptop", "computing"),
    "macbook": ("laptop", "computing"),
    "tablet": ("tablet", "computing"),
    "ipad": ("tablet", "computing"),
    "ram": ("ram", "memory_part"),
    "memory": ("ram", "memory_part"),
    "ram stick": ("ram", "memory_part"),
    "ssd": ("ssd", "storage_part"),
    "hard drive": ("ssd", "storage_part"),
    "battery": ("battery", "power_part"),
    "keyboard": ("keyboard", "peripheral_part"),
    "mouse": ("mouse", "peripheral_part"),
    "motherboard": ("motherboard", "internal_part"),
    "cover": ("cover", "protective_cover"),
    "case": ("cover", "protective_cover"),
    "sleeve": ("cover", "protective_cover"),
    "shell": ("cover", "protective_cover"),
    "screen protector": ("screen protector", "screen_guard"),
    "tempered glass": ("screen protector", "screen_guard"),
    "strap": ("strap", "accessory_part"),
    "cap": ("lid", "lid_part"),
    "lid": ("lid", "lid_part"),
    "part": ("generic_part", "generic_part"),
    "component": ("generic_part", "generic_part"),
    "piece": ("generic_part", "generic_part"),
    "charger": ("charger", "power_cables"),
    "adapter": ("charger", "power_cables"),
    "charging brick": ("charger", "power_cables"),
    "cable": ("cable", "power_cables"),
    "powerbank": ("powerbank", "other_tech"),
    "power bank": ("powerbank", "other_tech"),
    "watch": ("watch", "wearables"),
    "smartwatch": ("watch", "wearables"),
    "glasses": ("glasses", "eyewear"),
    "spectacles": ("glasses", "eyewear"),
    "sunglasses": ("sunglasses", "eyewear"),
    "umbrella": ("umbrella", "rain_gear"),
    "calculator": ("calculator", "study_tools"),
    "notebook": ("notebook", "books_paper"),
    "book": ("book", "books_paper"),
    "textbook": ("book", "books_paper"),
    "jacket": ("jacket", "outerwear"),
    "hoodie": ("hoodie", "outerwear"),
    "sweater": ("sweater", "outerwear"),
    "lunchbox": ("lunchbox", "containers"),
    "lunch box": ("lunchbox", "containers"),
    "tiffin": ("lunchbox", "containers"),
    "box": ("box", "containers"),
    "pencil case": ("pouch", "containers"),
    "pouch": ("pouch", "containers"),
    "usb drive": ("usb drive", "storage"),
    "pendrive": ("usb drive", "storage"),
    "flash drive": ("usb drive", "storage"),
    "helmet": ("helmet", "riding_gear"),
    "pen": ("pen", "stationery"),
}

# Colour -> (canonical_colour, colour_family)
_COLOUR_TABLE: Dict[str, Tuple[str, str]] = {
    "black": ("black", "dark"),
    "charcoal": ("charcoal", "dark"),
    "jet black": ("black", "dark"),
    "dark": ("dark", "dark"),
    "white": ("white", "light"),
    "cream": ("cream", "light"),
    "ivory": ("cream", "light"),
    "off-white": ("cream", "light"),
    "beige": ("beige", "light"),
    "silver": ("silver", "metallic"),
    "grey": ("gray", "metallic"),
    "gray": ("gray", "metallic"),
    "metallic": ("silver", "metallic"),
    "steel": ("silver", "metallic"),
    "blue": ("blue", "blue"),
    "navy": ("navy", "blue"),
    "dark blue": ("navy", "blue"),
    "sky blue": ("sky blue", "blue"),
    "cyan": ("cyan", "blue"),
    "teal": ("teal", "blue"),
    "red": ("red", "red"),
    "crimson": ("crimson", "red"),
    "maroon": ("maroon", "red"),
    "burgundy": ("maroon", "red"),
    "green": ("green", "green"),
    "olive": ("olive", "green"),
    "dark green": ("olive", "green"),
    "mint": ("mint", "green"),
    "yellow": ("yellow", "yellow_gold"),
    "gold": ("gold", "yellow_gold"),
    "mustard": ("yellow", "yellow_gold"),
    "orange": ("orange", "warm"),
    "peach": ("orange", "warm"),
    "pink": ("pink", "pink_purple"),
    "rose": ("pink", "pink_purple"),
    "purple": ("purple", "pink_purple"),
    "violet": ("purple", "pink_purple"),
    "lavender": ("lavender", "pink_purple"),
    "brown": ("brown", "brown"),
    "tan": ("tan", "brown"),
    "khaki": ("tan", "brown"),
    "transparent": ("transparent", "clear"),
    "clear": ("transparent", "clear"),
}

_LOC_SYNONYMS: Dict[str, str] = {
    "canteen": "cafeteria",
    "mess": "cafeteria",
    "food court": "cafeteria",
    "washroom": "restroom",
    "toilet": "restroom",
    "dorm": "hostel",
    "auditorium": "audi",
    "lecture hall": "hall",
    "main gate": "gate",
    "bus stop": "busstop",
    "2nd": "second",
    "1st": "first",
    "3rd": "third",
    "flr": "floor",
}

_KNOWN_PLACE_WORDS = (
    "library", "cafeteria", "canteen", "food court", "lab", "laboratory",
    "auditorium", "audi", "gym", "hostel", "dorm", "parking", "gate",
    "classroom", "lecture hall", "corridor", "bus stop", "ground",
    "office", "restroom", "washroom", "staircase", "block a", "block b",
    "block c", "main building", "admin", "quad", "courtyard", "workshop",
    "studio", "garden", "reception", "lobby", "metro", "station", "seminar hall",
)

_FLOOR_RE = re.compile(
    r"\b(ground|first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:floor|flr)\b"
)

_FLOOR_NORMALIZE = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
}

_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d",
    "%d-%m-%Y %H:%M",
    "%d/%m/%Y %H:%M",
)


def _normalize_spelling(tok: str) -> str:
    """Normalize common US/UK spelling variants like -ise/-ize."""
    if len(tok) >= 5:
        for suffix_src, suffix_dst in (
            ("isation", "ization"),
            ("ising", "izing"),
            ("ised", "ized"),
            ("ise", "ize"),
        ):
            if tok.endswith(suffix_src):
                return tok[: -len(suffix_src)] + suffix_dst
    return tok


def tokenize(text: str, stopwords: Optional[set[str]] = None) -> List[str]:
    """Lowercase, strip punctuation, normalize -ise/-ize, and filter stopwords."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [_normalize_spelling(tok) for tok in cleaned.split() if tok]
    if stopwords:
        filtered = [tok for tok in tokens if tok not in stopwords]
        return filtered if filtered else tokens
    return tokens


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    """Build character n-gram counts from normalized alphanumeric text."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return Counter()
    if len(cleaned) < n:
        return Counter({cleaned: 1})
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def cosine_from_dicts(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """Compute cosine similarity between two sparse dicts with 0/0 guard."""
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
    norm_a = math.sqrt(sum(val * val for val in vec_a.values()))
    norm_b = math.sqrt(sum(val * val for val in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _match_ordered_phrases(
    text_lower: str, phrases: Iterable[str]
) -> List[Tuple[int, str]]:
    """Find non-overlapping phrase matches ordered left-to-right."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text_lower)
    padded = f" {cleaned} "
    occupied = [False] * len(padded)
    found: List[Tuple[int, str]] = []
    for phrase in sorted(phrases, key=len, reverse=True):
        target = f" {phrase} "
        start = 0
        while True:
            idx = padded.find(target, start)
            if idx == -1:
                break
            span_start = idx + 1
            span_end = span_start + len(phrase)
            if not any(occupied[span_start:span_end]):
                for k in range(span_start, span_end):
                    occupied[k] = True
                found.append((span_start, phrase))
            start = idx + 1
    found.sort(key=lambda item: item[0])
    return found


def _match_phrases(text_lower: str, phrases: Iterable[str]) -> List[str]:
    """Return matching phrases ordered longest-first to catch multi-word names."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text_lower)
    padded = f" {cleaned} "
    hits: List[str] = []
    for phrase in sorted(phrases, key=len, reverse=True):
        if f" {phrase} " in padded:
            hits.append(phrase)
    return hits


def _extract_subject_clause(text_lower: str) -> str:
    """Isolate the main item clause before descriptions, 'with', or location tails."""
    norm = text_lower.replace("’", "'")
    # Cut at comma first (e.g. "Phone, silicone protective case, forgot at gym")
    head = norm.split(",", 1)[0]
    # Cut before 'with' or location/action prepositions
    head = re.split(
        r"\b(?:with|near|outside|inside|behind|around|probably|maybe|left|forgot|dropped|spotted|turned\s+in|picked\s+up)\b",
        head,
        maxsplit=1,
    )[0]
    # Cut before 'in/at/on/by/from <place/floor/date>'
    head = re.split(
        r"\b(?:in|at|on|by|from)\s+(?:the\s+|first|second|third|ground|1st|2nd|3rd|[a-z0-9]+)",
        head,
        maxsplit=1,
    )[0]
    return head.strip()


_OPEN_NOUN_SKIP = _DESC_STOPWORDS | set(_COLOUR_TABLE.keys()) | {
    "missing", "broken", "cracked", "damaged", "old", "new", "small",
    "big", "large", "tiny", "mini", "slim", "heavy", "light", "good",
    "bad", "cheap", "expensive", "empty", "full", "used", "clean",
    "dirty", "wireless", "wired", "digital", "portable", "foldable",
    "gb", "mb", "tb", "ml", "kg", "inch", "inches", "cm", "mm", "one", "two",
    "three", "four", "five", "1", "2", "3", "4", "5", "6", "7", "8", "16", "32", "64",
}


_QWERTY_POS: Dict[str, Tuple[float, float]] = {
    **{c: (float(i), 0.0) for i, c in enumerate("qwertyuiop")},
    **{c: (float(i) + 0.3, 1.0) for i, c in enumerate("asdfghjkl")},
    **{c: (float(i) + 0.8, 2.0) for i, c in enumerate("zxcvbnm")},
}

_PHONETIC_FIRST_PAIRS = {frozenset(("c", "k")), frozenset(("f", "p")), frozenset(("c", "s"))}


def _sub_cost(c1: str, c2: str) -> float:
    if c1 == c2:
        return 0.0
    p1, p2 = _QWERTY_POS.get(c1), _QWERTY_POS.get(c2)
    if p1 and p2:
        dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        if dist <= 1.5:
            return 0.35   # adjacent key slip (e.g. s<->a, e<->r)
        if dist <= 2.5:
            return 0.75
        return 1.80       # far apart keys (e.g. a<->z)
    return 1.0


def _keyboard_typo_distance(a: str, b: str) -> float:
    """Weighted Damerau-Levenshtein distance with first-letter guard and QWERTY costs."""
    a, b = _normalize_spelling(a), _normalize_spelling(b)
    if a == b:
        return 0.0
    if not a or not b:
        return float(max(len(a), len(b)))

    la, lb = len(a), len(b)
    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = float(i)
    for j in range(lb + 1):
        dp[0][j] = float(j)

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost_sub = _sub_cost(a[i - 1], b[j - 1])
            dp[i][j] = min(
                dp[i - 1][j] + 0.85,          # deletion
                dp[i][j - 1] + 0.85,          # insertion
                dp[i - 1][j - 1] + cost_sub,  # substitution
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 0.30)  # adjacent swap

    dist = dp[la][lb]
    if a[0] != b[0]:
        if frozenset((a[0], b[0])) in _PHONETIC_FIRST_PAIRS:
            dist += 0.40
        else:
            dist += 1.25  # strong first-letter mismatch penalty (blocks water -> sweater)
    return dist


def _best_typo_match(tok: str, candidates: Iterable[str]) -> Optional[str]:
    """Return closest candidate only if keyboard-aware edit cost is genuinely small."""
    best_cand: Optional[str] = None
    best_ratio = 999.0
    for cand in candidates:
        if abs(len(tok) - len(cand)) > 2:
            continue
        dist = _keyboard_typo_distance(tok, cand)
        norm_dist = dist / max(len(tok), len(cand))
        if norm_dist <= 0.25 and norm_dist < best_ratio:
            best_ratio = norm_dist
            best_cand = cand
    return best_cand


def _open_head_noun(phrase: str) -> str:
    """Fallback noun extractor for any unseen item word (e.g. 'tv', 'capacitor', 'speaker')."""
    toks = [
        t for t in tokenize(phrase)
        if t not in _OPEN_NOUN_SKIP and not t.isdigit() and len(t) >= 2
    ]
    if not toks:
        return ""
    noun = toks[-1]
    if (
        len(noun) > 3
        and noun.endswith("s")
        and not noun.endswith(("ss", "us", "is"))
        and noun not in {"lens", "keys", "glasses", "sunglasses"}
    ):
        # Light plural singularization for unseen words ("speakers" -> "speaker")
        if noun[:-1] not in _OPEN_NOUN_SKIP:
            return noun[:-1]
    return noun


def _extract_category_from_text(text_lower: str) -> str:
    """Extract true head item, respecting chained X's Y possessives, Y of X, typos, and open nouns."""
    clause = _extract_subject_clause(text_lower) or text_lower.replace("’", "'")

    # 1. Possessive "A's B's Y" or "X's Y" -> slice after the LAST possessive marker
    poss_matches = list(re.finditer(r"\b[a-z0-9]+(?:'s|')\s+", clause))
    if poss_matches:
        tail = clause[poss_matches[-1].end() :].strip()
        tail_hits = _match_ordered_phrases(tail, _CATEGORY_TABLE.keys())
        if tail_hits:
            return tail_hits[-1][1]
        open_tail = _open_head_noun(tail)
        if open_tail:
            return open_tail

    # 2. "Y of X" / "Y for X" -> prefer Y (the head noun before of/for)
    of_match = re.match(r"(.+?)\s+\b(?:of|for)\b\s+.+", clause)
    if of_match:
        head_part = of_match.group(1).strip()
        head_hits = _match_ordered_phrases(head_part, _CATEGORY_TABLE.keys())
        if head_hits:
            return head_hits[-1][1]
        open_head = _open_head_noun(head_part)
        if open_head:
            return open_head

    # 3. Direct noun phrase (rightmost category noun wins, e.g. "laptop cover" -> "cover")
    clause_hits = _match_ordered_phrases(clause, _CATEGORY_TABLE.keys())
    if clause_hits:
        return clause_hits[-1][1]

    # 4. Handle missing-apostrophe possessives ("laptops 8 gb ram") & typos ("botle", "lapotp")
    single_keys = [k for k in _CATEGORY_TABLE.keys() if " " not in k and len(k) >= 5]
    toks = [t for t in tokenize(clause) if t not in _OPEN_NOUN_SKIP]
    fuzzy_hits: List[str] = []
    for tok in toks:
        if tok in _CATEGORY_TABLE:
            fuzzy_hits.append(tok)
        elif tok.endswith("s") and tok[:-1] in _CATEGORY_TABLE:
            fuzzy_hits.append(tok[:-1])
        elif len(tok) >= 5:
            close = _best_typo_match(tok, single_keys)
            if close:
                fuzzy_hits.append(close)
    if fuzzy_hits:
        return fuzzy_hits[-1]

    # 5. Open fallback for ANY unseen noun ("tv", "capacitor", "speaker", "tripod", ...)
    open_noun = _open_head_noun(clause)
    if open_noun:
        return open_noun

    # 6. Last resort across full text
    full_hits = _match_ordered_phrases(text_lower, _CATEGORY_TABLE.keys())
    return full_hits[0][1] if full_hits else ""


def parse_datetime(value: str) -> Optional[datetime]:
    """Parse common date/time formats safely."""
    raw = (value or "").strip()
    if not raw:
        return None
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


_CLEAN_KNOWN_WORDS: set[str] = (
    set(_DESC_STOPWORDS)
    | set(_LOC_STOPWORDS)
    | set(_OPEN_NOUN_SKIP)
    | set(DEFAULT_TARGET_WORDS)
    | {
        tok
        for phrase in list(_CATEGORY_TABLE.keys())
        + list(_COLOUR_TABLE.keys())
        + list(_KNOWN_PLACE_WORDS)
        for tok in phrase.split()
    }
    | {
        "university", "college", "campus", "school", "institute", "block",
        "hall", "room", "mother", "board", "style", "picked", "spotted",
        "turned", "reading", "steps", "counter", "locker", "complex",
        "seminar", "central", "benches", "security", "annex", "science",
        "engineering", "north", "south", "east", "west", "city", "bus",
        "stand", "railway", "station", "probably", "outside", "inside",
    }
)


_VALID_2LETTER_ITEMS = {"tv", "pc", "id"}


class FeatureEngine:
    """Extracts 5 normalized similarity features [0..1] from Lost & Found reports."""

    def __init__(
        self,
        idf: Optional[Dict[str, float]] = None,
        typo_net: Optional[TypoCorrectionNet] = None,
        enable_typo_net: bool = True,
        validity_net: Optional[ValidityNet] = None,
        enable_validity_net: bool = True,
    ) -> None:
        self.idf: Dict[str, float] = dict(idf) if idf else {}
        self.doc_count: int = 0
        self.df: Dict[str, int] = {}
        if typo_net is not None:
            self.typo_net: Optional[TypoCorrectionNet] = typo_net
        elif enable_typo_net:
            self.typo_net = TypoCorrectionNet.load_default()
        else:
            self.typo_net = None
        if validity_net is not None:
            self.validity_net: Optional[ValidityNet] = validity_net
        elif enable_validity_net:
            self.validity_net = ValidityNet.load_default()
        else:
            self.validity_net = None
        self._typo_cache: Dict[str, Optional[Tuple[str, float]]] = {}
        self._validity_cache: Dict[str, float] = {}

    def correct_text(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Run pre-feature TypoCorrectionNet on unknown tokens with safety gates."""
        if not text or self.typo_net is None:
            return text, []

        fixes: List[Dict[str, Any]] = []
        parts: List[str] = []
        last = 0

        for match in re.finditer(r"[A-Za-z]+", text):
            start, end = match.span()
            word = match.group(0)
            lw = word.lower()
            parts.append(text[last:start])
            last = end

            # Leave possessive suffix 's untouched (e.g. "laptop's")
            is_possessive_s = start > 0 and text[start - 1] in ("'", "’") and lw == "s"
            if (
                is_possessive_s
                or len(lw) < 4
                or lw in _CLEAN_KNOWN_WORDS
                or (lw.endswith("s") and lw[:-1] in _CLEAN_KNOWN_WORDS)
            ):
                parts.append(word)
                continue

            if lw not in self._typo_cache:
                pred, conf = self.typo_net.predict_word(lw)
                first_ok = (lw[0] == pred[0]) or (
                    frozenset((lw[0], pred[0])) in _PHONETIC_FIRST_PAIRS
                )
                norm_dist = _keyboard_typo_distance(lw, pred) / max(len(lw), len(pred))
                if (
                    pred != lw
                    and conf >= max(0.75, self.typo_net.confidence_threshold)
                    and first_ok
                    and norm_dist <= 0.42
                ):
                    self._typo_cache[lw] = (pred, conf)
                else:
                    self._typo_cache[lw] = None

            cached = self._typo_cache[lw]
            if cached is not None:
                pred, conf = cached
                parts.append(pred)
                fixes.append({"from": word, "to": pred, "confidence": round(conf, 4)})
            else:
                parts.append(word)

        parts.append(text[last:])
        return "".join(parts), fixes

    @staticmethod
    def _extract_raw_text(report: Any) -> str:
        if isinstance(report, str):
            return report
        if isinstance(report, dict):
            return " ".join(
                str(report.get(k) or "")
                for k in ("raw_text", "text", "description", "category", "colour", "color", "location")
            ).strip()
        return ""

    def inspect_typo_tokens(
        self, lost_report: Any, found_report: Any, feat_details: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Build full 128->64->K neural traces for Typo Net tokens in a report pair."""
        if self.typo_net is None:
            return []

        traces: List[Dict[str, Any]] = []
        seen: set[Tuple[str, str]] = set()
        raw_texts = {
            "lost": self._extract_raw_text(lost_report),
            "found": self._extract_raw_text(found_report),
        }

        for side in ("lost", "found"):
            text = raw_texts[side]
            for match in re.finditer(r"[A-Za-z]+", text):
                start = match.start()
                word = match.group(0)
                lw = word.lower()
                is_possessive_s = start > 0 and text[start - 1] in ("'", "’") and lw == "s"
                if (
                    is_possessive_s
                    or len(lw) < 4
                    or lw in _CLEAN_KNOWN_WORDS
                    or (lw.endswith("s") and lw[:-1] in _CLEAN_KNOWN_WORDS)
                ):
                    continue
                if (side, lw) in seen:
                    continue
                seen.add((side, lw))

                trace = self.typo_net.inspect_word(word)
                out = trace["output_neuron"]
                pred = out["target_word"]
                conf = float(out["probability"])
                thresh = max(0.75, self.typo_net.confidence_threshold)
                first_ok = (lw[0] == pred[0]) or (
                    frozenset((lw[0], pred[0])) in _PHONETIC_FIRST_PAIRS
                )
                norm_dist = _keyboard_typo_distance(lw, pred) / max(len(lw), len(pred))

                if pred != lw and conf >= thresh and first_ok and norm_dist <= 0.42:
                    gate_status = "corrected"
                    applied_word = pred
                    gate_reason = (
                        f"Accepted fix: conf {conf * 100:.1f}% >= {thresh * 100:.0f}%, "
                        f"first-letter OK, keyboard dist {norm_dist:.2f} <= 0.42"
                    )
                else:
                    gate_status = "rejected_gate"
                    applied_word = word
                    blocks: List[str] = []
                    if pred == lw:
                        blocks.append("predicted same word")
                    if conf < thresh:
                        blocks.append(f"conf {conf * 100:.1f}% < {thresh * 100:.0f}%")
                    if not first_ok:
                        blocks.append(f"first letter '{lw[0]}' != '{pred[0]}'")
                    if norm_dist > 0.42:
                        blocks.append(f"keyboard dist {norm_dist:.2f} > 0.42")
                    gate_reason = f"Safety gate kept '{word}': {', '.join(blocks)}"

                traces.append(
                    {
                        "id": f"{side}-{len(traces)}-{lw}",
                        "side": side,
                        "token": word,
                        "applied_word": applied_word,
                        "gate_status": gate_status,
                        "gate_reason": gate_reason,
                        "neural_trace": trace,
                    }
                )
                if len(traces) >= 6:
                    return traces

        # Fallback when all words were already known clean words: inspect primary item token(s)
        if not traces:
            for side, norm_key in (("lost", "normalized_lost"), ("found", "normalized_found")):
                norm = feat_details.get(norm_key, {})
                cat_tok = str(norm.get("category") or "").strip().split(" ")[-1].lower()
                candidates = [
                    m.group(0)
                    for m in re.finditer(r"[A-Za-z]{4,}", raw_texts[side])
                    if m.group(0).lower() not in _DESC_STOPWORDS
                ]
                chosen = cat_tok if len(cat_tok) >= 4 else (candidates[-1] if candidates else "")
                if not chosen:
                    continue
                trace = self.typo_net.inspect_word(chosen)
                traces.append(
                    {
                        "id": f"{side}-clean-{chosen.lower()}",
                        "side": side,
                        "token": chosen,
                        "applied_word": chosen,
                        "gate_status": "verified_clean",
                        "gate_reason": "Verified clean word (known vocabulary · live forward pass shown)",
                        "neural_trace": trace,
                    }
                )
        return traces

    def assess_report_validity(self, normalized: Dict[str, str]) -> Tuple[bool, str]:
        """Reject gibberish keyboard mashes and non-item 1-2 letter inputs."""
        desc = normalized.get("description", "")
        cat = normalized.get("category", "").lower().strip()

        raw_words: List[str] = []
        for match in re.finditer(r"[A-Za-z]+", desc):
            start = match.start()
            w = match.group(0).lower()
            if start > 0 and desc[start - 1] in ("'", "’") and w == "s":
                continue
            raw_words.append(w)

        joined_alpha = "".join(raw_words)
        if not joined_alpha:
            return False, "empty or non-alphabetic report"

        if len(joined_alpha) <= 2 and joined_alpha not in _VALID_2LETTER_ITEMS:
            return False, f"report too short ({joined_alpha})"

        if cat and len(cat) <= 2 and cat not in _VALID_2LETTER_ITEMS:
            return False, f"invalid short item ({cat})"

        content_tokens = [
            w for w in raw_words
            if w not in _DESC_STOPWORDS and w not in _LOC_STOPWORDS
        ]
        if not content_tokens:
            return False, "no identifiable item words"

        if self.validity_net is None:
            return True, "ok"

        unknown_scores: List[float] = []
        for tok in content_tokens:
            if tok in _CLEAN_KNOWN_WORDS or (tok.endswith("s") and tok[:-1] in _CLEAN_KNOWN_WORDS):
                continue
            if len(tok) <= 2 and tok not in _VALID_2LETTER_ITEMS:
                unknown_scores.append(0.0)
                continue
            if tok not in self._validity_cache:
                self._validity_cache[tok] = self.validity_net.score_word(tok)
            unknown_scores.append(self._validity_cache[tok])

        if unknown_scores:
            invalid_count = sum(1 for sc in unknown_scores if sc < self.validity_net.threshold)
            mean_score = sum(unknown_scores) / len(unknown_scores)
            if (invalid_count / len(unknown_scores)) >= 0.50 or mean_score < 0.55:
                return False, "gibberish / unrecognized nonsense detected"

        return True, "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "idf": self.idf,
            "doc_count": self.doc_count,
            "df": self.df,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "FeatureEngine":
        if not data:
            return cls()
        engine = cls(idf=data.get("idf", {}))
        engine.doc_count = int(data.get("doc_count", 0))
        engine.df = {k: int(v) for k, v in data.get("df", {}).items()}
        return engine

    def fit_idf(self, texts: Iterable[str], incremental: bool = True) -> None:
        """Learn/update inverse document frequencies from report descriptions."""
        if not incremental:
            self.doc_count = 0
            self.df = {}

        for text in texts:
            clean_text, _ = self.correct_text(text)
            toks = set(tokenize(clean_text, _DESC_STOPWORDS))
            if not toks:
                continue
            self.doc_count += 1
            for tok in toks:
                self.df[tok] = self.df.get(tok, 0) + 1

        n = max(1, self.doc_count)
        self.idf = {
            tok: math.log((n + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in self.df.items()
        }

    def tfidf_vector(self, text: str) -> Dict[str, float]:
        """Convert text into a sparse TF-IDF weighted vector."""
        tokens = tokenize(text, _DESC_STOPWORDS)
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = float(len(tokens))
        default_idf = math.log((max(1, self.doc_count) + 1.0) / 1.0) + 1.0
        vec: Dict[str, float] = {}
        for tok, count in counts.items():
            tf = count / total
            idf = self.idf.get(tok, default_idf)
            vec[tok] = tf * idf
        return vec

    def normalize_report(self, report: Any) -> Dict[str, str]:
        """Normalize structured dict or single string with smart fallback extraction."""
        if isinstance(report, str):
            data: Dict[str, Any] = {"raw_text": report}
        elif isinstance(report, dict):
            data = dict(report)
        else:
            raise TypeError(f"Unsupported report type: {type(report)}")

        raw_text = str(data.get("raw_text") or data.get("text") or "").strip()
        description = str(data.get("description") or raw_text).strip()
        category = str(data.get("category") or "").strip()
        colour = str(data.get("colour") or data.get("color") or "").strip()
        location = str(data.get("location") or "").strip()
        dt_str = str(data.get("datetime") or data.get("time") or data.get("date") or "").strip()

        typo_fixes: List[Dict[str, Any]] = []
        if self.typo_net is not None:
            raw_text, f_raw = self.correct_text(raw_text)
            description, f_desc = self.correct_text(description)
            category, f_cat = self.correct_text(category)
            colour, f_col = self.correct_text(colour)
            location, f_loc = self.correct_text(location)
            seen_pairs = set()
            for item in f_raw + f_desc + f_cat + f_col + f_loc:
                key = (item["from"], item["to"])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    typo_fixes.append(item)

        if raw_text and description and raw_text.lower() != description.lower():
            source_for_extract = f"{raw_text} {description}".lower()
        else:
            source_for_extract = (raw_text or description).lower()

        # Smart fallback extraction when structured fields are left blank
        if not category and source_for_extract:
            category = _extract_category_from_text(source_for_extract)

        if not colour and source_for_extract:
            col_hits = _match_phrases(source_for_extract, _COLOUR_TABLE.keys())
            if col_hits:
                colour = " ".join(dict.fromkeys(col_hits[:2]))

        if not location and source_for_extract:
            loc_parts: List[str] = []
            loc_hits = _match_phrases(source_for_extract, _KNOWN_PLACE_WORDS)
            if loc_hits:
                loc_parts.extend(dict.fromkeys(loc_hits[:2]))
            floor_hits = _FLOOR_RE.findall(source_for_extract)
            for fl in floor_hits[:1]:
                fl_norm = _FLOOR_NORMALIZE.get(fl, fl)
                loc_parts.append(f"{fl_norm} floor")
            if loc_parts:
                location = " ".join(loc_parts)
            else:
                prep = re.search(
                    r"\b(?:near|outside|inside|behind|at|in|by)\s+(?:the\s+)?([a-z0-9 ]{2,28})",
                    source_for_extract,
                )
                if prep:
                    location = prep.group(1).strip()

        if not dt_str and source_for_extract:
            dt_match = re.search(
                r"\b(\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?)\b",
                source_for_extract,
            )
            if dt_match:
                dt_str = dt_match.group(1)

        return {
            "category": category,
            "description": description,
            "colour": colour,
            "location": location,
            "datetime": dt_str,
            "typo_corrections": typo_fixes,
        }

    def category_similarity(self, cat_a: str, cat_b: str) -> Tuple[float, str]:
        a = re.sub(r"\s+", " ", cat_a.lower().strip())
        b = re.sub(r"\s+", " ", cat_b.lower().strip())
        if not a or not b:
            return 0.5, "missing category (neutral 0.5)"

        info_a = _CATEGORY_TABLE.get(a)
        info_b = _CATEGORY_TABLE.get(b)
        if info_a and info_b:
            if info_a[1] == "generic_part" or info_b[1] == "generic_part":
                part_groups = {
                    "memory_part", "storage_part", "power_part", "peripheral_part",
                    "internal_part", "protective_cover", "screen_guard", "accessory_part",
                    "lid_part", "power_cables", "generic_part",
                }
                if info_a[1] == info_b[1] == "generic_part":
                    return 0.80, "both vague parts"
                other_group = info_b[1] if info_a[1] == "generic_part" else info_a[1]
                if other_group in part_groups:
                    return 0.60, f"generic part vs {other_group}"
                return 0.25, f"generic part vs whole item ({other_group})"
            if info_a[0] == info_b[0]:
                return 1.0, f"exact canonical match ({info_a[0]})"
            if info_a[1] == info_b[1]:
                return 0.85, f"same category group ({info_a[1]})"
            return 0.0, f"different category groups ({info_a[1]} vs {info_b[1]})"

        toks_a = set(tokenize(a))
        toks_b = set(tokenize(b))
        if toks_a and toks_b and (toks_a & toks_b):
            jacc = len(toks_a & toks_b) / len(toks_a | toks_b)
            if jacc == 1.0:
                return 1.0, f"exact open match ({a})"
            return round(0.5 + 0.5 * jacc, 4), "partial token overlap"
        ngram_sim = cosine_from_dicts(char_ngrams(a, 3), char_ngrams(b, 3))
        if ngram_sim >= 0.45:
            return round(ngram_sim, 4), "fuzzy spelling similarity"
        return 0.0, f"different items ({a} vs {b})"

    def description_similarity(self, desc_a: str, desc_b: str) -> Tuple[float, str]:
        if not tokenize(desc_a) or not tokenize(desc_b):
            return 0.5, "missing description (neutral 0.5)"
        vec_a = self.tfidf_vector(desc_a)
        vec_b = self.tfidf_vector(desc_b)
        tfidf_sim = cosine_from_dicts(vec_a, vec_b)
        ngram_sim = cosine_from_dicts(char_ngrams(desc_a, 3), char_ngrams(desc_b, 3))
        score = 0.65 * tfidf_sim + 0.35 * ngram_sim
        return round(score, 4), f"tfidf={tfidf_sim:.2f}, char3={ngram_sim:.2f}"

    def colour_similarity(self, col_a: str, col_b: str) -> Tuple[float, str]:
        a_toks = _match_phrases(col_a.lower(), _COLOUR_TABLE.keys()) or tokenize(col_a)
        b_toks = _match_phrases(col_b.lower(), _COLOUR_TABLE.keys()) or tokenize(col_b)
        if not a_toks or not b_toks:
            return 0.5, "missing colour (neutral 0.5)"

        canon_a = {_COLOUR_TABLE.get(t, (t, t))[0] for t in a_toks}
        canon_b = {_COLOUR_TABLE.get(t, (t, t))[0] for t in b_toks}
        if canon_a == canon_b:
            return 1.0, f"exact colour match ({sorted(canon_a)[0]})"
        if canon_a & canon_b:
            return 0.80, "partial multi-colour overlap"

        fam_a = {_COLOUR_TABLE.get(t, (t, t))[1] for t in a_toks}
        fam_b = {_COLOUR_TABLE.get(t, (t, t))[1] for t in b_toks}
        if fam_a & fam_b:
            return 0.78, f"same colour family ({sorted(fam_a & fam_b)[0]})"

        return 0.0, f"different colours ({'/'.join(sorted(canon_a))} vs {'/'.join(sorted(canon_b))})"

    def location_similarity(self, loc_a: str, loc_b: str) -> Tuple[float, str]:
        def clean_loc_tokens(raw: str) -> List[str]:
            text = raw.lower()
            for src, dst in _LOC_SYNONYMS.items():
                text = re.sub(rf"\b{re.escape(src)}\b", dst, text)
            return tokenize(text, _LOC_STOPWORDS)

        toks_a = clean_loc_tokens(loc_a)
        toks_b = clean_loc_tokens(loc_b)
        if not toks_a or not toks_b:
            return 0.5, "missing location (neutral 0.5)"

        set_a, set_b = set(toks_a), set(toks_b)
        if set_a == set_b:
            return 1.0, f"exact location match ({' '.join(sorted(set_a))})"

        jacc = len(set_a & set_b) / len(set_a | set_b)
        tfidf_loc = cosine_from_dicts(
            self.tfidf_vector(" ".join(toks_a)),
            self.tfidf_vector(" ".join(toks_b)),
        )
        ngram_loc = cosine_from_dicts(
            char_ngrams(" ".join(toks_a), 3),
            char_ngrams(" ".join(toks_b), 3),
        )
        score = max(jacc, 0.55 * tfidf_loc + 0.45 * ngram_loc)
        # Boost slightly if primary place keyword matches even with extra floor/gate words
        shared_places = (set_a & set_b) & set(_KNOWN_PLACE_WORDS)
        if shared_places and score < 0.78:
            score = 0.78
        return round(min(1.0, score), 4), f"tokens={sorted(set_a)} vs {sorted(set_b)}"

    def datetime_similarity(self, dt_a: str, dt_b: str) -> Tuple[float, str]:
        lost_dt = parse_datetime(dt_a)
        found_dt = parse_datetime(dt_b)
        if lost_dt is None or found_dt is None:
            return 0.5, "missing datetime (neutral 0.5)"

        delta_hours = (found_dt - lost_dt).total_seconds() / 3600.0
        if delta_hours < -2.0:
            # Found well before it was reported lost -> strongly inconsistent timeline
            score = 0.15 * math.exp((delta_hours + 2.0) / 4.0)
            return round(max(0.0, score), 4), f"found {abs(delta_hours):.1f}h BEFORE lost"
        if delta_hours < 0.0:
            return 0.75, f"minor clock offset ({delta_hours:.1f}h)"
        score = math.exp(-delta_hours / 72.0)
        return round(max(0.0, min(1.0, score)), 4), f"found {delta_hours:.1f}h after lost"

    def compute_features(
        self, lost_report: Any, found_report: Any
    ) -> Tuple[List[float], Dict[str, Any]]:
        """Return (5-element feature vector, full diagnostic breakdown)."""
        lost = self.normalize_report(lost_report)
        found = self.normalize_report(found_report)

        lost_valid, lost_v_reason = self.assess_report_validity(lost)
        found_valid, found_v_reason = self.assess_report_validity(found)

        if not lost_valid or not found_valid:
            bad_reason = lost_v_reason if not lost_valid else found_v_reason
            s_cat, r_cat = 0.0, f"rejected ({bad_reason})"
            s_desc, r_desc = 0.0, f"rejected ({bad_reason})"
        else:
            s_cat, r_cat = self.category_similarity(lost["category"], found["category"])
            s_desc, r_desc = self.description_similarity(lost["description"], found["description"])

        s_col, r_col = self.colour_similarity(lost["colour"], found["colour"])
        s_loc, r_loc = self.location_similarity(lost["location"], found["location"])
        s_time, r_time = self.datetime_similarity(lost["datetime"], found["datetime"])

        vector = [s_cat, s_desc, s_col, s_loc, s_time]
        lost_clean = {k: v for k, v in lost.items() if k != "typo_corrections"}
        found_clean = {k: v for k, v in found.items() if k != "typo_corrections"}
        details = {
            "normalized_lost": lost_clean,
            "normalized_found": found_clean,
            "typo_corrections": {
                "lost": lost.get("typo_corrections", []),
                "found": found.get("typo_corrections", []),
            },
            "validity": {
                "lost_valid": lost_valid,
                "lost_reason": lost_v_reason,
                "found_valid": found_valid,
                "found_reason": found_v_reason,
            },
            "features": [
                {"name": INPUT_FEATURE_NAMES[0], "value": s_cat, "reason": r_cat},
                {"name": INPUT_FEATURE_NAMES[1], "value": s_desc, "reason": r_desc},
                {"name": INPUT_FEATURE_NAMES[2], "value": s_col, "reason": r_col},
                {"name": INPUT_FEATURE_NAMES[3], "value": s_loc, "reason": r_loc},
                {"name": INPUT_FEATURE_NAMES[4], "value": s_time, "reason": r_time},
            ],
        }
        return vector, details

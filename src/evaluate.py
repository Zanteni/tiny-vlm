"""
Evaluation: exact-match accuracy + per-attribute accuracy, with a parser
robust to misspelled model output (e.g. "largeredcirle" -> still parses
as size=large, color=red, shape=circle).

Approach: greedy longest-match against the known vocabulary, walking the
word left to right, falling back to the closest vocabulary word (edit
distance) when no exact substring match is found at a given position.
This handles single-letter typos/drops/insertions without needing a
full grammar -- appropriate since the brief's failure mode to catch is
"nearly-right output", not adversarial nonsense.
"""
from dataclasses import dataclass
from typing import Optional

SIZES = ["small", "large"]
COLORS = ["red", "green", "blue", "yellow"]
SHAPES = ["circle", "square", "triangle", "cross"]
RELATIONS = ["leftof", "rightof", "above", "below"]

_ALL_BY_CATEGORY = {
    "size": SIZES, "color": COLORS, "shape": SHAPES, "relation": RELATIONS,
}


def _edit_distance(a: str, b: str) -> int:
    """Standard Levenshtein, O(len(a)*len(b)). Words here are short (<=8
    letters), so no need for anything fancier."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _best_match(fragment: str, vocab: list[str], max_dist: int = 2) -> Optional[str]:
    """Closest vocabulary word to `fragment` by edit distance, or None if
    nothing is within max_dist."""
    best, best_d = None, max_dist + 1
    for w in vocab:
        d = _edit_distance(fragment, w)
        if d < best_d:
            best, best_d = w, d
    return best


def _consume_one(word: str, pos: int, vocab: list[str]) -> tuple[Optional[str], int]:
    """
    Try to consume one vocabulary word starting at `pos`.
    1) exact prefix match against the longest candidate first (so "circle"
       isn't mistaken for a prefix of something else)
    2) fuzzy fallback: try each candidate length near the vocab's own
       lengths, edit-distance match against word[pos:pos+len]
    Returns (matched_word_or_None, new_pos).
    """
    # 1) exact match, longest first
    for w in sorted(vocab, key=len, reverse=True):
        if word.startswith(w, pos):
            return w, pos + len(w)

    # 2) fuzzy: try each vocab word's own length as the fragment length
    for w in sorted(vocab, key=len, reverse=True):
        fragment = word[pos:pos + len(w)]
        if len(fragment) < len(w) - 2:   # too little left to plausibly match
            continue
        if _edit_distance(fragment, w) <= 2:
            return w, pos + len(fragment)

    return None, pos


@dataclass
class ParsedWord:
    size1: Optional[str] = None
    color1: Optional[str] = None
    shape1: Optional[str] = None
    relation: Optional[str] = None
    size2: Optional[str] = None
    color2: Optional[str] = None
    shape2: Optional[str] = None

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


def parse_word(word: str) -> ParsedWord:
    """
    Grammar: size color shape [relation size color shape]
    Robust to single-letter typos in any segment via _consume_one's
    fuzzy fallback. Stops early (leaves later fields None) if the
    remaining text doesn't plausibly match anything -- a badly broken
    output should show up as missing attributes, not a crash or a
    silently wrong guess.
    """
    word = word.strip().lower()
    pos = 0
    result = ParsedWord()

    size1, pos = _consume_one(word, pos, SIZES)
    color1, pos = _consume_one(word, pos, COLORS)
    shape1, pos = _consume_one(word, pos, SHAPES)
    result.size1, result.color1, result.shape1 = size1, color1, shape1

    if pos >= len(word):
        return result

    relation, pos = _consume_one(word, pos, RELATIONS)
    if relation is None:
        return result
    result.relation = relation

    size2, pos = _consume_one(word, pos, SIZES)
    color2, pos = _consume_one(word, pos, COLORS)
    shape2, pos = _consume_one(word, pos, SHAPES)
    result.size2, result.color2, result.shape2 = size2, color2, shape2

    return result


def exact_match(pred: str, target: str) -> bool:
    return pred.strip().lower() == target.strip().lower()


def per_attribute_accuracy(preds: list[str], targets: list[str]) -> dict:
    """
    For each attribute field, accuracy = (# predicted correctly) / (# where
    target has that field). A 1-object scene has no relation/size2/color2/
    shape2, so those fields are simply excluded from that example's
    denominator rather than counted as errors.
    """
    fields = ["size1", "color1", "shape1", "relation", "size2", "color2", "shape2"]
    correct = {f: 0 for f in fields}
    total = {f: 0 for f in fields}

    for pred, target in zip(preds, targets):
        p = parse_word(pred).as_dict()
        t = parse_word(target).as_dict()
        for f in fields:
            if f in t:
                total[f] += 1
                if p.get(f) == t[f]:
                    correct[f] += 1

    return {
        f: (correct[f] / total[f] if total[f] > 0 else None)
        for f in fields
    }
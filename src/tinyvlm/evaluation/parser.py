"""
Robust parser for model output: greedy longest-match per grammar slot with
an edit-distance fallback, so "largeredcirle" still parses as
large/red/circle. Known limitation: a typo that changes a segment's LENGTH
can shift where the next segment starts (boundary drift) -- acceptable for
scoring nearly-right output, not adversarial text.
"""

from dataclasses import dataclass, fields

SIZES = ["small", "large"]
COLORS = ["red", "green", "blue", "yellow"]
SHAPES = ["circle", "square", "triangle", "cross"]
RELATIONS = ["leftof", "rightof", "above", "below"]


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein, O(len(a)*len(b)); words here are <= 8 letters."""
    a, b = sorted((a, b), key=len, reverse=True)  # stable: equal lengths keep (a, b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _consume_one(word: str, pos: int, vocab: list[str], max_dist: int = 2) -> tuple[str | None, int]:
    """Exact prefix match (longest first), else closest within max_dist edits."""
    by_len = sorted(vocab, key=len, reverse=True)
    exact = next((w for w in by_len if word.startswith(w, pos)), None)
    if exact is not None:
        return exact, pos + len(exact)
    fuzzy = next(
        (
            w
            for w in by_len
            if len(word) - pos >= len(w) - max_dist and _edit_distance(word[pos : pos + len(w)], w) <= max_dist
        ),
        None,
    )
    if fuzzy is not None:
        return fuzzy, min(pos + len(fuzzy), len(word))
    return None, pos


@dataclass
class ParsedWord:
    size1: str | None = None
    color1: str | None = None
    shape1: str | None = None
    relation: str | None = None
    size2: str | None = None
    color2: str | None = None
    shape2: str | None = None

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


# Grammar: size color shape [relation size color shape], as data, not code.
GRAMMAR = [
    ("size1", SIZES),
    ("color1", COLORS),
    ("shape1", SHAPES),
    ("relation", RELATIONS),
    ("size2", SIZES),
    ("color2", COLORS),
    ("shape2", SHAPES),
]
ATTRIBUTES = [f.name for f in fields(ParsedWord)]


def parse_word(word: str) -> ParsedWord:
    """Fill slots left to right; stop at the end of the text or at the first
    slot nothing plausibly matches (broken output -> missing attributes,
    never a crash or a silent guess)."""
    word, pos, result = word.strip().lower(), 0, ParsedWord()
    for name, vocab in GRAMMAR:
        if pos >= len(word):
            break
        value, pos = _consume_one(word, pos, vocab)
        if value is None:
            break
        setattr(result, name, value)
    return result

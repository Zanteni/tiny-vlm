"""
Character-level tokenizer. 26 letters (a-z) + <eos> = 27 tokens.
No space token, no BOS/pad token (see brief: pad with any id, use
ignore_index in the loss).
"""

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
EOS_ID = 26
VOCAB_SIZE = 27

_stoi = {c: i for i, c in enumerate(_LETTERS)}
_stoi["<eos>"] = EOS_ID
_itos = {i: c for c, i in _stoi.items()}


def encode(word: str) -> list[int]:
    """'largeredcircle' -> [11, 0, 17, ..., 3] + [EOS_ID]. No BOS."""
    word = word.strip().lower()
    ids = [_stoi[c] for c in word]
    ids.append(EOS_ID)
    return ids


def decode(ids) -> str:
    """Stops at the first <eos>; ignores anything after (padding, garbage)."""
    chars = []
    for i in ids:
        i = int(i)
        if i == EOS_ID:
            break
        chars.append(_itos.get(i, "?"))
    return "".join(chars)
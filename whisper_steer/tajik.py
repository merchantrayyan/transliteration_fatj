r"""Farsi to Tajik transliteration with the ParsTranslit CTranslate2 model (ct2_fatg).

Tokenization and inference follow parstranslit/engine.py. Steps of that engine that
only change spacing, capitals or punctuation are left out: scoring removes all three.
Invisible and right-to-left characters are written as \u escapes so that editors
cannot reorder them.
"""

import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

MODEL_DIR = Path(
    os.environ.get("CT2_FATG_DIR") or Path(__file__).resolve().parent.parent / "ct2_fatg"
)
BEAM_SIZE = 5
MAX_RUN_WORDS = 24
MAX_RUN_CHARS = 300
MAX_WORD_CHARS = 64

FA_LETTERS = "ء-غف-ٟٮ-ۓەۮۯۺ-ۼۿ"
FA_WORD_RE = rf"[{FA_LETTERS}](?:[{FA_LETTERS}‌]*[{FA_LETTERS}])?"
URL_RE = (
    r"(?:https?://|www\.)[^\s<>«»\"]+"
    r"[^\s<>«»\"\.,;:!?\)\]،؛؟۔]"
)
EMAIL_RE = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
_DIGIT = "[0-9۰-۹٠-٩]"
DIGITS_RE = rf"{_DIGIT}+(?:[.,٫٬]{_DIGIT}+)*"
HSPACE = " \t  -​ 　"
PRES_FORMS = "ﭐ-﷿ﹰ-ﻼ"

_PROTECTED_RE = re.compile(rf"{URL_RE}|{EMAIL_RE}")
_TOKEN_RE = re.compile(
    rf"(?P<word>{FA_WORD_RE})|(?P<num>{DIGITS_RE})|(?P<space>[{HSPACE}]+|\r?\n)|(?P<other>.)",
    re.S,
)
_PRES_FORMS_RE = re.compile(f"[{PRES_FORMS}]")
_STRIP_CONTROLS = {cp: None for cp in (0xFEFF, *range(0x202A, 0x202F), *range(0x2066, 0x206A))}
_FA_FIX = {
    0x064A: "ی", 0x0649: "ی", 0x0643: "ک", 0x06D5: "ه", 0x06BE: "ه",
    0x06C1: "ه", 0x0640: None, 0x200F: None, 0x200E: None, 0x061C: None,
}
_TO_LATIN_DIGITS = {base + i: str(i) for base in (0x06F0, 0x0660) for i in range(10)}
# The model misreads a few very frequent function words on their own.
_SINGLE_WORDS = {
    "و": "ва",
    "به": "ба",
    "که": "ки",
    "ایشان": "эшон",
}


@lru_cache(maxsize=1)
def _model():
    import ctranslate2

    if not (MODEL_DIR / "model.bin").is_file():
        raise FileNotFoundError(
            f"Farsi-Tajik model not found in {MODEL_DIR}. Add the ct2_fatg folder to the "
            "repository, or set CT2_FATG_DIR to its location."
        )
    return ctranslate2.Translator(str(MODEL_DIR), device="cpu")


def _normalize(text):
    text = text.translate(_STRIP_CONTROLS)
    text = _PRES_FORMS_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    return unicodedata.normalize("NFC", text).translate(_FA_FIX)


def _tokens(text):
    pos = 0
    for match in _PROTECTED_RE.finditer(text):
        for token in _TOKEN_RE.finditer(_normalize(text[pos:match.start()])):
            yield token.lastgroup, token.group()
        yield "other", match.group()
        pos = match.end()
    for token in _TOKEN_RE.finditer(_normalize(text[pos:])):
        yield token.lastgroup, token.group()


def _chunks(words):
    """Split a long run of words into parts of nearly equal size."""
    chars = sum(len(word) + 1 for word in words)
    count = max(-(-len(words) // MAX_RUN_WORDS), -(-chars // MAX_RUN_CHARS), 1)
    count = min(count, len(words))
    size, extra = divmod(len(words), count)
    start = 0
    for i in range(count):
        end = start + size + (i < extra)
        yield words[start:end]
        start = end


def _transliterate_run(words):
    if len(words) == 1 and words[0] in _SINGLE_WORDS:
        return _SINGLE_WORDS[words[0]]
    source = list("_".join(f"@{word}$" for word in words))
    result = _model().translate_batch(
        [source], beam_size=BEAM_SIZE, max_decoding_length=int(len(source) * 1.6) + 16
    )[0]
    output = "".join(result.hypotheses[0]).replace("@", "").replace("$", "")
    return " ".join(word for word in output.split("_") if word)


@lru_cache(maxsize=10_000)
def farsi_to_tajik(text):
    """Transliterate Farsi text. Digits become 0-9; other non-Farsi text is kept."""
    parts, words, space = [], [], ""

    def flush():
        if words:
            parts.extend(_transliterate_run(chunk) + " " for chunk in _chunks(words))
            words.clear()

    for kind, token in _tokens(text):
        if kind == "word" and len(token) <= MAX_WORD_CHARS:
            words.append(token.lower())
            space = ""
        elif kind == "space":
            if words and (("\n" in space and "\n" in token) or "\t" in token or "  " in token):
                flush()
            space += token
        else:
            flush()
            space = ""
            parts.append(token.translate(_TO_LATIN_DIGITS) if kind == "num" else token)
    flush()
    return "".join(parts).strip()

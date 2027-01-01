"""Grapheme-to-phoneme conversion with Ezafe: Persian script in, phonemes out.

The default model is ``persian-g2p-tiny`` (MIT), a byte-level T5 that reads a
whole clause, so it can mark Ezafe and pick the right reading of a homograph
from context. It runs in numpy (see :mod:`.byt5`); the weights (33 MB) are
downloaded on first use.

Text is normalized first (numbers, dates, half-spaces ...), then cut into
clauses at punctuation, and each clause is converted on its own. Punctuation
is kept in the output, because TTS voices use it for pauses.

A lexicon overrides the model for single words: a small built-in list of
known model mistakes (``frontend/data/g2p_corrections.tsv``) plus the user's
own entries (names, brands, rare words). Ezafe is still taken from the model.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Literal

from parsi_speech.frontend import normalize as _normalize
from parsi_speech.g2p.notation import flatten, split_ezafe, to_ipa

__all__ = ["G2P", "Format", "phonemize"]

Format = Literal["repr1", "flat", "ipa"]

# Clause boundaries: the mark is kept and written after the clause's phonemes.
_PUNCT = "،؛؟!.:,;?…«»()\"'\\[\\]{}"
_CHUNKS = re.compile(f"([{_PUNCT}]+)")
# In Repr. 1 «?» is the glottal stop, so punctuation is written in Persian form.
_PUNCT_OUT = str.maketrans(
    {
        ",": "،",
        ";": "؛",
        "?": "؟",
        "«": "",
        "»": "",
        "(": "",
        ")": "",
        '"': "",
        "'": "",
        "[": "",
        "]": "",
        "{": "",
        "}": "",
    }
)
#: Clauses longer than this many words are cut, because the model was trained on sentences.
MAX_WORDS = 40


class G2P:
    """A configured G2P converter. Create one and reuse it; it is thread-safe.

    Args:
        model: Registered G2P model name.
        beams: Beam width. 1 (greedy) is fastest; 4 matches the model card.
        lexicon: Extra ``{word: phonemes}`` entries in Repr. 1 (``{"تهران": "tehrAn"}``).
    """

    def __init__(
        self,
        model: str = "persian-g2p-tiny",
        *,
        beams: int = 1,
        lexicon: Mapping[str, str] | None = None,
    ) -> None:
        self.model_name = model
        self.beams = beams
        from parsi_speech.frontend.lexicon import word_map

        self.lexicon: dict[str, str] = {**word_map("g2p_corrections.tsv"), **(lexicon or {})}
        self._model: object | None = None
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}

    # ------------------------------------------------------------ model

    def _load(self) -> object:
        with self._lock:
            if self._model is None:
                from parsi_speech import download, registry
                from parsi_speech.g2p.byt5 import ByT5, ByT5Config
                from parsi_speech.g2p.safetensors import load_safetensors

                info = registry.get(self.model_name)
                folder = download.fetch(info)
                self._model = ByT5(load_safetensors(folder / "model.safetensors"), ByT5Config())
            return self._model

    def convert_clause(self, clause: str) -> str:
        """Phonemes (Repr. 1) for one clause of normalized Persian text, without punctuation."""
        clause = clause.strip()
        if not clause:
            return ""
        cached = self._cache.get(clause)
        if cached is not None:
            return cached
        from parsi_speech.g2p.byt5 import ByT5, decode_bytes, encode_bytes

        model = self._load()
        assert isinstance(model, ByT5)
        ids = encode_bytes(clause)
        out = decode_bytes(model.generate(ids, beams=self.beams, max_new_tokens=len(ids) + 64))
        result = self._apply_lexicon(clause, _mark_ezafe(clause, " ".join(out.split())))
        result = _number_ezafe(clause, result)
        if len(self._cache) < 50_000:
            self._cache[clause] = result
        return result

    def _apply_lexicon(self, clause: str, phonemes: str) -> str:
        if not self.lexicon:
            return phonemes
        words, prons = clause.split(), phonemes.split()
        if len(words) != len(prons):
            return phonemes
        out = []
        for word, pron in zip(words, prons, strict=True):
            entry = self.lexicon.get(word)
            if entry is None:
                out.append(pron)
            else:
                _, ezafe = split_ezafe(pron)
                out.append(f"{entry}-{ezafe}" if ezafe else entry)
        return " ".join(out)

    # ------------------------------------------------------------ public

    def __call__(self, text: str, *, normalize: bool = True, format: Format = "repr1") -> str:
        """Convert text to phonemes. See :func:`phonemize`."""
        if normalize:
            text = _normalize(text)
        parts: list[str] = []
        for piece in _CHUNKS.split(text):
            if not piece.strip():
                continue
            if _CHUNKS.fullmatch(piece):
                mark = piece.translate(_PUNCT_OUT).replace(" ", "")
                if parts and mark:
                    parts[-1] += mark
                continue
            for clause in _cut(piece.split()):
                phonemes = self.convert_clause(" ".join(clause))
                if phonemes:
                    parts.append(phonemes)
        result = " ".join(parts)
        if format == "flat":
            return flatten(result)
        if format == "ipa":
            return to_ipa(result)
        return result

    def phonemize_many(self, texts: Iterable[str], **kwargs: object) -> list[str]:
        """Convert several texts with the same options."""
        return [self(t, **kwargs) for t in texts]  # type: ignore[arg-type]


_NO_FINAL_VOWEL = frozenset("ابپتثجچحخدذرزژسشصضطظعغفقکگلمن")
#: Words whose final «ی» is part of the word, not an Ezafe.
_OWN_YE = frozenset({"برای", "دارای"})
_DIACRITICS = "ًٌٍَُِّْ"


def _mark_ezafe(clause: str, phonemes: str) -> str:
    """Add the hyphen the model sometimes leaves out: ``sA?ate`` -> ``sA?at-e``.

    A word whose last letter cannot carry a final ``e`` (``ساعت``) but whose
    phonemes end in ``e`` has an unwritten Ezafe. Only used when the words of
    the clause and of the output line up one to one.

    >>> _mark_ezafe("ساعت چهارده", "sA?ate CahArdah")
    'sA?at-e CahArdah'
    >>> _mark_ezafe("خانه بزرگ", "xAne bozorg")
    'xAne bozorg'
    >>> _mark_ezafe("کوچه‌های باریک", "kuCehAye bArik")
    'kuCehA-ye bArik'
    """
    words, prons = clause.split(), phonemes.split()
    if len(words) != len(prons):
        return phonemes
    out = []
    for word, pron in zip(words, prons, strict=True):
        bare = word.rstrip(_DIACRITICS)
        if (
            "-" not in pron
            and pron.endswith("e")
            and len(pron) > 2
            and bare
            and bare[-1] in _NO_FINAL_VOWEL
        ):
            out.append(pron[:-1] + "-e")
        elif (
            "-" not in pron
            and bare.endswith("ی")
            and pron.endswith(("Aye", "uye"))
            and bare not in _OWN_YE
        ):
            out.append(pron[:-2] + "-ye")  # کوچه‌های باریک, موی سیاه
        else:
            out.append(pron)
    return " ".join(out)


@lru_cache(maxsize=1)
def _number_words() -> tuple[frozenset[str], frozenset[str]]:
    from parsi_speech.frontend import numbers
    from parsi_speech.frontend.colloquial import WORDS

    cardinals = {
        *numbers._ONES,
        *numbers._TEENS,
        *numbers._TENS,
        *numbers._HUNDREDS,
        *numbers._SCALES,
    }
    cardinals |= {WORDS[w] for w in cardinals if w in WORDS}
    cardinals.discard("")
    cardinals.discard("نه")  # also "no"
    months = frozenset({*numbers.JALALI_MONTHS, *numbers.GREGORIAN_MONTHS})
    return frozenset(cardinals), months


_FRACTIONS = frozenset({"دهم", "صدم", "هزارم"})


def _number_ezafe(clause: str, phonemes: str) -> str:
    """Drop an Ezafe the model put on a number, unless a month follows.

    «شیش گیگابایت» is read ``SiS gigAbAyt``, never ``SiS-e``; but dates keep
    it: «هجده آذر» -> ``hejdah-e ?Azar``.

    >>> _number_ezafe("شش گیگابایت", "SeS-e gigAbAyt")
    'SeS gigAbAyt'
    >>> _number_ezafe("هجده آذر", "hejdah-e ?Azar")
    'hejdah-e ?Azar'
    >>> _number_ezafe("دو دهم درصد", "do dahom darsad")
    'do dahom-e darsad'
    """
    words, prons = clause.split(), phonemes.split()
    if len(words) != len(prons):
        return phonemes
    cardinals, months = _number_words()
    out = []
    for i, (word, pron) in enumerate(zip(words, prons, strict=True)):
        following = words[i + 1] if i + 1 < len(words) else ""
        stem, ezafe = split_ezafe(pron)
        if ezafe and word in cardinals and following not in months:
            out.append(stem)
        elif (
            not ezafe
            and word in _FRACTIONS
            and following
            and following not in cardinals
            and following != "و"
        ):
            out.append(pron + "-e")  # دو دهمِ درصد
        else:
            out.append(pron)
    return " ".join(out)


def _cut(words: list[str]) -> list[list[str]]:
    return [words[i : i + MAX_WORDS] for i in range(0, len(words), MAX_WORDS)]


@lru_cache(maxsize=4)
def _default(model: str, beams: int) -> G2P:
    return G2P(model, beams=beams)


def phonemize(
    text: str,
    *,
    format: Format = "repr1",
    normalize: bool = True,
    beams: int = 1,
    model: str = "persian-g2p-tiny",
) -> str:
    """Convert Persian text to phonemes, with Ezafe marked.

    The first call downloads the G2P model (33 MB) to the cache folder.

    Args:
        text: Persian text. It is normalized first unless ``normalize=False``.
        format: ``"repr1"`` (``ketAb-e xub``, Ezafe marked), ``"flat"``
            (``ketAbe xub``, as spoken) or ``"ipa"`` (``ketɒːbe xuːb``).
        normalize: Run :func:`parsi_speech.normalize` first.
        beams: Beam width for the model (1 = greedy, fastest).
        model: Registered G2P model name.

    Returns:
        Space-separated words in the chosen notation. Pause punctuation is kept
        in Persian form («،», «؟», «؛», «.», «!», «:»), because «?» is a phoneme
        (the glottal stop) in Repr. 1; :func:`.notation.to_ipa` turns it into ASCII.

    >>> phonemize("کتاب خوب")  # doctest: +SKIP
    'ketAb-e xub'
    """
    return _default(model, beams)(text, normalize=normalize, format=format)

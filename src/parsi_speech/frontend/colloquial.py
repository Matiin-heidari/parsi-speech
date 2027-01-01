"""Informal (spoken Tehrani) pronunciation of formal written Persian.

Only pronunciation changes, never grammar: «می‌خواهم» -> «می‌خوام»,
«چهارده» -> «چارده», «خوب است» -> «خوبه», «آن» -> «اون». Rewriting the sentence
itself («کتاب جدید من» -> «کتاب جدیدم») would need a language model and could
change the meaning, so it is left to the writer. Text that is already
informal passes through unchanged.

Used by ``normalize(text, style="informal")`` and ``ps.say(..., style="informal")``.
"""

from __future__ import annotations

import re

ZWNJ = "‌"

#: Whole words with a different spoken form.
WORDS: dict[str, str] = {
    # numbers
    "چهار": "چار",
    "چهارده": "چارده",
    "چهارصد": "چارصد",
    "چهارم": "چارم",
    "چهارمین": "چارمین",
    "پنجاه": "پنجا",
    "شش": "شیش",
    "ششم": "شیشم",
    "ششصد": "شیشصد",
    "پانزده": "پونزده",
    "شانزده": "شونزده",
    "هفده": "هیفده",
    "هجده": "هیجده",
    "پانصد": "پونصد",
    # pronouns and common words
    "آن": "اون",
    "آنها": "اونا",
    "آن‌ها": "اونا",
    "آنجا": "اونجا",
    "آن‌جا": "اونجا",
    "اینها": "اینا",
    "این‌ها": "اینا",
    "همان": "همون",
    "چنان": "چنون",
    "نان": "نون",
    "خانه": "خونه",
    "خانه‌ی": "خونه‌ی",
    "دیگر": "دیگه",
    "اگر": "اگه",
    "تومان": "تومن",
    "را": "رو",
    # to have / to be
    "دارد": "داره",
    "دارند": "دارن",
    "دارید": "دارین",
    "هستند": "هستن",
    "هستید": "هستین",
    "نیستند": "نیستن",
    "نیستید": "نیستین",
}

#: Present stems that change in speech: formal -> spoken.
STEMS: dict[str, str] = {
    "خواه": "خوا",
    "توان": "تون",
    "دان": "دون",
    "رو": "ر",
    "گوی": "گ",
    "شو": "ش",
    "ده": "د",
    "آی": "آ",
    "نشین": "شین",
    "گذار": "ذار",
    "خوان": "خون",
    "مان": "مون",
}

#: Formal personal ending -> spoken, longest first.
_ENDINGS = (("ید", "ین"), ("ند", "ن"), ("یم", "یم"), ("م", "م"), ("ی", "ی"), ("د", None))
_PREFIX = re.compile(rf"^(ن?می{ZWNJ}|ب|ن)(.+)$")  # the half-space keeps out میلیارد
_CONSONANT_END = frozenset("بپتثجچحخدذرزژسشصضطظعغفقکگلمن")
_WORD = re.compile(rf"[\w{ZWNJ}]+")
_AST = re.compile(rf"([\w{ZWNJ}]+) است(?=$|[\s.،؛؟!:»)])")


def _verb(word: str) -> str | None:
    """Spoken form of a present verb (می‌ / نمی‌ / subjunctive ب، ن), or None.

    Subjunctive forms are only changed for the stems in :data:`STEMS`, because
    «ب» and «ن» also start many nouns (بلند، نمونه).
    """
    m = _PREFIX.match(word)
    if not m:
        return None
    prefix, rest = m.groups()
    durative = prefix.startswith(("می", "نمی"))
    prefix = prefix.rstrip(ZWNJ) + ZWNJ if durative else prefix
    best: tuple[int, str] | None = None
    for ending, spoken_ending in _ENDINGS:
        if not rest.endswith(ending) or len(rest) == len(ending):
            continue
        stem = rest[: -len(ending)]
        if not durative and stem not in STEMS:
            continue
        spoken_stem = STEMS.get(stem, stem)
        if spoken_ending is None:  # third person singular
            form = prefix + spoken_stem + ("د" if spoken_stem.endswith(("ا", "آ")) else "ه")
        else:
            form = prefix + spoken_stem + spoken_ending
        score = (100 if stem in STEMS else 0) + len(ending)
        if best is None or score > best[0]:
            best = (score, form)
    if best is None:
        return None
    return best[1].replace(f"می{ZWNJ}آ", "میا")


def _past_plural(word: str) -> str | None:
    """رفتند -> رفتن, خوردند -> خوردن, رفتید -> رفتین.

    «دید» is left alone: تهدید، تردید and شدید are nouns and adjectives.
    """
    if len(word) >= 5 and word[-3] in "تد" and word.endswith("ند"):
        return word[:-2] + "ن"
    if len(word) >= 5 and word[-3] == "ت" and word.endswith("ید"):
        return word[:-2] + "ین"
    return None


def _spoken_word(word: str) -> str:
    if word in WORDS:
        return WORDS[word]
    if word.startswith("آمد"):
        word = "اومد" + word[3:]
    elif word.startswith("نیامد"):
        word = "نیومد" + word[5:]
    return _verb(word) or _past_plural(word) or word


def _ast(match: re.Match[str]) -> str:
    word = match.group(1)
    if word[-1] in _CONSONANT_END or word.endswith("ی"):
        return word + "ه"  # خوب است -> خوبه، کتابی است -> کتابیه
    if word.endswith("ه"):
        return word + ZWNJ + "ست"  # خسته است -> خسته‌ست
    return word + "ست"  # اینجا است -> اینجاست


def to_informal(text: str, *, copula: bool = True) -> str:
    """Spoken (informal) pronunciation of formal Persian text.

    ``copula=False`` leaves «است» as it is; speech does that and shortens it
    after the pronunciation is known (:func:`contract_copula`), because «آسمان
    صافه» reads as a noun phrase (آسمانِ صافه) while «آسمان صاف است» does not.

    >>> to_informal("چهارده نفر می‌خواهند به خانه بروند.")
    'چارده نفر می‌خوان به خونه برن.'
    >>> to_informal("هوا خوب است و او نمی‌داند.")
    'هوا خوبه و او نمی‌دونه.'
    >>> to_informal("هوا خوب است.", copula=False)
    'هوا خوب است.'
    """
    if copula:
        text = _AST.sub(_ast, text)
    return _WORD.sub(lambda m: _spoken_word(m.group(0)), text)


_AST_PHONEMES = re.compile(r"(\S+) \?ast(?=$|[\s.,!?،؛؟])")


def _contract(match: re.Match[str]) -> str:
    word = match.group(1)
    if word[-1] in "eAuo":
        return word + "st"  # xaste ?ast -> xastest, ?injA ?ast -> ?injAst
    if word[-1] == "i":
        return word + "ye"  # ketAbi ?ast -> ketAbiye
    return word + "e"  # xub ?ast -> xube


def contract_copula(phonemes: str) -> str:
    """Shorten «است» the spoken way, in Repr. 1 phonemes.

    >>> contract_copula("?AsemAn sAf ?ast va havA garm ?ast.")
    '?AsemAn sAfe va havA garme.'
    >>> contract_copula("?injA ?ast، xaste ?ast، ketAbi ?ast")
    '?injAst، xastest، ketAbiye'
    """
    return _AST_PHONEMES.sub(_contract, phonemes)

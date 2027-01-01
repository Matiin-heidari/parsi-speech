"""Stage 4: Latin script inside Persian text.

- English words: a pronunciation lexicon first («Google» -> «گوگل»), then a
  rule-based English-to-Persian transliteration as a fallback.
- Acronyms are spelled letter by letter («AI» -> «ای\u200cآی») unless the lexicon
  knows them as words («NASA» -> «ناسا»).
- Finglish (Persian typed in Latin letters, «salam khubi?») is detected per
  run of Latin words and converted back to Persian script.
"""

from __future__ import annotations

import re

from parsi_speech.frontend.chars import ZWNJ
from parsi_speech.frontend.lexicon import word_map
from parsi_speech.frontend.numbers import number_to_words

LETTER_NAMES = {
    "a": "ای",
    "b": "بی",
    "c": "سی",
    "d": "دی",
    "e": "ای",
    "f": "اف",
    "g": "جی",
    "h": "اچ",
    "i": "آی",
    "j": "جی",
    "k": "کی",
    "l": "ال",
    "m": "ام",
    "n": "ان",
    "o": "او",
    "p": "پی",
    "q": "کیو",
    "r": "آر",
    "s": "اس",
    "t": "تی",
    "u": "یو",
    "v": "وی",
    "w": "دبلیو",
    "x": "ایکس",
    "y": "وای",
    "z": "زد",
}

# A run of Latin words (with digits, apostrophes, inner hyphens) and the
# spaces / light punctuation between them.
_LATIN_RUN = re.compile(r"[0-9]*[A-Za-z][A-Za-z0-9'\-]*(?:[ ,.!?]+[0-9]*[A-Za-z][A-Za-z0-9'\-]*)*")
_LATIN_WORD = re.compile(r"[0-9]*[A-Za-z][A-Za-z0-9']*(?:-[A-Za-z0-9]+)*")
_LATIN = re.compile(r"[A-Za-z]")
_ALPHA_DIGIT = re.compile(r"[A-Za-z]+|[0-9]+")

# ------------------------------------------------------------------ English

_EN_RULES: list[tuple[str, str]] = [
    ("tion", "شن"),
    ("sion", "ژن"),
    ("ture", "چر"),
    ("ough", "او"),
    ("igh", "ای"),
    ("sch", "اسک"),
    ("tch", "چ"),
    ("ph", "ف"),
    ("sh", "ش"),
    ("ch", "چ"),
    ("th", "ت"),
    ("ck", "ک"),
    ("qu", "کو"),
    ("wh", "و"),
    ("ng", "نگ"),
    ("gh", "گ"),
    ("ee", "ی"),
    ("ea", "ی"),
    ("ie", "ی"),
    ("oo", "و"),
    ("ou", "او"),
    ("ow", "او"),
    ("oa", "و"),
    ("ai", "ی"),
    ("ay", "ی"),
    ("ey", "ی"),
    ("ei", "ی"),
    ("au", "ا"),
    ("aw", "ا"),
    ("oi", "وی"),
    ("oy", "وی"),
    ("x", "کس"),
    ("j", "ج"),
    ("q", "ک"),
    ("w", "و"),
    ("v", "و"),
    ("z", "ز"),
    ("s", "س"),
    ("k", "ک"),
    ("b", "ب"),
    ("d", "د"),
    ("f", "ف"),
    ("h", "ه"),
    ("l", "ل"),
    ("m", "م"),
    ("n", "ن"),
    ("p", "پ"),
    ("r", "ر"),
    ("t", "ت"),
    ("y", "ی"),
]
_EN_INITIAL_VOWEL = {"a": "ا", "e": "ا", "i": "ای", "o": "ا", "u": "ا"}
_EN_MEDIAL_VOWEL = {"a": "ا", "e": "", "i": "ی", "o": "و", "u": "و"}
_EN_FINAL_VOWEL = {"a": "ا", "e": "", "i": "ی", "o": "و", "u": "و"}
_VOWELS = "aeiou"


def _english_rules(word: str) -> str:
    w = word.lower().replace("'", "")
    # magic e: «time» -> تایم, «name» -> نیم, «home» -> هوم
    magic = re.fullmatch(r"(.*?)([aiou])([b-df-hj-np-tv-z])e", w)
    if magic and len(w) > 3:
        head, vowel, cons = magic.groups()
        long_vowel = {"a": "ی", "i": "ای", "o": "و", "u": "یو"}[vowel]
        prefix = _english_rules(head) if head else {"a": "ا", "i": "آ", "o": "ا", "u": ""}[vowel]
        tail = {"c": "س", "g": "ج"}.get(cons) or _english_rules(cons)
        return prefix + long_vowel + tail
    out: list[str] = []
    if re.match(r"s[ckmnptw]", w):
        out.append("ا")  # «smart» -> «اسمارت»: Persian adds a vowel before s + consonant
    i = 0
    while i < len(w):
        ch = w[i]
        if ch == "c":
            out.append("س" if w[i + 1 : i + 2] in ("e", "i", "y") else "ک")
            i += 1
            continue
        if ch == "g" and w[i + 1 : i + 2] in ("e", "i") and i + 2 < len(w):
            out.append("ج")
            i += 1
            continue
        if ch in _VOWELS and (i == len(w) - 1 or w[i + 1] not in _VOWELS + "wy"):
            if i == 0:
                out.append(_EN_INITIAL_VOWEL[ch])
            elif i == len(w) - 1:
                out.append(_EN_FINAL_VOWEL[ch])
            else:
                out.append(_EN_MEDIAL_VOWEL[ch])
            i += 1
            continue
        for src, dst in _EN_RULES:
            if w.startswith(src, i):
                seat = "ا" if i == 0 and dst[:1] in ("ی", "و") and src[0] in _VOWELS else ""
                out.append(seat + dst)  # a word-initial vowel needs an alef seat
                i += len(src)
                break
        else:
            i += 1  # drop anything unknown
        if len(out) >= 2 and out[-1] == out[-2] and len(out[-1]) == 1 and out[-1] not in "اوی":
            out.pop()  # doubled consonants: «tt» -> «ت»
    return "".join(out)


def spell_acronym(word: str) -> str:
    """Spell an acronym letter by letter, joined with half-spaces.

    >>> spell_acronym("AI") == "ای" + "\u200c" + "آی"
    True
    """
    return ZWNJ.join(LETTER_NAMES[c] for c in word.lower() if c in LETTER_NAMES)


def english_to_persian(word: str) -> str:
    """Write one English word the way Persian speakers say it.

    >>> english_to_persian("Google")
    'گوگل'
    >>> english_to_persian("BBC") == "\u200c".join(["بی", "بی", "سی"])
    True
    """
    lexicon = word_map("english.tsv")
    key = word.lower()
    if key in lexicon:
        return lexicon[key]
    if key.endswith("'s") and key[:-2] in lexicon:
        return lexicon[key[:-2]]
    if "-" in word:
        return " ".join(english_to_persian(part) for part in word.split("-") if part)
    if any(c.isdigit() for c in word):
        return " ".join(
            number_to_words(int(p)) if p.isdigit() else english_to_persian(p)
            for p in _ALPHA_DIGIT.findall(word)
        )
    if word.isupper() and len(word) <= 6:
        return spell_acronym(word)
    if len(word) == 1:
        return LETTER_NAMES.get(key, word)
    return _english_rules(word)


# ------------------------------------------------------------------ Finglish

_FI_RULES: list[tuple[str, str]] = [
    ("kh", "خ"),
    ("gh", "ق"),
    ("sh", "ش"),
    ("ch", "چ"),
    ("zh", "ژ"),
    ("aa", "آ"),
    ("oo", "و"),
    ("ou", "و"),
    ("ee", "ی"),
    ("ei", "ی"),
    ("ey", "ی"),
    ("ow", "و"),
    ("x", "خ"),
    ("q", "ق"),
    ("j", "ج"),
    ("w", "و"),
    ("v", "و"),
    ("c", "ک"),
    ("b", "ب"),
    ("p", "پ"),
    ("t", "ت"),
    ("d", "د"),
    ("r", "ر"),
    ("z", "ز"),
    ("s", "س"),
    ("f", "ف"),
    ("k", "ک"),
    ("g", "گ"),
    ("l", "ل"),
    ("m", "م"),
    ("n", "ن"),
    ("h", "ه"),
    ("y", "ی"),
    ("u", "و"),
    ("i", "ی"),
]
_FI_INITIAL = {"a": "آ", "e": "ا", "o": "ا", "i": "ای", "u": "او"}
#: Personal endings, longest first.
_FI_ENDINGS = (
    ("eshoon", "شون"), ("etoon", "تون"), ("emoon", "مون"), ("and", "ند"),
    ("ash", "ش"), ("esh", "ش"), ("im", "یم"), ("id", "ید"),
    ("am", "م"), ("at", "ت"), ("et", "ت"), ("e", "ه"),
)  # fmt: skip
#: Two-letter vowels inside a word (khoob -> خوب, sheer -> شیر).
_FI_VOWEL_PAIRS = {"oo": "و", "ou": "و", "ow": "و", "ee": "ی", "ei": "ی", "ey": "ی"}


def _finglish_rules(word: str) -> str:
    w = word.lower()
    out: list[str] = []
    i = 0
    while i < len(w):
        ch = w[i]
        last = i == len(w) - 1
        if i == 0 and ch in _FI_INITIAL and not w.startswith("aa"):
            out.append(_FI_INITIAL[ch])
            i += 1
            continue
        if ch == "a" and not w.startswith("aa", i):
            out.append("ا")
            i += 1
            continue
        if ch in "eo" and w[i : i + 2] in _FI_VOWEL_PAIRS:
            out.append(_FI_VOWEL_PAIRS[w[i : i + 2]])
            i += 2
            continue
        if ch == "e":
            out.append("ه" if last else "")
            i += 1
            continue
        if ch == "o":
            out.append("و" if last else "")
            i += 1
            continue
        for src, dst in _FI_RULES:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                break
        else:
            i += 1
    return "".join(out)


def finglish_to_persian(word: str) -> str:
    """Convert one Finglish word to Persian script.

    >>> finglish_to_persian("salam"), finglish_to_persian("chetori")
    ('سلام', 'چطوری')
    >>> finglish_to_persian("khoobam")
    'خوبم'
    """
    lexicon = word_map("finglish.tsv")
    key = word.lower()
    found = lexicon.get(key)
    if found:
        return found
    # A known word plus a personal ending: khoob + am -> خوبم.
    for ending, persian in _FI_ENDINGS:
        root = lexicon.get(key[: -len(ending)]) if key.endswith(ending) else None
        if root:
            return root + persian
    return _finglish_rules(key)


_FI_HINT = re.compile(r"kh|zh|aa|gh(?!t)|^(?:mi|nemi)[a-z]{3,}$")
_EN_HINT = re.compile(r"th|ing$|tion|ck|w[aeiou]|[aeiou]{3}|ph|ee[a-z]")


def is_finglish(words: list[str]) -> bool:
    """Guess whether a run of Latin words is Finglish rather than English.

    >>> is_finglish(["salam", "khubi"]), is_finglish(["hello", "world"])
    (True, False)
    """
    fi = word_map("finglish.tsv")
    en = word_map("english.tsv")
    fi_score = 0.0
    en_score = 0.0
    for raw in words:
        w = raw.lower()
        in_fi, in_en = w in fi, w in en
        if in_fi and not in_en:
            fi_score += 1
        elif in_en and not in_fi:
            en_score += 1
        elif not in_fi and not in_en:
            if _FI_HINT.search(w):
                fi_score += 0.75
            if _EN_HINT.search(w):
                en_score += 0.5
    return fi_score > en_score and fi_score >= 0.75


def _convert_run(match: re.Match[str], *, english: bool, finglish: bool) -> str:
    run = match.group()
    words = _LATIN_WORD.findall(run)
    if finglish and is_finglish(words):
        convert = finglish_to_persian
    elif english:
        convert = english_to_persian
    else:
        return run
    return _LATIN_WORD.sub(lambda m: convert(m.group()), run)


def convert_latin(text: str, *, english: bool = True, finglish: bool = True) -> str:
    """Rewrite Latin-script words inside Persian text in Persian script.

    >>> convert_latin("با Google کار می\u200cکنم")
    'با گوگل کار می\u200cکنم'
    >>> convert_latin("salam khubi?")
    'سلام خوبی?'
    """
    if not (english or finglish) or not _LATIN.search(text):
        return text
    return _LATIN_RUN.sub(lambda m: _convert_run(m, english=english, finglish=finglish), text)

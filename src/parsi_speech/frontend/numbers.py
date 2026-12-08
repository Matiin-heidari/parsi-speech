"""Stage 3: verbalization.

Writes out everything a voice cannot read from digits and symbols: cardinals,
ordinals, decimals, percentages, phone numbers, Jalali and Gregorian dates,
times, currency, units and common abbreviations.

Input digits are ASCII (stage 1 converts them).
"""

from __future__ import annotations

import re

from parsi_speech.frontend.chars import FA_LETTERS, ZWNJ

_ONES = ["صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
_TEENS = [
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
]
_TENS = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
_HUNDREDS = [
    "",
    "صد",
    "دویست",
    "سیصد",
    "چهارصد",
    "پانصد",
    "ششصد",
    "هفتصد",
    "هشتصد",
    "نهصد",
]
_SCALES = ["", "هزار", "میلیون", "میلیارد", "تریلیون", "کوادریلیون"]
_AND = " و "

JALALI_MONTHS = [
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
]
GREGORIAN_MONTHS = [
    "ژانویه",
    "فوریه",
    "مارس",
    "آوریل",
    "مه",
    "ژوئن",
    "ژوئیه",
    "اوت",
    "سپتامبر",
    "اکتبر",
    "نوامبر",
    "دسامبر",
]


def _below_thousand(n: int) -> list[str]:
    parts: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 10 <= rest < 20:
        parts.append(_TEENS[rest - 10])
    else:
        tens, ones = divmod(rest, 10)
        if tens:
            parts.append(_TENS[tens])
        if ones:
            parts.append(_ONES[ones])
    return parts


def number_to_words(n: int) -> str:
    """Write an integer in Persian words.

    >>> number_to_words(1405)
    'هزار و چهارصد و پنج'
    >>> number_to_words(2_500_000)
    'دو میلیون و پانصد هزار'
    >>> number_to_words(-7)
    'منفی هفت'
    """
    if n < 0:
        return "منفی " + number_to_words(-n)
    if n == 0:
        return _ONES[0]
    if n >= 1000 ** len(_SCALES):
        return digits_to_words(str(n))
    groups: list[str] = []
    scale = 0
    while n:
        n, group = divmod(n, 1000)
        if group:
            words = _AND.join(_below_thousand(group))
            if scale == 1 and group == 1:
                words = _SCALES[1]  # «هزار», not «یک هزار»
            elif scale:
                words = f"{words} {_SCALES[scale]}"
            groups.append(words)
        scale += 1
    return _AND.join(reversed(groups))


def ordinal_words(n: int, *, suffix: str = "م") -> str:
    """Write an ordinal number. ``suffix`` is «م» (سوم) or «مین» (سومین).

    >>> ordinal_words(3), ordinal_words(21), ordinal_words(30, suffix="مین")
    ('سوم', 'بیست و یکم', 'سی\u200cامین')
    >>> ordinal_words(1, suffix="مین")
    'اولین'
    """
    if n == 1 and suffix == "مین":
        return "اولین"
    words = number_to_words(n)
    if words.endswith("سه"):
        return words[:-2] + "سو" + suffix
    if words.endswith("سی"):
        return words + ZWNJ + "ا" + suffix
    return words + suffix


def _group_words(group: str) -> str:
    """One spoken group of a phone number: «۱۲۳» -> «صد و بیست و سه», «۰۵» -> «صفر پنج»."""
    if group.startswith("0"):
        return digits_to_words(group)
    return number_to_words(int(group))


def _split_rest(digits: str) -> list[str]:
    """Split a subscriber number as it is read: 1234567 -> 123 45 67, 88776655 -> 88 77 66 55."""
    groups = []
    if len(digits) % 2:
        groups.append(digits[:3])
        digits = digits[3:]
    groups += [digits[i : i + 2] for i in range(0, len(digits), 2)]
    return [g for g in groups if g]


def phone_to_words(number: str, *, country: str = "") -> str:
    """Read a phone number in groups, the way Iranians say it.

    The leading «۰» is read on its own, then the mobile operator code (3 digits)
    or area code (2 digits), then the rest in groups of two (three first when odd).

    >>> phone_to_words("09121234567")
    'صفر نهصد و دوازده صد و بیست و سه چهل و پنج شصت و هفت'
    >>> phone_to_words("021-88776655")
    'صفر بیست و یک هشتاد و هشت هفتاد و هفت شصت و شش پنجاه و پنج'
    >>> phone_to_words("912 123 4567", country="98")
    'مثبت نود و هشت نهصد و دوازده صد و بیست و سه چهل و پنج شصت و هفت'
    """
    digits = "".join(ch for ch in number if ch.isdigit())
    words: list[str] = []
    if country:
        words += ["مثبت", number_to_words(int(country))]
    elif digits.startswith("0"):
        words.append("صفر")
        digits = digits[1:]
    code_len = 3 if digits.startswith("9") else 2
    words.append(_group_words(digits[:code_len]))
    words += [_group_words(g) for g in _split_rest(digits[code_len:])]
    return " ".join(words)


def digits_to_words(digits: str) -> str:
    """Read a digit string one digit at a time.

    >>> digits_to_words("0912")
    'صفر نه یک دو'
    """
    return " ".join(_ONES[int(d)] for d in digits if d.isdigit())


_FRACTION_NAMES = {1: "دهم", 2: "صدم", 3: "هزارم"}


def decimal_to_words(integer: str, fraction: str) -> str:
    """Read a decimal number: «۲.۵» -> «دو و نیم», «۲.۲» -> «دو و دو دهم».

    >>> decimal_to_words("2", "5")
    'دو و نیم'
    >>> decimal_to_words("0", "5")
    'نیم'
    >>> decimal_to_words("2", "2")
    'دو و دو دهم'
    >>> decimal_to_words("0", "25")
    'بیست و پنج صدم'
    >>> decimal_to_words("3", "14159")
    'سه ممیز یک چهار یک پنج نه'
    """
    whole = int(integer) if integer else 0
    if fraction == "5":
        return "نیم" if whole == 0 else f"{number_to_words(whole)}{_AND}نیم"
    if len(fraction) in _FRACTION_NAMES:
        frac_value = int(fraction)
        if frac_value == 0:
            return number_to_words(whole)
        frac = f"{number_to_words(frac_value)} {_FRACTION_NAMES[len(fraction)]}"
        return frac if whole == 0 else f"{number_to_words(whole)}{_AND}{frac}"
    return f"{number_to_words(whole)} ممیز {digits_to_words(fraction)}"


# ----------------------------------------------------------------- patterns

_NOT_ALNUM_BEFORE = r"(?<![A-Za-z0-9.,/:])"
_NOT_ALNUM_AFTER = r"(?![A-Za-z0-9])"

_ABBREVIATIONS = [
    (re.compile(r"ه\s?\.\s?ش\s?\.?(?![" + FA_LETTERS + "])"), "هجری شمسی"),
    (re.compile(r"ه\s?\.\s?ق\s?\.?(?![" + FA_LETTERS + "])"), "هجری قمری"),
    (re.compile(r"ق\s?\.\s?م\s?\.?(?![" + FA_LETTERS + "])"), "قبل از میلاد"),
    (re.compile(r"ج\s?\.\s?ا\s?\.\s?ا\s?\.?(?![" + FA_LETTERS + "])"), "جمهوری اسلامی ایران"),
    (re.compile(r"\(\s?عج\s?\)"), "عجل" + ZWNJ + "الله تعالی فرجه"),
    (re.compile(r"\(\s?ع\s?\)"), "علیه" + ZWNJ + "السلام"),
    (re.compile(r"\(\s?ص\s?\)"), "صلی" + ZWNJ + "الله علیه و آله"),
    (re.compile(r"\(\s?ره\s?\)"), "رحمة" + ZWNJ + "الله علیه"),
    (re.compile(r"\(\s?س\s?\)"), "سلام" + ZWNJ + "الله علیها"),
]
# «۲۰۲۶ م» -> «۲۰۲۶ میلادی» (a lone «م» after a 3-4 digit year)
_YEAR_M = re.compile(r"(?<![0-9])([0-9]{3,4}) ?م\.?(?![" + FA_LETTERS + "])")

# 1405/09/12, 2026-12-03, 12/09/1405
_DATE_YMD = re.compile(
    _NOT_ALNUM_BEFORE + r"([0-9]{4})([/\-.])([0-9]{1,2})\2([0-9]{1,2})" + _NOT_ALNUM_AFTER
)
_DATE_DMY = re.compile(
    _NOT_ALNUM_BEFORE + r"([0-9]{1,2})([/\-.])([0-9]{1,2})\2([0-9]{4})" + _NOT_ALNUM_AFTER
)
# 14:30, 8:05:10
_TIME = re.compile(
    _NOT_ALNUM_BEFORE + r"([0-9]{1,2}):([0-5][0-9])(?::([0-5][0-9]))?" + _NOT_ALNUM_AFTER
)
# 3:1 (a score or ratio)
_RATIO = re.compile(_NOT_ALNUM_BEFORE + r"([0-9]+):([0-9]+)" + _NOT_ALNUM_AFTER)
# +98 912 ..., 0912..., 021-8888...: digit by digit
_PHONE = re.compile(
    r"(?<![A-Za-z0-9,.])(\+[0-9]{1,3}[ \-]?)?(0[0-9]{2,}(?:[ \-][0-9]{2,})*)" + _NOT_ALNUM_AFTER
)
_INTL_PHONE = re.compile(r"(?<![A-Za-z0-9])\+([0-9]{1,3})[ \-]?([0-9]{2,}(?:[ \-][0-9]{2,})+)")

_NUM = r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?"
# 25%, %25
_PERCENT = re.compile(rf"(?:({_NUM}) ?%|%({_NUM}))")
_CURRENCY_SYMBOLS = {"$": "دلار", "€": "یورو", "£": "پوند", "¥": "ین", "₺": "لیر", "﷼": "ریال"}
_CURRENCY_CODES = {
    "USD": "دلار",
    "EUR": "یورو",
    "GBP": "پوند",
    "IRR": "ریال",
    "IRT": "تومان",
    "AED": "درهم",
    "TRY": "لیر",
    "BTC": "بیت" + ZWNJ + "کوین",
}
_CURRENCY_BEFORE = re.compile(rf"([$€£¥₺]) ?({_NUM})")
_CURRENCY_AFTER = re.compile(rf"({_NUM}) ?([$€£¥₺﷼])")
_CURRENCY_CODE = re.compile(rf"({_NUM}) ?({'|'.join(_CURRENCY_CODES)})(?![A-Za-z])")
# «۹۹.۹۹ دلار»: a decimal amount followed by a currency written as a word
_CURRENCY_WORD = re.compile(rf"([0-9]+\.[0-9]{{1,2}}) (دلار|یورو)(?![{FA_LETTERS}])")

_UNITS = {
    "km/h": "کیلومتر بر ساعت",
    "m/s": "متر بر ثانیه",
    "°C": "درجه سانتی" + ZWNJ + "گراد",
    "°F": "درجه فارنهایت",
    "mAh": "میلی" + ZWNJ + "آمپر ساعت",
    "km": "کیلومتر",
    "cm": "سانتی" + ZWNJ + "متر",
    "mm": "میلی" + ZWNJ + "متر",
    "kg": "کیلوگرم",
    "mg": "میلی" + ZWNJ + "گرم",
    "ml": "میلی" + ZWNJ + "لیتر",
    "TB": "ترابایت",
    "GB": "گیگابایت",
    "MB": "مگابایت",
    "KB": "کیلوبایت",
    "GHz": "گیگاهرتز",
    "MHz": "مگاهرتز",
    "Hz": "هرتز",
    "kW": "کیلووات",
    "W": "وات",
    "V": "ولت",
    "ms": "میلی" + ZWNJ + "ثانیه",
    "m": "متر",
    "g": "گرم",
    "l": "لیتر",
    "L": "لیتر",
    "°": "درجه",
}
_UNIT = re.compile(
    rf"({_NUM}) ?({'|'.join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))})"
    r"(?![A-Za-z0-9])"
)
# 21ام, 3م, 2مین, 30امین (also with a half-space before the suffix)
_ORDINAL = re.compile(r"(?<![0-9.])([0-9]+)\u200c?(امین|مین|ام|م)(?![" + FA_LETTERS + "])")
# 10-20 -> «ده تا بیست» (exactly two numbers, no leading zero)
_RANGE = re.compile(r"(?<![0-9\-/.])([1-9][0-9]{0,3}) ?[-–] ?([1-9][0-9]{0,3})(?![0-9\-/.])")
# «۲/۵» is a decimal in Persian writing; dates were handled first.
_SLASH_DECIMAL = re.compile(r"(?<![0-9/])([0-9]+)/([0-9]{1,3})(?![0-9/])")
_NEGATIVE = re.compile(r"(?:(?<=^)|(?<=[\s(«]))-(?=[0-9])")
_NUMBER = re.compile(r"(?<![A-Za-z])([0-9]+(?:,[0-9]{3})*)(?:\.([0-9]+))?(?![A-Za-z])")
_DIGIT = re.compile(r"[0-9]")


def _number_words(text: str) -> str:
    """Words for a matched number string, which may hold separators or a decimal."""
    text = text.replace(",", "")
    if "." in text:
        integer, _, fraction = text.partition(".")
        return decimal_to_words(integer, fraction)
    if len(text) > 1 and text.startswith("0"):
        return digits_to_words(text)
    return number_to_words(int(text))


def _date(year: int, month: int, day: int) -> str | None:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    if 1200 <= year <= 1499:
        months = JALALI_MONTHS
    elif 1600 <= year <= 2199:
        months = GREGORIAN_MONTHS
    else:
        return None
    return f"{number_to_words(day)} {months[month - 1]} {number_to_words(year)}"


def _sub_date_ymd(m: re.Match[str]) -> str:
    return _date(int(m.group(1)), int(m.group(3)), int(m.group(4))) or m.group()


def _sub_date_dmy(m: re.Match[str]) -> str:
    return _date(int(m.group(4)), int(m.group(3)), int(m.group(1))) or m.group()


def _sub_time(m: re.Match[str]) -> str:
    hour, minute, second = int(m.group(1)), int(m.group(2)), m.group(3)
    if hour > 24:
        return m.group()
    out = number_to_words(hour)
    if minute:
        out += f"{_AND}{number_to_words(minute)} دقیقه"
    if second and int(second):
        out += f"{_AND}{number_to_words(int(second))} ثانیه"
    return out


def _sub_phone(m: re.Match[str]) -> str:
    number = m.group(2)
    if sum(ch.isdigit() for ch in number) >= 10:
        return phone_to_words(number)
    return digits_to_words(number)  # short codes such as «۰۰۷»


def _sub_intl_phone(m: re.Match[str]) -> str:
    return phone_to_words(m.group(2), country=m.group(1))


_CENTS = {"دلار": "سنت", "یورو": "سنت"}


def _money(amount: str, currency: str) -> str:
    """Read an amount: «1.5», «دلار» -> «یک دلار و پنجاه سنت». Other currencies stay decimals."""
    amount = amount.replace(",", "")
    integer, dot, fraction = amount.partition(".")
    sub = _CENTS.get(currency)
    if dot and sub and 1 <= len(fraction) <= 2:
        cents = int(fraction.ljust(2, "0"))
        out = f"{number_to_words(int(integer or 0))} {currency}"
        return out if cents == 0 else f"{out}{_AND}{number_to_words(cents)} {sub}"
    return f"{_number_words(amount)} {currency}"


def _sub_percent(m: re.Match[str]) -> str:
    return f"{_number_words(m.group(1) or m.group(2))} درصد"


def _sub_unit(m: re.Match[str]) -> str:
    return f"{_number_words(m.group(1))} {_UNITS[m.group(2)]}"


def _sub_ordinal(m: re.Match[str]) -> str:
    suffix = "مین" if m.group(2).endswith("مین") else "م"
    return ordinal_words(int(m.group(1)), suffix=suffix)


def _sub_number(m: re.Match[str]) -> str:
    return _number_words(m.group())


def verbalize(text: str) -> str:
    """Write numbers, dates, times, money, units and abbreviations as words.

    >>> verbalize("ساعت 14:30 روز 1405/09/12")
    'ساعت چهارده و سی دقیقه روز دوازده آذر هزار و چهارصد و پنج'
    >>> verbalize("25% تخفیف، فقط $10")
    'بیست و پنج درصد تخفیف، فقط ده دلار'
    """
    if "." in text or "(" in text:
        for pattern, words in _ABBREVIATIONS:
            text = pattern.sub(words, text)
    if not _DIGIT.search(text):
        return text
    text = _YEAR_M.sub(r"\1 میلادی", text)
    if "/" in text or "-" in text or "." in text:
        text = _DATE_YMD.sub(_sub_date_ymd, text)
        text = _DATE_DMY.sub(_sub_date_dmy, text)
    if ":" in text:
        text = _TIME.sub(_sub_time, text)
        text = _RATIO.sub(
            lambda m: f"{_number_words(m.group(1))} به {_number_words(m.group(2))}", text
        )
    if "+" in text:
        text = _INTL_PHONE.sub(_sub_intl_phone, text)
    text = _PHONE.sub(_sub_phone, text)
    if "%" in text:
        text = _PERCENT.sub(_sub_percent, text)
    text = _CURRENCY_BEFORE.sub(lambda m: _money(m.group(2), _CURRENCY_SYMBOLS[m.group(1)]), text)
    text = _CURRENCY_AFTER.sub(lambda m: _money(m.group(1), _CURRENCY_SYMBOLS[m.group(2)]), text)
    text = _CURRENCY_CODE.sub(lambda m: _money(m.group(1), _CURRENCY_CODES[m.group(2)]), text)
    text = _CURRENCY_WORD.sub(lambda m: _money(m.group(1), m.group(2)), text)
    text = _UNIT.sub(_sub_unit, text)
    text = _ORDINAL.sub(_sub_ordinal, text)
    if "-" in text or "–" in text:
        text = _RANGE.sub(
            lambda m: f"{_number_words(m.group(1))} تا {_number_words(m.group(2))}", text
        )
        text = _NEGATIVE.sub("منفی ", text)
    if "/" in text:
        text = _SLASH_DECIMAL.sub(lambda m: decimal_to_words(m.group(1), m.group(2)), text)
    return _NUMBER.sub(_sub_number, text)

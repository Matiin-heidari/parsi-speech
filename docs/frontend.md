# Text front-end

Persian voices stumble on digits, symbols, missing half-spaces and Latin
letters. `ps.normalize()` rewrites all of these as plain Persian words, and
`ps.say()` runs it for you. The examples on this page are checked by the tests.

```pycon
>>> import parsi_speech as ps

```

## Characters and half-spaces

Arabic letters become Persian ones, and broken half-spaces are repaired.
Words that only look like a prefix or a plural stay intact.

```pycon
>>> print(ps.normalize("كتاب ها را مي خوانم"))
کتاب‌ها را می‌خوانم
>>> print(ps.normalize("میز تنها"))
میز تنها

```

## Numbers, dates and times

```pycon
>>> print(ps.normalize("۲۵٪ تخفیف"))
بیست و پنج درصد تخفیف
>>> print(ps.normalize("۱۴۰۵/۰۹/۱۲"))
دوازده آذر هزار و چهارصد و پنج
>>> print(ps.normalize("ساعت 14:30"))
ساعت چهارده و سی دقیقه
>>> print(ps.normalize("۱۰-۲۰ نفر"))
ده تا بیست نفر

```

## English and Finglish

```pycon
>>> print(ps.normalize("با iPhone و AI"))
با آیفون و ای‌آی
>>> print(ps.normalize("salam khubi?"))
سلام خوبی؟

```

## Formal and informal

`style="informal"` changes how words are pronounced, not the grammar.

```pycon
>>> print(ps.normalize("ساعت ۱۴ می‌خواهم بروم.", style="informal"))
ساعت چارده می‌خوام برم.

```

## Turning stages off

Every stage has a switch: `zwnj`, `verbalize`, `english`, `finglish` and
`punctuation`.

```pycon
>>> print(ps.normalize("۲۵ نفر", verbalize=False))
۲۵ نفر

```

## Ezafe

The Ezafe is not written in Persian script, so it is added in the next step,
when the text becomes phonemes. `ps.phonemize("کتاب خوب")` gives `ketAb-e xub`.
Correct single words with a lexicon: `ps.G2P(lexicon={"تهران": "tehrAn"})`.

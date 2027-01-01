<div align="center">

# parsi-speech

**Persian speech in three lines of Python: offline, CPU-friendly, with a text front-end that actually understands Persian.**

[![CI](https://github.com/OWNER/parsi-speech/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/parsi-speech/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/parsi-speech.svg)](https://pypi.org/project/parsi-speech/)
[![Python](https://img.shields.io/pypi/pyversions/parsi-speech.svg)](https://pypi.org/project/parsi-speech/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[فارسی](README.fa.md) · [Models](MODELS.md) · [Contributing](CONTRIBUTING.md)

</div>

> **Status: v0.5, early.** The text front-end, G2P with Ezafe, text-to-speech, speech
> recognition, the `parsi` CLI and an OpenAI-compatible server work today (see [Roadmap](#roadmap)).

## Why this exists

Good Persian TTS and ASR models now exist, but each needs its own setup, and
they all share one weak spot: **the text front-end**. Persian script drops
short vowels and the Ezafe, so numbers, dates, half-spaces (ZWNJ), English
words and informal text all break pronunciation:

| You write | The problem | parsi-speech gives the model |
|---|---|---|
| `۱۴۰۵/۰۹/۱۲` | digits and slashes a voice cannot read | دوازده آذر هزار و چهارصد و پنج |
| `25% تخفيف` | Latin digits, a symbol, Arabic ي | بیست و پنج درصد تخفیف |
| `می شود` | a space instead of a half-space splits the word | می‌شود |
| `با iPhone و AI` | Latin letters most Persian voices drop | با آیفون و ای‌آی |
| `salam khubi?` | Persian typed in Latin letters (Finglish) | سلام خوبی؟ |

parsi-speech fixes this once, for every model.

## Install

```bash
pip install parsi-speech
```

Python 3.11 to 3.14, on Linux, macOS and Windows. The core install depends only
on `typer` (CLI), `numpy` and `onnxruntime` (models), and never imports PyTorch
or GPL code.

## Quickstart

```python
import parsi_speech as ps

ps.normalize("امروز ۱۲ آذر ۱۴۰۵ است.")
# 'امروز دوازده آذر هزار و چهارصد و پنج است.'

ps.normalize("مي شود 25% تخفيف")
# 'می‌شود بیست و پنج درصد تخفیف'

ps.split_sentences("سلام. حالت چطور است؟ خوبم!")
# ['سلام.', 'حالت چطور است؟', 'خوبم!']

# G2P with Ezafe (downloads a 33 MB model on first use)
ps.phonemize("کتابِ جدیدِ من روی میز است")
# 'ketAb-e jadid-e man ru-ye miz ?ast'
ps.phonemize("کتاب خوب", format="ipa")
# 'ketɒːbe xuːb'

# Text-to-speech (downloads a 76 MB voice on first use)
audio = ps.say("امروز ۱۲ آذر است. ساعت 14:30 جلسه داریم.")
audio.save("today.wav")
ps.say("سلام", voice="amir", speed=1.1).save("salam.wav")

# Speech recognition (downloads a 232 MB model on first use)
t = ps.transcribe("talk.wav")
t.text
t.to_srt("talk.srt")      # also .to_vtt(), .to_json(), .segments, .words
```

From the command line:

```bash
parsi normalize "ساعت 14:30 جلسه داریم"
# ساعت چهارده و سی دقیقه جلسه داریم

cat book.txt | parsi normalize --split > sentences.txt

parsi phonemize "من قدر تو را می‌دانم"
# man qadr-e to rA midAnam

parsi say "سلام دنیا" -o salam.wav
parsi say -f book.txt -o book.wav --voice amir
parsi voices

parsi listen talk.wav               # prints the text
parsi listen talk.mp3 -o talk.srt   # .srt, .vtt, .json or .txt

parsi models list                   # licenses, sizes, what is downloaded
parsi models pull                   # download the default models now
```

## What the front-end handles

| Stage | Examples |
|---|---|
| **Characters** | Arabic ي ك → Persian ی ک · Persian/Arabic/Latin digits unified · tatweel, bidi marks and presentation forms removed · ZWNJ look-alikes fixed · useful diacritics (اصلاً، کتابِ) kept |
| **Half-spaces** | می شود → می‌شود · میخوام → می‌خوام · کتاب ها → کتاب‌ها · بزرگتر → بزرگ‌تر · خانه ی → خانه‌ی, while میز، میوه، تنها and دختر stay intact |
| **Numbers** | cardinals up to trillions · decimals (۲٫۵ → دو و نیم, ۲٫۲ → دو و دو دهم) · ordinals (۳ام → سوم, ۲۱مین → بیست و یکمین) · negatives · percentages · ranges (۱۰-۲۰ → ده تا بیست) · phone numbers in spoken groups (۰۹۱۲… → صفر نهصد و دوازده …) · dollars and cents |
| **Dates and times** | Jalali and Gregorian (detected by year) · ۱۴:۳۰ → چهارده و سی دقیقه · ه.ش، ه.ق، ق.م، م |
| **Money and units** | $ € £ ریال تومان USD · km, kg, °C, GB, km/h, mAh … |
| **Latin script** | English pronunciation lexicon (Google → گوگل) · acronyms spelled out (AI → ای‌آی) · rule-based fallback · Finglish detected and converted |
| **Punctuation** | ؟ ، ؛ · spacing around marks and quotes · repeated marks collapsed |
| **Sentence splitting** | at . ! ؟ ؛ and newlines, long sentences broken at clauses, for TTS |

Every stage can be turned off: `ps.normalize(text, verbalize=False, english=False)`.
All behaviour is pinned by 260 hand-written test sentences in
[`tests/frontend/fixtures`](tests/frontend/fixtures), and normalizing 10,000
sentences takes about a third of a second on a laptop CPU.

## G2P: phonemes with Ezafe

Persian script does not write short vowels or the Ezafe, so «کتاب خوب» could be
read *ketāb xub* or *ketāb-e xub*. `ps.phonemize()` runs
[persian-g2p-tiny](https://huggingface.co/mehdi-hf/persian-g2p-tiny), a small
byte-level T5 that reads the whole clause, marks the Ezafe and picks the right
reading of homographs (*qadr* vs *qadar*). It runs in plain numpy at about
0.08 s per sentence on a laptop CPU, with no PyTorch.

On [SentenceBench](https://huggingface.co/datasets/MahtaFetrat/SentenceBench)
(400 sentences) it scores PER 3.2% and matches or beats the Homo-GE2PE baseline
on PER, WER and Ezafe F1; see [MODELS.md](MODELS.md#g2p-grapheme-to-phoneme).
Teach it words it gets wrong: `ps.G2P(lexicon={"تهران": "tehrAn"})`.

## Text-to-speech

`ps.say()` normalizes the text, splits it into sentences, phonemizes each one
with the Ezafe marked and reads it with a VITS voice in onnxruntime. A whole
book chapter becomes one WAV file with natural pauses and no clicks.
Synthesis runs about 30× faster than real time on a laptop CPU.

| Voice | License | Notes |
|---|---|---|
| `persian-tts` (default) | CC-BY-4.0, credit required | 7 speakers: `ps.say(text, speaker="psd_M04")`; by Ali Fathi |
| `amir`, `ganji`, `ganji-adabi` | MIT | Piper voices, one speaker each |

Two reading styles: `"formal"` (the default, like a newsreader or audiobook)
and `"informal"` for everyday speech, which changes pronunciation only
(«چهارده» → *chārdah*, «می‌خواهم» → *mikhām*, «خوب است» → *khube*):
`ps.say(text, style="informal")` or `parsi say --informal`.

These voices were trained on espeak-ng phonemes. espeak-ng is GPL, so
parsi-speech writes the same symbols from its own G2P instead.

**Does the front-end help?** We synthesized 100 fixture sentences (numbers,
dates, units, English words, informal text …) and transcribed them with the
Shenava ASR model; lower character error rate means more intelligible speech:

| Voice | espeak-ng on raw text (what Piper does) | espeak-ng on our normalized text | parsi-speech (no espeak-ng) |
|---|---|---|---|
| `persian-tts` | 45.1% | 13.0% | **12.8%** |
| `amir` | 50.7% | 22.2% | **22.0%** |

Normalizing the text is what matters most: it cuts the error rate by about
two thirds. Our own phonemes are as clear as espeak-ng's on the same
normalized text (the voices were trained on espeak-ng output), without
shipping any GPL code. Reproduce with `python benchmarks/tts_bench.py`;
results in [`benchmarks/results/tts.json`](benchmarks/results/tts.json).

## Speech recognition

`ps.transcribe()` runs [Shenava FastConformer 115M](https://huggingface.co/Reza2kn/shenava-fa-fastconformer-115m-onnx-fp16)
(Apache-2.0) in onnxruntime, with the audio features computed in numpy. Audio of
any length is cut at pauses into pieces the model can take; every word comes
with its time, so subtitles (SRT, VTT) line up. WAV files are read out of the
box; mp3, m4a, ogg and video files need [ffmpeg](https://ffmpeg.org) on the
PATH or `pip install parsi-speech[audio]`.

A second model, [Nava](https://huggingface.co/Nimruz/Nava-ct2) (a Whisper
fine-tune, MIT), is an opt-in extra: `pip install parsi-speech[whisper]`, then
`ps.transcribe("talk.wav", model="nava")` or `parsi listen talk.wav -m nava`.
It downloads 1.5 GB and needs no PyTorch, but it is much slower on a CPU:
every piece of audio costs a full 30-second Whisper pass, so short clips run
slower than real time and long recordings about 2-4× faster than real time.
It is the more accurate model, especially on read speech below, and its
authors measured the same on conversational and noisy speech.

| Test set | Model | Clips (minutes) | Word error | Character error | Word error without normalizing | Speed (× real time) |
|---|---|---|---|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) fa_ir test, read Wikipedia sentences | Shenava 115M (default) | 300 (78) | **12.0%** | 4.6% | 13.6% | 34× |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) fa_ir test, read Wikipedia sentences | Nava (`[whisper]` extra) | 300 (78) | **8.6%** | 2.4% | 13.3% | 2.2× |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) fa test, crowd-sourced, informal spellings | Shenava 115M (default) | 500 (42) | **14.2%** | 3.1% | 26.5% | 15× |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) fa test, crowd-sourced, informal spellings | Nava (`[whisper]` extra) | 500 (42) | **13.7%** | 2.9% | 26.4% | 0.8× |

Scores are after `ps.normalize` on both the reference and the output, so
writing differences (digits vs. words, «ي» vs. «ی», half-spaces) don't count as
errors; the last column shows how much that matters. The default model runs
15-35× faster than real time on a laptop CPU, and a 1-hour file takes 1.5 minutes and
about 1.1 GB of memory, which does not grow with the length of the audio.
Reproduce with `python benchmarks/asr_bench.py`; results in
[`benchmarks/results/asr.json`](benchmarks/results/asr.json).

## Server and Docker

`parsi serve` runs the OpenAI audio API on your computer, so programs that
already use it work after changing the base URL:

```bash
pip install "parsi-speech[serve]"
parsi serve --port 8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
client.audio.speech.create(model="default", voice="amir", input="سلام دنیا").write_to_file("salam.mp3")
client.audio.transcriptions.create(model="default", file=open("salam.mp3", "rb")).text
```

Or in a container: `docker build -t parsi-speech .`, then
`docker run -p 127.0.0.1:8000:8000 -v parsi-models:/models parsi-speech`.
Endpoints, options and access keys are described in [docs/server.md](docs/server.md).
There is also a small web demo: [`demo/app.py`](demo/README.md).

## Roadmap

| Release | What you get |
|---|---|
| v0.1 | Text front-end, `ps.normalize()`, `parsi normalize` |
| v0.2 | G2P with Ezafe: `ps.phonemize("کتاب خوب")` → `ketAb-e xub` (numpy, no PyTorch) |
| v0.3 | Text-to-speech on CPU: `ps.say("سلام دنیا").save("hi.wav")`, `parsi say` |
| v0.4 | Speech recognition: `ps.transcribe("talk.mp3").to_srt(...)`, `parsi listen` |
| **v0.5** (now) | OpenAI-compatible `parsi serve`, Docker image, `parsi models`, web demo, docs |
| v1.0 | Hosted demo, warmer voices, first stable release |

The models behind each step, with licenses checked, are listed in [MODELS.md](MODELS.md).

## Contributing

The quickest way to help: **find a sentence parsi-speech gets wrong** and
[open an issue](../../issues/new?template=wrong-pronunciation.yml), or add a
row to the fixtures. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Code: [Apache-2.0](LICENSE). Downloaded models keep their own licenses; see [MODELS.md](MODELS.md).

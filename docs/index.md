# Quickstart

parsi-speech turns Persian text into speech and Persian speech into text. It
runs offline on a plain CPU, without PyTorch.

```bash
pip install parsi-speech
parsi say "سلام دنیا" -o salam.wav
parsi listen salam.wav
```

Python 3.11 or newer, on Linux, macOS and Windows.

## In Python

```python
import parsi_speech as ps

ps.say("امروز ۱۲ آذر است. ساعت 14:30 جلسه داریم.").save("today.wav")
ps.say("می‌خواهم بروم خانه.", style="informal", voice="amir").save("home.wav")

t = ps.transcribe("talk.wav")
t.text
t.to_srt("talk.srt")

ps.normalize("مي شود 25% تخفيف")   # می‌شود بیست و پنج درصد تخفیف
ps.phonemize("کتاب خوب")            # ketAb-e xub
```

## Optional extras

| Install | Adds |
|---|---|
| `parsi-speech[audio]` | reading and writing mp3, flac and ogg |
| `parsi-speech[whisper]` | the Nava model: more accurate, slower, 1.5 GB |
| `parsi-speech[serve]` | the [HTTP server](server.md) |

## Models

Each model is downloaded the first time it is needed, from a fixed revision,
and checked against a known hash. To get them ahead of time:

```bash
parsi models list          # licenses, sizes, what is downloaded
parsi models pull          # the default models, about 340 MB
parsi models pull amir     # one more voice
```

Set `PARSI_SPEECH_HOME` to choose the folder, and `PARSI_SPEECH_OFFLINE=1` to
forbid downloads. The default voice is CC-BY-4.0: if you publish audio made
with it, credit "Persian VITS TTS — created by Ali Fathi".

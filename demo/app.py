"""Gradio demo of parsi-speech, also the app of the Hugging Face Space.

Run it with ``pip install parsi-speech[audio] gradio`` and ``python demo/app.py``.
"""

from __future__ import annotations

import gradio as gr
import numpy as np

import parsi_speech as ps
from parsi_speech.audio import Audio
from parsi_speech.tts.pipeline import VOICES

MAX_CHARS = 1000
MAX_SECONDS = 300

EXAMPLES = [
    "امروز ۱۸ آذر ۱۴۰۵ است و ساعت 14:30 جلسه داریم.",
    "قيمت اين گوشي 25% تخفيف خورده و حالا ۳۲٫۵ ميليون تومان است.",
    "کتاب جدیدم درباره‌ی AI و تاریخ ایران است.",
    "salam, khubi?",
]

Wave = tuple[int, np.ndarray]

CHOICES = [
    (f"{v.name} / {speaker}" if speaker else v.name, f"{v.name}:{speaker or ''}")
    for v in VOICES.values()
    for speaker in (v.speakers or (None,))
]
DEFAULT_CHOICE = next(f"{v.name}:{v.default_speaker or ''}" for v in VOICES.values())


def _wave(audio: Audio) -> Wave | None:
    if not len(audio.samples):
        return None
    return audio.sample_rate, (np.clip(audio.samples, -1, 1) * 32767).astype(np.int16)


def speak(text: str, choice: str, speed: float, informal: bool) -> tuple[Wave | None, ...]:
    """The text read with and without the front-end, what was read, and its phonemes."""
    text = text.strip()
    if not text:
        raise gr.Error("متنی بنویسید / Write some text first")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"حداکثر {MAX_CHARS} نویسه / At most {MAX_CHARS} characters")
    voice, _, speaker = choice.partition(":")
    style = "informal" if informal else "formal"
    options = {"voice": voice, "speaker": speaker or None, "speed": speed}
    with_front_end = ps.say(text, style=style, **options)
    without = ps.say(text, normalize=False, **options)
    return (
        _wave(with_front_end),
        _wave(without),
        ps.normalize(text, style=style),
        ps.phonemize(text),
    )


def listen(recording: Wave | None) -> tuple[str, str]:
    """The transcript of a recording and its subtitles."""
    if recording is None:
        raise gr.Error("صدایی ضبط یا بارگذاری کنید / Record or upload audio first")
    rate, samples = recording
    if len(samples) / rate > MAX_SECONDS:
        raise gr.Error(f"At most {MAX_SECONDS // 60} minutes in this demo")
    if np.issubdtype(samples.dtype, np.integer):
        samples = samples.astype(np.float32) / np.iinfo(samples.dtype).max
    result = ps.transcribe(samples, sample_rate=rate)
    return result.text, result.to_srt()


def build() -> gr.Blocks:
    """The demo page."""
    with gr.Blocks(title="parsi-speech") as page:
        gr.Markdown(
            "# parsi-speech\n"
            "Persian text-to-speech and speech recognition on a plain CPU · "
            "گفتار فارسی، آفلاین و روی CPU"
        )
        with gr.Tab("متن به گفتار · Speak"):
            text = gr.Textbox(
                EXAMPLES[0], label="متن · Text", lines=4, rtl=True, max_length=MAX_CHARS
            )
            with gr.Row():
                voice = gr.Dropdown(CHOICES, value=DEFAULT_CHOICE, label="صدا · Voice")
                speed = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="سرعت · Speed")
                informal = gr.Checkbox(label="محاوره‌ای · Informal")
                show = gr.Checkbox(label="نمایش واج‌ها · Show phonemes")
            button = gr.Button("بخوان · Speak", variant="primary")
            with gr.Row():
                good = gr.Audio(label="با پیش‌پردازش · With the front-end", interactive=False)
                raw = gr.Audio(label="بدون پیش‌پردازش · Without it", interactive=False)
            read = gr.Textbox(label="متن خوانده‌شده · What was read", rtl=True, interactive=False)
            phonemes = gr.Textbox(
                label="واج‌ها · Phonemes (Ezafe marked -e)", visible=False, interactive=False
            )
            show.change(lambda on: gr.update(visible=on), show, phonemes)
            button.click(speak, [text, voice, speed, informal], [good, raw, read, phonemes])
            gr.Examples(EXAMPLES, text)
        with gr.Tab("گفتار به متن · Listen"):
            recording = gr.Audio(label="صدا · Audio", sources=["microphone", "upload"])
            listen_button = gr.Button("بنویس · Transcribe", variant="primary")
            transcript = gr.Textbox(label="متن · Transcript", lines=4, rtl=True)
            subtitles = gr.Textbox(label="زیرنویس · Subtitles (SRT)", lines=6, rtl=True)
            listen_button.click(listen, recording, [transcript, subtitles])
        credits = " · ".join(v.attribution for v in VOICES.values() if v.attribution)
        gr.Markdown(f"Default voice: {credits}, CC-BY-4.0. Code: Apache-2.0.")
    return page


if __name__ == "__main__":
    build().launch()

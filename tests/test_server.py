"""``parsi serve``: the OpenAI-compatible HTTP API."""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("soundfile")

from fastapi.testclient import TestClient

from parsi_speech import server
from parsi_speech.asr.base import Segment, Word
from parsi_speech.asr.pipeline import Transcript
from parsi_speech.audio import Audio, encode, load_wav
from tests.conftest import require_model

TONE = Audio(0.3 * np.sin(np.arange(22050) / 8).astype(np.float32), 22050)


class FakeSynthesizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def say(self, text: str, **options: Any) -> Audio:
        self.calls.append({"text": text, **options})
        return TONE if text.strip("؟!. ") else Audio(TONE.samples[:0], 22050)


class FakeRecognizer:
    def __init__(self) -> None:
        self.heard: list[Audio] = []

    def transcribe(self, audio: Audio) -> Transcript:
        self.heard.append(audio)
        words = [Word(0.0, 0.5, "سلام"), Word(0.5, 1.0, "دنیا")]
        return Transcript([Segment(0.0, 1.0, "سلام دنیا")], words, duration=1.0)


@pytest.fixture
def synth(monkeypatch: pytest.MonkeyPatch) -> FakeSynthesizer:
    fake = FakeSynthesizer()
    monkeypatch.setattr(server, "default_synthesizer", lambda: fake)
    return fake


@pytest.fixture
def recognizer(monkeypatch: pytest.MonkeyPatch) -> FakeRecognizer:
    fake = FakeRecognizer()
    monkeypatch.setattr(server, "default_recognizer", lambda model: fake)
    return fake


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(server.create_app()) as c:
        yield c


def upload(client: TestClient, **data: Any) -> Any:
    files = {"file": ("a.wav", encode(TONE), "audio/wav")}
    return client.post("/v1/audio/transcriptions", files=files, data=data)


def test_health_models_and_voices(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    ids = {m["id"] for m in client.get("/v1/models").json()["data"]}
    assert {"persian-tts", "amir", "shenava-fa-115m", "nava"} <= ids
    voices = client.get("/v1/audio/voices").json()["voices"]
    default = next(v for v in voices if v["default"])
    assert "Ali Fathi" in default["attribution"]  # CC-BY credit must be visible


def test_speech_passes_every_option_on(client: TestClient, synth: FakeSynthesizer) -> None:
    body = {
        "model": "tts-1",
        "input": "سلام",
        "voice": "persian-tts:psd_M12",
        "speed": 1.5,
        "style": "informal",
        "response_format": "wav",
    }
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert load_wav(io.BytesIO(r.content)).duration == TONE.duration
    assert synth.calls == [
        {
            "text": "سلام",
            "voice": "persian-tts",
            "speaker": "psd_M12",
            "speed": 1.5,
            "style": "informal",
        }
    ]


@pytest.mark.parametrize(
    ("format", "magic"), [("mp3", None), ("opus", b"OggS"), ("flac", b"fLaC"), ("pcm", None)]
)
def test_speech_formats(
    client: TestClient, synth: FakeSynthesizer, format: str, magic: bytes | None
) -> None:
    import soundfile

    body = {"model": "tts-1", "input": "سلام", "voice": "alloy", "response_format": format}
    data = client.post("/v1/audio/speech", json=body).content
    if format == "pcm":
        assert len(data) == 2 * 24000
        return
    if magic:
        assert data.startswith(magic)
    samples, rate = soundfile.read(io.BytesIO(data))
    assert len(samples) / rate == pytest.approx(TONE.duration, abs=0.15)


def test_mp3_is_the_default_format(client: TestClient, synth: FakeSynthesizer) -> None:
    r = client.post("/v1/audio/speech", json={"input": "سلام"})
    assert r.headers["content-type"] == "audio/mpeg"


@pytest.mark.parametrize(
    ("change", "status", "param"),
    [
        ({"input": ""}, 400, "input"),
        ({"input": "؟"}, 400, "input"),
        ({"voice": "nobody"}, 400, "voice"),
        ({"voice": "amir:mana"}, 400, "voice"),
        ({"model": "llama"}, 404, "model"),
        ({"speed": 9}, 400, "speed"),
        ({"response_format": "aac"}, 400, "response_format"),
    ],
)
def test_speech_errors_use_the_openai_format(
    client: TestClient, synth: FakeSynthesizer, change: dict[str, Any], status: int, param: str
) -> None:
    r = client.post("/v1/audio/speech", json={"input": "سلام", **change})
    assert r.status_code == status
    assert r.json()["error"]["param"] == param
    assert r.json()["error"]["message"]


def test_transcription_formats(client: TestClient, recognizer: FakeRecognizer) -> None:
    assert upload(client, model="whisper-1").json() == {"text": "سلام دنیا"}
    assert upload(client, response_format="text").text == "سلام دنیا\n"
    assert "00:00:00,000 --> 00:00:01,000" in upload(client, response_format="srt").text
    assert upload(client, response_format="vtt").text.startswith("WEBVTT")
    assert recognizer.heard[0].duration == TONE.duration


def test_transcription_verbose_json(client: TestClient, recognizer: FakeRecognizer) -> None:
    body = upload(client, response_format="verbose_json").json()
    assert body["duration"] == 1.0
    assert body["segments"][0]["text"] == "سلام دنیا"
    assert "words" not in body
    data = {"response_format": "verbose_json", "timestamp_granularities[]": ["word"]}
    body = upload(client, **data).json()
    assert body["words"][1] == {"word": "دنیا", "start": 0.5, "end": 1.0}
    assert "segments" not in body


def test_transcription_errors(client: TestClient, recognizer: FakeRecognizer) -> None:
    assert upload(client, language="en").status_code == 400
    assert upload(client, model="llama").status_code == 404
    assert client.post("/v1/audio/transcriptions").json()["error"]["param"] == "file"
    junk = {"file": ("../../x.mp3", b"this is not audio", "audio/mpeg")}
    r = client.post("/v1/audio/transcriptions", files=junk)
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "file"


def test_api_key(synth: FakeSynthesizer) -> None:
    client = TestClient(server.create_app(api_key="test-key"))
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    for wrong in ("Bearer no", "test-key", "Bearer کلید".encode()):
        assert client.get("/v1/models", headers={"Authorization": wrong}).status_code == 401
    good = {"Authorization": "Bearer test-key"}
    assert client.get("/v1/models", headers=good).status_code == 200


def test_large_uploads_are_refused(recognizer: FakeRecognizer) -> None:
    client = TestClient(server.create_app(max_upload_mb=1))
    for size in (3 << 20, (1 << 20) + 10):  # by request length, then by file size
        files = {"file": ("a.wav", b"\0" * size, "audio/wav")}
        assert client.post("/v1/audio/transcriptions", files=files).status_code == 413
    assert not recognizer.heard


@pytest.mark.model
def test_real_round_trip(client: TestClient) -> None:
    for name in ("persian-g2p-tiny", "persian-tts", "shenava-fa-115m"):
        require_model(name)
    speech = client.post("/v1/audio/speech", json={"input": "سلام دنیا، امروز هوا خوب است."})
    files = {"file": ("salam.mp3", speech.content, "audio/mpeg")}
    text = client.post("/v1/audio/transcriptions", files=files).json()["text"]
    assert "سلام" in text
    assert "هوا" in text

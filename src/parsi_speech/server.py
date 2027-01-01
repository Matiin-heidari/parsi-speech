"""The HTTP server behind ``parsi serve`` (needs ``pip install parsi-speech[serve]``).

It speaks the OpenAI audio API, so existing clients work by changing their
base URL to ``http://127.0.0.1:8000/v1``:

- ``POST /v1/audio/speech``: text to audio
- ``POST /v1/audio/transcriptions``: audio to text or subtitles
- ``GET /v1/models`` and ``GET /v1/audio/voices``: what is available
- ``GET /health``: for container health checks
"""

from __future__ import annotations

import json
import secrets
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from parsi_speech import __version__, registry
from parsi_speech.asr.pipeline import ASR_MODELS, Transcript, default_recognizer, load_audio
from parsi_speech.audio import encode
from parsi_speech.tts.pipeline import DEFAULT_VOICE, VOICES, default_synthesizer

#: Voice names of the OpenAI API. Clients often send one without asking the
#: user, so they all mean the default voice here.
OPENAI_VOICES = frozenset(
    {
        "alloy",
        "ash",
        "ballad",
        "cedar",
        "coral",
        "echo",
        "fable",
        "marin",
        "nova",
        "onyx",
        "sage",
        "shimmer",
        "verse",
    }
)

MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}

MAX_INPUT_CHARS = 50_000


class ApiError(Exception):
    """An error the client sees, in the OpenAI format."""

    def __init__(self, status: int, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.param = status, message, param


def _error(status: int, message: str, param: str | None = None) -> JSONResponse:
    kind = "invalid_request_error" if status < 500 else "server_error"
    body = {"error": {"message": message, "type": kind, "param": param, "code": None}}
    return JSONResponse(body, status_code=status)


class SpeechRequest(BaseModel):
    """Body of ``POST /v1/audio/speech``. ``style`` is a parsi-speech addition."""

    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)
    model: str = "default"
    voice: str = "default"
    response_format: Literal["mp3", "opus", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    style: Literal["formal", "informal"] = "formal"


def resolve_voice(model: str, voice: str) -> tuple[str, str | None]:
    """The voice and speaker a request means.

    ``voice`` is a voice name, ``name:speaker`` for a multi-speaker voice, or
    an OpenAI voice name (the default voice). A voice name also works as
    ``model``, for clients that only let the user set that.

    >>> resolve_voice("tts-1", "alloy")
    ('persian-tts', None)
    >>> resolve_voice("default", "persian-tts:psd_M12")
    ('persian-tts', 'psd_M12')
    >>> resolve_voice("amir", "alloy")
    ('amir', None)
    """
    if model in VOICES:
        fallback = model
    elif model == "default" or model.startswith(("tts-", "gpt-")):
        fallback = DEFAULT_VOICE
    else:
        raise ApiError(404, f"unknown model {model!r} (use 'default' or a voice name)", "model")
    name, _, speaker = voice.partition(":")
    if name == "default" or name in OPENAI_VOICES:
        name = fallback
    if name not in VOICES:
        raise ApiError(400, f"unknown voice {name!r} (available: {', '.join(VOICES)})", "voice")
    if speaker and speaker not in VOICES[name].speakers:
        known = ", ".join(VOICES[name].speakers) or "none"
        raise ApiError(400, f"unknown speaker {speaker!r} of {name} (available: {known})", "voice")
    return name, speaker or None


def resolve_asr_model(model: str) -> str:
    """The speech recognition model a request means.

    >>> resolve_asr_model("whisper-1")
    'shenava-fa-115m'
    >>> resolve_asr_model("nava")
    'nava'
    """
    if model in ASR_MODELS:
        return model
    if model == "default" or model.startswith(("whisper-", "gpt-")):
        return ASR_MODELS[0]
    raise ApiError(404, f"unknown model {model!r} (available: {', '.join(ASR_MODELS)})", "model")


def _verbose(transcript: Transcript, granularities: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "task": "transcribe",
        "language": "persian",
        "duration": transcript.duration,
        "text": transcript.text,
    }
    if "segment" in granularities or not granularities:
        out["segments"] = [
            {"id": i, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text}
            for i, s in enumerate(transcript.segments)
        ]
    if "word" in granularities:
        out["words"] = [
            {"word": w.text, "start": round(w.start, 3), "end": round(w.end, 3)}
            for w in transcript.words
        ]
    return out


def _transcribe_upload(file: UploadFile, model: str, max_bytes: int) -> Transcript:
    """Recognize an uploaded file through a temporary copy, which is deleted at once."""
    if file.size is not None and file.size > max_bytes:
        raise ApiError(413, f"file is larger than {max_bytes >> 20} MB", "file")
    suffix = Path(file.filename or "").suffix.lower()
    if not suffix[1:].isalnum():
        suffix = ".wav"
    with tempfile.TemporaryDirectory(prefix="parsi-speech-") as folder:
        path = Path(folder) / f"upload{suffix}"
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            audio = load_audio(path, trusted=False)
        except (RuntimeError, ValueError) as exc:
            raise ApiError(400, str(exc), "file") from exc
    try:
        return default_recognizer(model).transcribe(audio)
    except RuntimeError as exc:
        if "pip install" in str(exc):  # the model's extra is not installed
            raise ApiError(400, str(exc), "model") from exc
        raise


def preload() -> None:
    """Download and open the default models, so the first request is not slow."""
    audio = default_synthesizer().say("سلام")
    default_recognizer().transcribe(audio)


def create_app(*, api_key: str | None = None, max_upload_mb: int = 200) -> FastAPI:
    """Build the FastAPI application.

    Args:
        api_key: If set, every ``/v1`` request needs ``Authorization: Bearer <key>``.
        max_upload_mb: Largest audio file accepted for transcription.

    >>> app = create_app()
    >>> "/v1/audio/speech" in app.openapi()["paths"]
    True
    """
    app = FastAPI(
        title="parsi-speech",
        version=__version__,
        description="Persian text-to-speech and speech recognition, OpenAI-compatible.",
    )
    max_bytes = max_upload_mb << 20

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Checked before the body is read, so a refused upload costs nothing.
        if api_key and request.url.path.startswith("/v1/"):
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            good = secrets.compare_digest(token.strip().encode(), api_key.encode())
            if scheme.lower() != "bearer" or not good:
                return _error(401, "missing or wrong API key")
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_bytes + (1 << 20):
            return _error(413, f"request is larger than {max_upload_mb} MB")
        return await call_next(request)

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.message, exc.param)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        param = ".".join(str(part) for part in first["loc"][1:]) or None
        return _error(400, f"{param or 'body'}: {first['msg']}", param)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        names = [*VOICES, *ASR_MODELS]
        data = [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": registry.get(name).repo.split("/")[0],
            }
            for name in names
        ]
        return {"object": "list", "data": data}

    @app.get("/v1/audio/voices")
    def voices() -> dict[str, Any]:
        data = [
            {
                "id": v.name,
                "default": v.name == DEFAULT_VOICE,
                "license": v.license,
                "speakers": list(v.speakers),
                "attribution": v.attribution,
            }
            for v in VOICES.values()
        ]
        return {"voices": data}

    # Plain (not async) functions: FastAPI runs them in threads, so a long
    # request does not block the others.
    @app.post("/v1/audio/speech")
    def speech(body: SpeechRequest) -> Response:
        voice, speaker = resolve_voice(body.model, body.voice)
        audio = default_synthesizer().say(
            body.input, voice=voice, speaker=speaker, speed=body.speed, style=body.style
        )
        if not len(audio.samples):
            raise ApiError(400, "input has nothing to read aloud", "input")
        data = encode(audio, body.response_format)
        return Response(data, media_type=MEDIA_TYPES[body.response_format])

    @app.post("/v1/audio/transcriptions")
    def transcriptions(
        file: Annotated[UploadFile, File()],
        model: Annotated[str, Form()] = "default",
        language: Annotated[str, Form()] = "fa",
        response_format: Annotated[
            Literal["json", "text", "srt", "vtt", "verbose_json"], Form()
        ] = "json",
        granularities: Annotated[list[str] | None, Form(alias="timestamp_granularities[]")] = None,
    ) -> Response:
        if language.lower() not in ("fa", "fas", "per", "persian", "farsi"):
            raise ApiError(400, "only Persian (fa) is supported", "language")
        result = _transcribe_upload(file, resolve_asr_model(model), max_bytes)
        if response_format == "text":
            return PlainTextResponse(result.text + "\n")
        if response_format == "srt":
            return PlainTextResponse(result.to_srt())
        if response_format == "vtt":
            return PlainTextResponse(result.to_vtt())
        body = (
            _verbose(result, granularities or [])
            if response_format == "verbose_json"
            else {"text": result.text}
        )
        return Response(json.dumps(body, ensure_ascii=False), media_type="application/json")

    return app

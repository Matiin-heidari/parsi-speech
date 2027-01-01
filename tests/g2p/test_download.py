from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from parsi_speech import download
from parsi_speech.registry import ModelInfo

PAYLOAD = b"weights"


def _info(sha: str) -> ModelInfo:
    return ModelInfo(
        name="toy",
        kind="g2p",
        repo="x/toy",
        revision="a" * 40,
        license="mit",
        input_type="script",
        sample_rate=0,
        size_mb=1,
        files=(("model.bin", sha),),
    )


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    monkeypatch.setenv("PARSI_SPEECH_HOME", str(tmp_path))
    monkeypatch.delenv("PARSI_SPEECH_OFFLINE", raising=False)
    urls: list[str] = []

    def fake_urlopen(request, timeout=0):  # type: ignore[no-untyped-def]
        urls.append(request.full_url)
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    return urls


def test_fetch_downloads_once_and_pins_revision(fake_hub: list[str]) -> None:
    info = _info(hashlib.sha256(PAYLOAD).hexdigest())
    folder = download.fetch(info, quiet=True)
    assert (folder / "model.bin").read_bytes() == PAYLOAD
    assert fake_hub == [f"https://huggingface.co/x/toy/resolve/{'a' * 40}/model.bin"]
    download.fetch(info, quiet=True)
    assert len(fake_hub) == 1  # cached


def test_fetch_rejects_wrong_checksum(fake_hub: list[str]) -> None:
    info = _info("0" * 64)
    with pytest.raises(OSError, match="does not match"):
        download.fetch(info, quiet=True)
    assert not list(download.model_dir(info).glob("*"))  # nothing half-written kept


def test_offline_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PARSI_SPEECH_HOME", str(tmp_path))
    monkeypatch.setenv("PARSI_SPEECH_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="OFFLINE"):
        download.fetch(_info("0" * 64), quiet=True)

"""Download model files on first use, pinned to a revision and checked by sha256.

Files land in ``cache_dir() / <model name> / <revision>``. Nothing is fetched
at import time. Set ``PARSI_SPEECH_OFFLINE=1`` to forbid downloads (a missing
file then raises), and ``HF_ENDPOINT`` to use a Hugging Face mirror.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from parsi_speech.registry import ModelInfo, cache_dir

_CHUNK = 1 << 20


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def model_dir(info: ModelInfo) -> Path:
    """The cache folder for one model revision."""
    return cache_dir() / info.name / info.revision[:12]


def is_cached(info: ModelInfo) -> bool:
    """True when every file of the model is already downloaded."""
    return all((model_dir(info) / name).exists() for name, _ in info.files)


def fetch(info: ModelInfo, *, quiet: bool = False) -> Path:
    """Make sure every file of ``info`` is in the cache and return its folder.

    Already-downloaded files are trusted after a size-free existence check;
    new downloads are verified against the pinned sha256 before they are kept.
    """
    folder = model_dir(info)
    missing = [(name, sha) for name, sha in info.files if not (folder / name).exists()]
    if not missing:
        return folder
    if os.environ.get("PARSI_SPEECH_OFFLINE"):
        raise FileNotFoundError(
            f"{info.name}: {missing[0][0]} is not in {folder} and PARSI_SPEECH_OFFLINE is set"
        )
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    folder.mkdir(parents=True, exist_ok=True)
    for name, sha in missing:
        url = f"{endpoint}/{info.repo}/resolve/{info.revision}/{name}"
        if not quiet:
            print(f"parsi-speech: downloading {info.name} ({info.size_mb} MB) ...", file=sys.stderr)
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".part")
        tmp = Path(tmp_name)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "parsi-speech"})
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=60) as resp:
                shutil.copyfileobj(resp, out, _CHUNK)
            actual = _sha256(tmp)
            if actual != sha:
                raise OSError(f"{info.name}/{name}: sha256 {actual} does not match pinned {sha}")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return folder

"""Fetch the source extract from a pinned commit and verify it byte for byte."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from sanad.config import cfg, path


class HashMismatch(RuntimeError):
    pass


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download() -> list[Path]:
    src, out = cfg()["source"], []
    path("raw").mkdir(parents=True, exist_ok=True)
    for name, expected in src["files"].items():
        dest = path("raw", name)
        if not dest.exists():
            print(f"downloading {name}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(f"{src['base_url']}/{name}", tmp)
            tmp.rename(dest)
        got = sha256(dest)
        if got != expected:
            raise HashMismatch(f"{name}: expected {expected[:12]}…, got {got[:12]}…")
        out.append(dest)
    return out

"""File-based model registry. A version is a folder with the model bundle and the evidence behind it."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from sanad.config import cfg, path, root


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def save(version: str, bundle: dict, evidence: dict) -> dict:
    d = path("artifacts", "models", version)
    d.mkdir(parents=True, exist_ok=True)
    body = json.dumps(bundle)
    (d / "bundle.json").write_text(body)
    manifest = dict(version=version, created=datetime.now(UTC).isoformat(timespec="seconds"),
                    bundle_sha256=_digest(body), source=cfg()["source"]["files"],
                    config_sha256=_digest((root() / "configs" / "sanad.yaml").read_text()), evidence=evidence)
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
    path("artifacts", "models", "CURRENT").write_text(version)
    return manifest


class CorruptModel(RuntimeError):
    pass


def load(version: str | None = None) -> tuple[dict, dict]:
    base = path("artifacts", "models")
    version = version or (base / "CURRENT").read_text().strip()
    body = (base / version / "bundle.json").read_text()
    manifest = json.loads((base / version / "manifest.json").read_text())
    if _digest(body) != manifest["bundle_sha256"]:
        raise CorruptModel(f"model {version} does not match its manifest")
    return json.loads(body), manifest

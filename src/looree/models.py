"""Curated registry of NVIDIA speech ONNX exports and backend resolution."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

REGISTRY_URL = "https://raw.githubusercontent.com/digitalblack210/LOOREE/main/src/looree/models.json"
VALID_BACKENDS = ("auto", "onnx-asr", "sherpa-onnx")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    backend: str
    repo: str
    quantizations: tuple[str, ...]
    languages: tuple[str, ...]
    status: str
    released: str
    notes: str
    mode: str = "offline"


def parse_registry(text: str) -> dict[str, ModelSpec]:
    """Parse models.json text into an id -> ModelSpec mapping."""
    data = json.loads(text)
    specs: dict[str, ModelSpec] = {}
    for entry in data.get("models", []):
        spec = ModelSpec(
            id=entry["id"],
            backend=entry["backend"],
            repo=entry["repo"],
            quantizations=tuple(entry.get("quantizations", ())),
            languages=tuple(entry.get("languages", ())),
            status=entry.get("status", "supported"),
            released=entry.get("released", ""),
            notes=entry.get("notes", ""),
            mode=entry.get("mode", "offline"),
        )
        specs[spec.id] = spec
    return specs


def load_registry() -> dict[str, ModelSpec]:
    """Load the bundled models.json registry."""
    text = resources.files("looree").joinpath("models.json").read_text(encoding="utf-8")
    return parse_registry(text)


def resolve_model(
    name: str,
    backend: str = "auto",
    registry: dict[str, ModelSpec] | None = None,
) -> tuple[str, ModelSpec | None]:
    """Choose the backend ('onnx-asr' or 'sherpa-onnx') and optional ModelSpec for a model name."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    specs = load_registry() if registry is None else registry
    spec = specs.get(name)
    if backend != "auto":
        return backend, spec
    if spec is not None:
        return spec.backend, spec
    path = Path(name)
    if path.is_dir():
        if (path / "tokens.txt").is_file() and any(path.glob("encoder*.onnx")):
            return "sherpa-onnx", None
        return "onnx-asr", None
    if "/" in name and "sherpa-onnx" in name.lower():
        return "sherpa-onnx", None
    return "onnx-asr", None


def fetch_remote_registry(url: str = REGISTRY_URL, timeout: float = 10.0) -> dict[str, ModelSpec]:
    """Fetch the latest curated models.json from GitHub without changing local settings."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
        return parse_registry(resp.read().decode("utf-8"))


def find_new_models(
    local: dict[str, ModelSpec],
    remote: dict[str, ModelSpec],
) -> list[ModelSpec]:
    """Return models present in remote that are not yet in local."""
    return [spec for model_id, spec in remote.items() if model_id not in local]

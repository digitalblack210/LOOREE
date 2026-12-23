from pathlib import Path

import pytest

from looree.models import find_new_models, load_registry, parse_registry, resolve_model


def test_bundled_registry_loads_and_stays_nvidia_only():
    registry = load_registry()
    assert "nemo-parakeet-tdt-0.6b-v3" in registry
    assert "parakeet-unified-en-0.6b-non-streaming" in registry
    for spec in registry.values():
        low = f"{spec.id} {spec.repo}".lower()
        assert "qwen" not in low
        assert "whisper" not in low
        assert spec.backend in ("onnx-asr", "sherpa-onnx")


def test_resolve_model_uses_registry_and_overrides(tmp_path: Path):
    backend, spec = resolve_model("parakeet-unified-en-0.6b-non-streaming")
    assert backend == "sherpa-onnx"
    assert spec is not None

    backend, spec = resolve_model("nemo-parakeet-tdt-0.6b-v3", backend="sherpa-onnx")
    assert backend == "sherpa-onnx"
    assert spec is not None

    sherpa_dir = tmp_path / "custom-export"
    sherpa_dir.mkdir()
    (sherpa_dir / "tokens.txt").write_text("", encoding="utf-8")
    (sherpa_dir / "encoder.int8.onnx").write_bytes(b"")
    backend, spec = resolve_model(str(sherpa_dir))
    assert backend == "sherpa-onnx"
    assert spec is None

    backend, spec = resolve_model("csukuangfj2/sherpa-onnx-nemo-parakeet-test")
    assert backend == "sherpa-onnx"
    assert spec is None

    backend, spec = resolve_model("some-unknown-onnx-asr-model")
    assert backend == "onnx-asr"
    assert spec is None


def test_resolve_model_rejects_bad_backend():
    with pytest.raises(ValueError):
        resolve_model("nemo-parakeet-tdt-0.6b-v3", backend="invalid")


def test_find_new_models_returns_only_missing_ids():
    local = parse_registry('{"models": [{"id": "a", "backend": "onnx-asr", "repo": "r/a"}]}')
    remote = parse_registry(
        '{"models": ['
        '{"id": "a", "backend": "onnx-asr", "repo": "r/a"},'
        '{"id": "b", "backend": "sherpa-onnx", "repo": "r/b"}'
        "]}"
    )
    diff = find_new_models(local, remote)
    assert [m.id for m in diff] == ["b"]

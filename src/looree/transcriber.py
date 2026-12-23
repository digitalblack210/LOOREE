"""Speech-to-text with NVIDIA ONNX models via onnx-asr or sherpa-onnx."""

from __future__ import annotations

import logging
import time
import wave
from pathlib import Path

import numpy as np
import onnx_asr
import onnxruntime as ort

from .models import ModelSpec, resolve_model

log = logging.getLogger(__name__)

DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
DEFAULT_QUANTIZATION = "int8"
SAMPLE_RATE = 16000
# Longest stretch of audio transcribed in one pass, and how far back from that
# limit to look for a pause to cut at.
CHUNK_SECONDS = 30
SPLIT_SEARCH_SECONDS = 10
# Trailing silence fed to streaming transducer models so the last word flushes.
STREAMING_TAIL_SECONDS = 1.0

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def _find_sessions(obj, depth: int = 0, seen: set[int] | None = None) -> list[ort.InferenceSession]:
    """Collect the onnxruntime sessions held anywhere inside an onnx-asr model."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 5:
        return []
    seen.add(id(obj))
    if isinstance(obj, ort.InferenceSession):
        return [obj]
    sessions = []
    for value in getattr(obj, "__dict__", {}).values():
        sessions += _find_sessions(value, depth + 1, seen)
    return sessions


def split_at_pauses(samples: np.ndarray) -> list[np.ndarray]:
    """Cut long audio into pieces of roughly CHUNK_SECONDS or less.

    The model's memory use grows with the square of the audio length, so a
    recording of several minutes cannot go through in one pass. Each cut is
    placed at the quietest moment in the last SPLIT_SEARCH_SECONDS of a piece,
    which in speech is almost always a pause between words.
    """
    limit = CHUNK_SECONDS * SAMPLE_RATE
    search = SPLIT_SEARCH_SECONDS * SAMPLE_RATE
    frame = SAMPLE_RATE // 10
    chunks = []
    start = 0
    # The extra second keeps the final piece from being a useless sliver.
    while len(samples) - start > limit + SAMPLE_RATE:
        window_start = start + limit - search
        window = samples[window_start : start + limit]
        energy = (window.reshape(-1, frame) ** 2).mean(axis=1)
        cut = window_start + int(energy.argmin()) * frame + frame // 2
        chunks.append(samples[start:cut])
        start = cut
    chunks.append(samples[start:])
    return chunks


def _pick_onnx(directory: Path, stem: str, prefer_int8: bool) -> Path:
    """Pick the best matching encoder/decoder/joiner ONNX file in a directory."""
    int8_path = directory / f"{stem}.int8.onnx"
    full_path = directory / f"{stem}.onnx"
    candidates = (int8_path, full_path) if prefer_int8 else (full_path, int8_path)
    for path in candidates:
        if path.is_file():
            return path
    matches = sorted(directory.glob(f"{stem}*.onnx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find {stem}*.onnx in {directory}")


def find_sherpa_files(directory: Path, quantization: str | None) -> dict[str, str]:
    """Locate encoder, decoder, joiner and tokens.txt inside a sherpa-onnx export."""
    prefer_int8 = quantization == "int8"
    tokens = directory / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"Could not find tokens.txt in {directory}")
    return {
        "encoder": str(_pick_onnx(directory, "encoder", prefer_int8)),
        "decoder": str(_pick_onnx(directory, "decoder", prefer_int8)),
        "joiner": str(_pick_onnx(directory, "joiner", prefer_int8)),
        "tokens": str(tokens),
    }


def _read_wav_mono_16k(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono 16-bit PCM WAV: {path}")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


class _SherpaRecognizer:
    """Thin adapter around sherpa-onnx offline and streaming transducer recognizers."""

    def __init__(self, recognizer, streaming: bool) -> None:
        self._recognizer = recognizer
        self._streaming = streaming

    def recognize(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        audio = np.asarray(samples, dtype=np.float32)
        stream = self._recognizer.create_stream()
        if self._streaming:
            tail = np.zeros(int(sample_rate * STREAMING_TAIL_SECONDS), dtype=np.float32)
            stream.accept_waveform(sample_rate, np.concatenate([audio, tail]))
            stream.input_finished()
            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)
            return self._recognizer.get_result(stream).strip()
        stream.accept_waveform(sample_rate, audio)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()


class Transcriber:
    """Loads the model once and keeps it warm for repeated transcription.

    device: "auto" tries the GPU and falls back to CPU, "cuda" and "cpu" force one.
    backend: "auto" picks from the model registry, or force "onnx-asr" / "sherpa-onnx".
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        quantization: str | None = DEFAULT_QUANTIZATION,
        device: str = "auto",
        backend: str = "auto",
    ) -> None:
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {device!r}")
        self.model_name = model
        self.quantization = quantization
        self.device = device
        self.backend, self._spec = resolve_model(model, backend=backend)
        self.provider = CPU
        self._model = None
        self.load()

    def load(self) -> None:
        started = time.perf_counter()
        self._model = None
        if self.backend == "sherpa-onnx":
            self._model = self._load_sherpa(self._spec)
        else:
            if self.device != "cpu":
                self._model = self._try_load_onnx_asr_cuda()
            if self._model is None:
                if self.device == "cuda":
                    raise RuntimeError("device = 'cuda' was requested but the CUDA provider is unavailable")
                self._model = self._load_onnx_asr([CPU])
                self.provider = CPU
        log.info(
            "Loaded %s [%s] (%s) on %s in %.1fs",
            self.model_name,
            self.backend,
            self.quantization or "full precision",
            self.provider,
            time.perf_counter() - started,
        )
        self._warm_up()

    def _load_onnx_asr(self, providers: list[str]):
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only
        return onnx_asr.load_model(
            self.model_name,
            quantization=self.quantization,
            sess_options=options,
            providers=providers,
        )

    def _try_load_onnx_asr_cuda(self):
        if CUDA not in ort.get_available_providers():
            log.info("CUDA provider not available in this onnxruntime build")
            return None
        try:
            # Picks up the CUDA/cuDNN DLLs installed as pip wheels.
            ort.preload_dlls()
            model = self._load_onnx_asr([CUDA, CPU])
        except Exception as exc:
            log.warning("CUDA load failed (%s)", exc)
            return None
        # onnxruntime drops to CPU silently when the CUDA provider cannot
        # initialise, so check what the sessions actually ended up with.
        sessions = _find_sessions(model)
        if not sessions or any(CUDA not in s.get_providers() for s in sessions):
            log.warning("CUDA provider did not initialise for this GPU/driver")
            return None
        self.provider = CUDA
        return model

    def _resolve_sherpa_dir(self, spec: ModelSpec | None) -> Path:
        local = Path(self.model_name)
        if local.is_dir():
            return local
        from huggingface_hub import snapshot_download

        repo = spec.repo if spec is not None else self.model_name
        return Path(
            snapshot_download(
                repo_id=repo,
                allow_patterns=["*.onnx", "tokens.txt"],
            )
        )

    def _load_sherpa(self, spec: ModelSpec | None) -> _SherpaRecognizer:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "This model uses the sherpa-onnx backend, which is not installed. "
                "Install it with: pip install 'looree[sherpa]'"
            ) from exc

        model_dir = self._resolve_sherpa_dir(spec)
        files = find_sherpa_files(model_dir, self.quantization)
        streaming = spec.mode == "streaming" if spec is not None else "streaming" in self.model_name.lower()

        def build(provider: str):
            factory = (
                sherpa_onnx.OnlineRecognizer.from_transducer
                if streaming
                else sherpa_onnx.OfflineRecognizer.from_transducer
            )
            return factory(
                encoder=files["encoder"],
                decoder=files["decoder"],
                joiner=files["joiner"],
                tokens=files["tokens"],
                provider=provider,
                model_type="nemo_transducer",
            )

        if self.device != "cpu":
            try:
                recognizer = build("cuda")
                self.provider = CUDA
                return _SherpaRecognizer(recognizer, streaming=streaming)
            except Exception as exc:
                if self.device == "cuda":
                    raise RuntimeError(f"sherpa-onnx CUDA load failed: {exc}") from exc
                log.warning("sherpa-onnx CUDA load failed (%s); falling back to CPU", exc)

        self.provider = CPU
        return _SherpaRecognizer(build("cpu"), streaming=streaming)

    def _warm_up(self) -> None:
        # The first inference pays for lazy allocations; spend it at startup.
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, samples: np.ndarray) -> str:
        """Transcribe mono 16 kHz float32 samples in [-1, 1]."""
        pieces = (
            self._model.recognize(chunk, sample_rate=SAMPLE_RATE).strip()
            for chunk in split_at_pauses(samples)
        )
        return " ".join(piece for piece in pieces if piece)

    def transcribe_file(self, path: str | Path) -> str:
        if self.backend == "sherpa-onnx":
            return self.transcribe(_read_wav_mono_16k(path))
        return self._model.recognize(str(path)).strip()

"""Offline X-ASR transducer adapter for the product ASR plugin."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import struct
import tempfile
import threading
import wave
from pathlib import Path


SAMPLE_RATE = 16000
TAIL_PADDING_SECONDS = 0.5
MAX_ACTIVE_PATHS = 10
HOTWORDS_SCORE = 2.5
# The exported Zipformer encoder bakes a finite positional-encoding table into
# /encoder/0/layers.0/self_attn_weights/Reshape_3: a 43.3 s utterance exceeded
# it and failed with a Reshape mismatch. Splitting utterances longer than 25 s
# at low-energy pauses stays well inside that limit and bounds O(T^2) attention
# memory on Jetson unified RAM.
MAX_DECODE_SECONDS = 25.0
MIN_SPLIT_SECONDS = 15.0
SPLIT_WINDOW_SECONDS = 0.2

log = logging.getLogger(__name__)

# Per-device weight files. The cpu bundle is mixed precision (int8 encoder and
# joiner, fp32 decoder); quantised weights are right on the CPU and wrong on the
# GPU, where ONNX Runtime's CUDA provider has no int8 kernels. The gpu bundle is
# the all-fp16 conversion of the same checkpoint — measured 1.7-2.3x faster than
# the int8 cpu bundle on Orin5 (jp5.11) and Orin6 (jp6.1). fp16 must never be
# loaded on the cpu provider: it produces wrong transcripts there.
_WEIGHT_FILES = {
    "cpu": (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
    ),
    "gpu": (
        "encoder-epoch-99-avg-1.fp16.onnx",
        "decoder-epoch-99-avg-1.fp16.onnx",
        "joiner-epoch-99-avg-1.fp16.onnx",
    ),
}

_CANTONESE_MARKERS = frozenset(
    "嘅咗唔係佢哋咁冇喺啲俾嚟睇攞乜嘢啩攰㗎嗰咪"
)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CJK_PUNCT = frozenset("，。！？；：、（）《》【】「」『』“”‘’")


def _is_cjk_or_punct(ch: str) -> bool:
    return bool(_CJK_RE.match(ch)) or ch in _CJK_PUNCT


def _join_transcripts(parts: list[str]) -> str:
    """Concatenate chunk transcripts without breaking CJK or gluing English words."""
    out = ""
    for raw in parts:
        chunk = raw.strip()
        if not chunk:
            continue
        if not out:
            out = chunk
            continue
        if _is_cjk_or_punct(out[-1]) and _is_cjk_or_punct(chunk[0]):
            out += chunk
        else:
            out += " " + chunk
    return out


def _split_long_audio(
    samples: list[float],
    sample_rate: int,
    max_seconds: float = MAX_DECODE_SECONDS,
    min_seconds: float = MIN_SPLIT_SECONDS,
    window_seconds: float = SPLIT_WINDOW_SECONDS,
) -> list[tuple[int, list[float]]]:
    """Split audio longer than `max_seconds` at low-energy pause windows.

    Returns ``[(start_sample_offset, chunk_samples), ...]``. Utterances at or
    below ``max_seconds`` pass through untouched in a single chunk.
    """
    max_samples = max(1, int(sample_rate * max_seconds))
    if len(samples) <= max_samples:
        return [(0, samples)]

    min_samples = max(1, min(max_samples - 1, int(sample_rate * min_seconds)))
    win = max(1, int(sample_rate * window_seconds))
    step = max(1, win // 2)
    stride = 4  # subsample energy check 4x for speed in pure Python

    chunks: list[tuple[int, list[float]]] = []
    offset = 0
    total = len(samples)
    while total - offset > max_samples:
        search_start = offset + min_samples
        search_end = offset + max_samples
        best_cut = search_end
        best_energy = float("inf")
        pos = search_start
        while pos + win <= search_end:
            energy = sum(x * x for x in samples[pos : pos + win : stride])
            if energy < best_energy:
                best_energy = energy
                best_cut = pos + win // 2
            pos += step
        chunks.append((offset, samples[offset:best_cut]))
        offset = best_cut
    if offset < total:
        chunks.append((offset, samples[offset:]))
    return chunks


def weight_files(device: str) -> tuple[str, str, str]:
    """(encoder, decoder, joiner) filenames for the requested device."""
    return _WEIGHT_FILES["gpu" if device == "gpu" else "cpu"]


def infer_language(text: str) -> str:
    """Best-effort zh/en/yue tag for the decoded text.

    X-ASR is a zh+en model and does not expose a language id. Chinese script is
    reported as zh, English as en, and yue only when the transcript carries
    Cantonese-specific characters — a Cantonese utterance decoded into Mandarin
    characters is indistinguishable from Mandarin here, so it reads as zh.
    Mixed zh/en picks the majority script; text with neither script (numbers,
    punctuation, empty) returns "" so no bogus lang is emitted.
    """
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if cjk == 0 and latin == 0:
        return ""
    if cjk >= latin:
        return "yue" if any(ch in _CANTONESE_MARKERS for ch in text) else "zh"
    return "en"


def _prepare_hotwords_file(
    source: Path,
    score: float = HOTWORDS_SCORE,
    output_dir: Path = Path("/tmp/asr_x_asr_hotwords"),
) -> Path:
    """Convert one phrase per line to sherpa's character-separated BPE form."""
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(
        source_bytes + b"\0" + str(float(score)).encode("ascii")
    ).hexdigest()[:16]
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"hotwords-char-bpe-{digest}.txt"
    if output.is_file():
        return output

    seen: set[str] = set()
    lines: list[str] = []
    for raw_line in source_bytes.decode("utf-8").splitlines():
        phrase = raw_line.strip()
        if not phrase or phrase.startswith("#"):
            continue
        compact = "".join(phrase.split())
        if not compact or compact in seen:
            continue
        seen.add(compact)
        lines.append(f"{' '.join(compact)} :{float(score)}\n")

    if not lines:
        raise ValueError(f"No usable hotwords in {source}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            prefix=f".{output.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


class XASRAdapter:
    """Decode complete utterances with X-ASR and the packaged hotword list."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cpu",
        num_threads: int = 2,
    ):
        from utils.onnx_provider import normalize_device, provider_for_device

        root = Path(model_dir)
        device = normalize_device(device)
        encoder_name, decoder_name, joiner_name = weight_files(device)
        encoder = root / encoder_name
        decoder = root / decoder_name
        joiner = root / joiner_name
        tokens = root / "tokens.txt"
        bpe_model = root / "bpe.model"
        bpe_vocab = root / "bpe.vocab"
        hotwords = root / "hotwords.txt"
        required = (
            encoder,
            decoder,
            joiner,
            tokens,
            bpe_model,
            bpe_vocab,
            hotwords,
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"X-ASR model bundle is incomplete at {root}: {', '.join(missing)}"
            )

        import sherpa_onnx

        # Each device loads its own bundle (cpu int8/fp32, gpu fp16);
        # provider_for_device refuses a quantised gpu pair or an fp16 cpu pair
        # if the registry is ever wrong.
        provider = provider_for_device(device,
                                       (str(encoder), str(decoder), str(joiner)))
        encoded_hotwords = _prepare_hotwords_file(hotwords)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=int(num_threads),
            provider=provider,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=MAX_ACTIVE_PATHS,
            hotwords_file=str(encoded_hotwords),
            hotwords_score=HOTWORDS_SCORE,
            modeling_unit="bpe",
            bpe_vocab=str(bpe_vocab),
        )
        self._decode_lock = threading.Lock()
        log.info(
            "[asr] X-ASR adapter loaded: encoder=%s, device=%s, provider=%s, "
            "max_active_paths=%d, hotwords_score=%.1f",
            encoder,
            device,
            provider,
            MAX_ACTIVE_PATHS,
            HOTWORDS_SCORE,
        )

    def transcribe(self, wav_bytes: bytes, language: str) -> str:
        return self.transcribe_aligned(wav_bytes, language)[0]

    def _decode_chunk(self, sample_rate: int, chunk: list[float]):
        padded = chunk + [0.0] * int(sample_rate * TAIL_PADDING_SECONDS)
        with self._decode_lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, padded)
            self._recognizer.decode_streams([stream])
            return stream.result

    def transcribe_aligned(self, wav_bytes: bytes, language: str) -> tuple[str, dict]:
        del language
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
                raise ValueError("X-ASR expects mono 16-bit PCM WAV")
            sample_rate = wav_file.getframerate()
            pcm = wav_file.readframes(wav_file.getnframes())

        sample_count = len(pcm) // 2
        samples = [
            sample / 32768.0
            for sample in struct.unpack(f"<{sample_count}h", pcm)
        ]

        chunks = _split_long_audio(samples, sample_rate)
        if len(chunks) > 1:
            log.info(
                "[asr] X-ASR splitting %.1fs utterance into %d chunks (<=%.0fs each)",
                sample_count / sample_rate,
                len(chunks),
                MAX_DECODE_SECONDS,
            )

        texts: list[str] = []
        tokens: list[str] = []
        timestamps: list[float] = []
        for offset, chunk in chunks:
            result = self._decode_chunk(sample_rate, chunk)
            text = str(getattr(result, "text", result or "")).strip()
            if text:
                texts.append(text)
            chunk_tokens = list(getattr(result, "tokens", ()) or ())
            chunk_ts = list(getattr(result, "timestamps", ()) or ())
            offset_s = offset / sample_rate
            tokens.extend(chunk_tokens)
            timestamps.extend(t + offset_s for t in chunk_ts)

        alignment = {
            "tokens": tokens,
            "timestamps": timestamps,
            "duration_s": sample_count / sample_rate,
        }
        return _join_transcripts(texts), alignment

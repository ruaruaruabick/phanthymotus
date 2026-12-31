"""ZipVoice TTS adapter for the `zipvoice-multi` engine (GPU-only).

ZipVoice is three fp32 ONNX graphs (text_encoder / fm_decoder / vocos, 24 kHz)
plus a python frontend that needs ``piper_phonemize``. The sessions live in
the ``ort_worker`` child — like face and Kokoro's standalone-ORT path — because
a second ONNX Runtime in the perception process collides with sherpa's through
``libonnxruntime_providers_shared.so`` (see plugins/ort_worker.py). This module
is the parent-side handle: it validates the release layout, asks the worker to
build ``plugins.zipvoice_service.build`` once, and forwards each utterance.

The service is built CUDA-only; ``device`` is deliberately not accepted here
(config.yaml's ``device: cpu`` has no effect on this engine, as with the
phanthyvoice TensorRT engines). The whole utterance is synthesized in the
child and returned as one 24 kHz float32 array, which this adapter resamples
with ``utils/resample.py::downsample_24k_to_16k`` into the 16 kHz PCM the TTS
node publishes. ``synthesize_stream`` inherits the base class's single-chunk
implementation — first sound waits for the sentence (measured ~3-4 s on robot
16), there is no sentence-level streaming yet.

Concurrency: ``OrtWorker._lock`` plus the child's single-threaded command loop
serialise every tenant of the worker (face, Kokoro Japanese, ZipVoice). One
whole-sentence synthesis holds that lock for roughly 1-4 s on robot 16, which
temporarily delays face/Kokoro calls behind it. Acceptable for the current
workload; a lower-latency future would split by sentence or move ZipVoice into
a child of its own.
"""

import logging
import threading
from pathlib import Path
from time import monotonic

from plugins.tts import TTSAdapter
from utils.resample import downsample_24k_to_16k

log = logging.getLogger(__name__)

_REQUIRED_FILES = (
    "onnx/text_encoder.onnx",
    "onnx/fm_decoder.onnx",
    "onnx/vocos.onnx",
    "tokens.txt",
    "voicepacks/voicepacks.json",
)

_SERVICE_KEY = "tts.zipvoice"
_THREADS = 4
_NUM_STEP = 8


class ZipVoiceAdapter(TTSAdapter):
    """One ZipVoice release: CUDA sessions in the ORT worker + 6 voicepacks."""

    dry_run_text = "Hi."
    # One synthesize call covers a whole segment, so let _TTSNode emit the
    # first sentence on its own (split once at a pause mark) to cut
    # time-to-first-audio.
    split_first_sentence = True
    LANGUAGES = ("zh", "en", "yue", "mix")
    SPEAKERS = (
        "01yuewen", "02zhushou", "03yuanqi",
        "04nuantang", "05zhilan", "06qingyan",
    )

    def __init__(self, model_dir, *, speed=1.0, language="auto", voicepack=None,
                 labels=None, on_status=None):
        root = Path(model_dir)
        missing = [str(root / rel) for rel in _REQUIRED_FILES
                   if not (root / rel).is_file()]
        if missing:
            raise FileNotFoundError(
                f"ZipVoice release is incomplete under {root}: missing "
                + ", ".join(missing))
        self._model_dir = root
        # A voicepack is chosen by its speaker slug or by its card label; labels
        # are filtered to speakers the release actually contains, so a stale
        # config cannot select a voicepack with no npz behind it.
        filtered = {label: slug for label, slug in (labels or {}).items()
                    if slug in self.SPEAKERS}
        self._slugs = {**{slug: slug for slug in self.SPEAKERS}, **filtered}
        self._state_lock = threading.Lock()
        self._proxy = None
        self._closed = False
        self.set_speed(speed)
        self.set_language(language)
        default_voicepack = next(iter(filtered.values()), self.SPEAKERS[0])
        self.set_voicepack(voicepack or default_voicepack)
        if on_status:
            on_status("Loading ZipVoice models")
        from plugins import ort_worker

        worker = ort_worker.get_worker()
        try:
            self._proxy = worker.service(
                _SERVICE_KEY, "plugins.zipvoice_service", "build",
                release_dir=str(self._model_dir),
                threads=_THREADS, num_step=_NUM_STEP, device_id=0)
            described = self._proxy.describe()
            providers = list(described.get("providers") or [])
            if not providers or providers[0] != "CUDAExecutionProvider":
                raise RuntimeError(
                    "ZipVoice requires ONNX Runtime's CUDAExecutionProvider, got "
                    f"{providers} (GPU-only engine, no CPU fallback)")
        except BaseException:
            self.close()
            raise

    # -- live settings (parent-side only; nothing is rebuilt or sent) --------

    def set_speed(self, speed):
        speed = float(speed)
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        with self._state_lock:
            self._speed = speed

    def set_language(self, language):
        language = str(language or "auto").strip().lower()
        if language != "auto" and language not in self.LANGUAGES:
            raise ValueError(
                f"language must be auto or one of {', '.join(self.LANGUAGES)}")
        with self._state_lock:
            self._language = language

    def set_voicepack(self, voicepack):
        slug = self._slugs.get(str(voicepack))
        if slug is None:
            raise ValueError(
                f"unknown voicepack {voicepack!r}; this model has {sorted(self._slugs)}")
        with self._state_lock:
            self._voicepack = slug

    # -- synthesis -----------------------------------------------------------

    def synthesize(self, text: str) -> bytes:
        text = "" if text is None else str(text)
        with self._state_lock:
            proxy = self._proxy
            speed = self._speed
            language = self._language
            voicepack = self._voicepack
        if self._closed or proxy is None:
            raise RuntimeError("ZipVoice adapter is closed")
        started = monotonic()
        timeout = max(60.0, min(240.0, 60.0 + len(text)))
        log.info(
            "[zipvoice] synthesizing %d chars (language=%s, voicepack=%s, speed=%.2f)",
            len(text), language, voicepack, speed)
        wav, meta = proxy.call(
            "synthesize", timeout=timeout,
            text=text, voicepack=voicepack, language=language, speed=speed)
        pcm = downsample_24k_to_16k(wav)
        elapsed = monotonic() - started
        log.info(
            "[zipvoice] first audio after %.2f s (%.2f s audio, rtf %.2f, "
            "%s/%s, %d bytes)",
            elapsed, float(meta.get("wav_seconds") or 0.0),
            float(meta.get("rtf") or 0.0), meta.get("language", "?"),
            meta.get("voicepack", voicepack), len(pcm))
        return pcm

    def close(self):
        with self._state_lock:
            proxy, self._proxy = self._proxy, None
            self._closed = True
        if proxy is not None:
            try:
                proxy.drop()
            except Exception:                                     # noqa: BLE001
                log.warning("[zipvoice] dropping the worker service failed",
                            exc_info=True)

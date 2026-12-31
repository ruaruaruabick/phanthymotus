"""ZipVoice synthesis service, hosted inside the ort_worker child only.

``plugins/zipvoice.py`` (parent) asks the worker for a service built by
``plugins.zipvoice_service.build``; the child imports this module by name,
builds the three CUDA Execution Provider sessions and keeps the tokenizer and
generator next to them, and every ``synthesize`` call crosses the pipe once
returning the 24 kHz float32 waveform.

Nothing here may import ``plugins.tts``, ``rclpy`` or ``sherpa_onnx``: the
whole point of the child is to be the only address space with a standalone
ONNX Runtime in it (see plugins/ort_worker.py).

GPU-only by construction: the sessions are requested with CUDAExecutionProvider
first and CPUExecutionProvider only so ORT can list it, and a session that
comes back with anything other than CUDA first is rejected rather than
silently running fp32 on the CPU. There is no int8 fallback and no CPU path.
"""

import ctypes
import gc
import logging
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from plugins.zipvoice_runtime import ZipVoiceRuntime

try:
    import fcntl
except ImportError:  # dev hosts without POSIX file locking
    fcntl = None

try:
    import onnxruntime as ort
except ImportError:  # dev hosts without ORT; the worker child always has it
    ort = None

log = logging.getLogger(__name__)


def _malloc_trim():
    try:
        trim = ctypes.CDLL("libc.so.6").malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim(0)
    except Exception:
        pass


@contextmanager
def _load_lock(release):
    """Serialize the CUDA session builds across concurrent containers.

    Darvin starts three or more perception containers from the same image with
    ``--ipc=host`` and no shared ``/models`` mount, so every container builds
    its own ZipVoice sessions at the same moment. ``/dev/shm`` is host-shared
    under ``--ipc=host``: taking turns there keeps three peak loads from
    stacking on one 8 GB Orin, where the concurrent starts were OOM-killed
    (exit 137). Falls back to the model dir, then ``tempfile``, when /dev/shm
    is not writable.
    """
    if fcntl is None:
        yield
        return
    lock_file = None
    for candidate in (Path("/dev/shm/zipvoice_load.lock"),
                      Path(release) / ".zipvoice_load.lock",
                      Path(tempfile.gettempdir()) / "zipvoice_load.lock"):
        try:
            lock_file = open(candidate, "a+")
            break
        except OSError:
            continue
    if lock_file is None:
        yield
        return
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()

LANGUAGES = ("zh", "en", "yue", "mix")
_EXPLICIT_TAG_RE = re.compile(r"^\s*\[(yue|zh|en|mix)\]\s*", re.IGNORECASE)
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_REQUIRED_LAYOUT = (
    "onnx/text_encoder.onnx",
    "onnx/fm_decoder.onnx",
    "onnx/vocos.onnx",
    "tokens.txt",
    "voicepacks/voicepacks.json",
)


def _detect_language(text):
    """yue/zh/en detection from the vendored frontend (never returns mix)."""
    from plugins.zipvoice_frontend.frontend_tn import detect_language

    return detect_language(text)


def resolve_request_language(text, language="auto"):
    """Pick the request language and return ``(lang, text_with_job_prefix)``.

    Order, as the engine documents it:
      1. an explicit leading ``[yue]`` / ``[zh]`` / ``[en]`` / ``[mix]`` tag;
      2. the configured ``language`` when it is not ``auto``;
      3. auto: Han + Latin together is ``mix``, otherwise the frontend's
         ``detect_language`` (which only ever returns yue / zh / en).

    A prefix is appended when the caller did not write one, so the tokenizer
    routes the text exactly as the voicepack (``<voicepack>_<lang>.npz``) the
    parent chose for it.
    """
    text = "" if text is None else str(text)
    match = _EXPLICIT_TAG_RE.match(text)
    if match is not None:
        return match.group(1).lower(), text
    configured = str(language or "auto").strip().lower()
    if configured != "auto":
        if configured not in LANGUAGES:
            raise ValueError("unsupported ZipVoice language: {!r}".format(language))
        return configured, "[{}] {}".format(configured, text)
    if _HAN_RE.search(text) and _LATIN_RE.search(text):
        lang = "mix"
    else:
        lang = _detect_language(text)
        if lang not in LANGUAGES:
            lang = "zh"
    return lang, "[{}] {}".format(lang, text)


def _session_options(threads):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return options


def _build_session(name, path, threads, device_id):
    options = _session_options(threads)
    # HEURISTIC: cudnn_conv_algo_search=EXHAUSTIVE re-benchmarks on every new
    # input shape and costs seconds per call; HEURISTIC is the same choice
    # kokoro_direct.py makes for its CUDA sessions.
    session = ort.InferenceSession(
        str(path),
        options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        provider_options=[
            {"device_id": int(device_id), "cudnn_conv_algo_search": "HEURISTIC"},
            {},
        ],
    )
    providers = list(session.get_providers())
    if not providers or providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "ZipVoice {} requires CUDAExecutionProvider but the session runs on "
            "{} (GPU-only engine, no CPU fallback)".format(name, providers or "[]")
        )
    return session


class ZipVoiceService(object):
    """Holds the three sessions + tokenizer + runtime for one worker child."""

    def __init__(self, release_dir, te_sess, fm_sess, vocos_sess, runtime,
                 threads=4, num_step=8, ort_version=""):
        self._release_dir = str(release_dir)
        self._te_sess = te_sess
        self._fm_sess = fm_sess
        self._vocos_sess = vocos_sess
        self._runtime = runtime
        self._threads = int(threads)
        self._num_step = int(num_step)
        self._ort_version = str(ort_version)
        providers = list(te_sess.get_providers())
        self._providers = providers
        self._closed = False

    def describe(self):
        return {
            "providers": list(self._providers),
            "threads": self._threads,
            "num_step": self._num_step,
            "release_dir": self._release_dir,
            "ort_version": self._ort_version,
        }

    def synthesize(self, text, *, voicepack, language="auto", speed=1.0, seed=None):
        if self._closed or self._runtime is None:
            raise RuntimeError("ZipVoice service is closed")
        text = "" if text is None else str(text)
        if not text.strip():
            raise ValueError("empty text")
        lang, tagged_text = resolve_request_language(text, language)
        stem = "{}_{}".format(str(voicepack), lang)
        pack = self._runtime.load_voicepack(stem)
        wav, metrics = self._runtime.generate(
            tagged_text,
            pack["prompt_text"],
            stem,
            speed=speed,
            seed=seed,
        )
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            raise RuntimeError(
                "ZipVoice produced empty audio ({} chars of input)".format(len(text))
            )
        if not np.all(np.isfinite(wav)):
            raise RuntimeError(
                "ZipVoice produced non-finite samples ({} chars of input)"
                .format(len(text))
            )
        meta = {
            "language": lang,
            "voicepack": str(voicepack),
            "stem": stem,
            "rtf": metrics.get("rtf"),
            "wav_seconds": metrics.get("wav_seconds"),
            "wav_samples": int(wav.size),
            "first_chunk_latency_s": metrics.get("first_chunk_latency_s"),
            "n_chunks": metrics.get("n_chunks"),
            "num_step": metrics.get("num_step"),
            "speed": metrics.get("speed"),
            "seed": metrics.get("seed"),
            "stages_s": metrics.get("stages_s"),
        }
        return wav, meta

    def close(self):
        self._closed = True
        self._runtime = None
        self._te_sess = None
        self._fm_sess = None
        self._vocos_sess = None


def build(release_dir, *, threads=4, num_step=8, device_id=0):
    """Build the ZipVoice service inside the ORT worker child."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed in the ORT worker child")
    release = Path(release_dir).expanduser().resolve()
    missing = [
        str(release / rel)
        for rel in _REQUIRED_LAYOUT
        if not (release / rel).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "ZipVoice release is incomplete under {}: missing {}".format(
                release, ", ".join(missing)
            )
        )
    log.info("[zipvoice] building CUDA sessions from %s (threads=%s, num_step=%s, device_id=%s)",
             release, threads, num_step, device_id)
    with _load_lock(release):
        te_sess = _build_session("text_encoder", release / "onnx/text_encoder.onnx",
                                 threads, device_id)
        fm_sess = _build_session("fm_decoder", release / "onnx/fm_decoder.onnx",
                                 threads, device_id)
        vocos_sess = _build_session("vocos", release / "onnx/vocos.onnx",
                                    threads, device_id)
        from plugins.zipvoice_frontend.tokenizer_slim import MultiLingualTokenizer

        tokenizer = MultiLingualTokenizer(token_file=str(release / "tokens.txt"))
        runtime = ZipVoiceRuntime(
            te_sess,
            fm_sess,
            vocos_sess,
            tokenizer,
            release,
            num_step=int(num_step),
        )
        # Hand the allocator's transient load buffers back before the next
        # container's build starts (same rule as kokoro_trt's plan load).
        gc.collect()
        _malloc_trim()
    return ZipVoiceService(
        release,
        te_sess,
        fm_sess,
        vocos_sess,
        runtime,
        threads=threads,
        num_step=num_step,
        ort_version=getattr(ort, "__version__", ""),
    )

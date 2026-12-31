"""
tests/test_zipvoice.py — the `zipvoice-multi` engine, entirely offline.

What a dev host without a GPU, onnxruntime or piper_phonemize can pin: the card
wiring (engine registration, schema fields, no rebuild for language/voicepack/
speed), the downloader front door, the parent adapter around a fake worker
service, the child-side service's language/stem resolution and CUDA-only build
around a fake ORT, and the vendored frontend's tokenizer when its deps exist.

Run: python -m pytest perception/tests -q
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from vision_stubs import _FakeExecutor  # noqa: F401

import plugins.tts as tts  # noqa: E402
from plugins import ort_worker  # noqa: E402
from plugins import zipvoice  # noqa: E402
from plugins import zipvoice_runtime as zvr  # noqa: E402
from plugins import zipvoice_service as zvs  # noqa: E402
from utils import model_downloader as md  # noqa: E402

ENGINE = "zipvoice-multi"
SPEC = tts.ZIPVOICE_ENGINES[ENGINE]
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "plugins" / "zipvoice_frontend"


# ── card wiring and configSchema ─────────────────────────────────────────────

def test_the_engine_is_registered_with_its_own_model_dir():
    assert ENGINE in tts.TTS_ENGINES
    assert ENGINE in tts.TOOLS[0]["configSchema"]["properties"]["tts_engine"]["enum"]
    assert tts.ENGINE_LANGUAGES[ENGINE] == ("zh", "en", "yue", "mix")
    assert tts.ENGINE_MODEL_DIRS[ENGINE] == "/models/zipvoice-multi"
    assert len(set(tts.ENGINE_MODEL_DIRS.values())) == len(tts.ENGINE_MODEL_DIRS)
    assert ENGINE not in tts.ENGINE_DEVICE_DEFAULTS, "GPU-only: no device to default"


def test_the_card_shows_zipvoice_language_and_voicepack_only_for_zipvoice():
    props = tts.TOOLS[0]["configSchema"]["properties"]
    language, voicepack = props["zipvoice_language"], props["zipvoice_voicepack"]
    assert language["enum"] == ["auto", "zh", "en", "yue", "mix"]
    assert language["default"] == "auto"
    assert language["scope"] == "shared"
    assert language["x-show-when"] == {"tts_engine": ENGINE}
    assert voicepack["enum"] == list(SPEC["voicepacks"])
    assert voicepack["default"] == next(iter(SPEC["voicepacks"]))
    assert voicepack["scope"] == "shared"
    assert voicepack["x-show-when"] == {"tts_engine": ENGINE}
    assert {"zipvoice_language", "zipvoice_voicepack"} <= set(tts.SHARED_CONFIG_KEYS)
    assert ENGINE in props["speaker_id"]["x-hide-when"]["tts_engine"]
    assert ENGINE not in props["device"]["x-show-when"]["tts_engine"]
    assert SPEC["voicepacks"] == tts.KOKORO_TRT_ENGINES["phanthyvoice-zh-en"]["voicepacks"]
    assert set(SPEC["voicepacks"].values()) == set(zipvoice.ZipVoiceAdapter.SPEAKERS)


# ── _build_tts_adapter ────────────────────────────────────────────────────────

def _capture_build(monkeypatch, cfg):
    seen = {}
    callbacks = (lambda *a: None, lambda *a: None)

    class _Adapter:
        def __init__(self, release, **kwargs):
            seen["release"] = release
            seen.update(kwargs)

    from utils import model_progress as mp

    def fake_fetch(on_status, engine):
        seen["fetch"] = (on_status, engine)
        return callbacks

    def fake_ensure(model_dir, progress_cb=None, stage_cb=None):
        seen["model_dir"] = model_dir
        seen["cbs"] = (progress_cb, stage_cb)
        return model_dir

    monkeypatch.setattr(zipvoice, "ZipVoiceAdapter", _Adapter)
    monkeypatch.setattr(md, "ensure_zipvoice_model", fake_ensure)
    monkeypatch.setattr(mp, "fetch_status", fake_fetch)
    sink = lambda text: None
    result = tts._build_tts_adapter(cfg, on_status=sink)
    return result, seen, sink, callbacks


def test_build_adapter_downloads_and_passes_zipvoice_settings(monkeypatch):
    result, seen, sink, callbacks = _capture_build(monkeypatch, {
        "engine": ENGINE, "speed": 1.25, "device": "cpu",
        "zipvoice_language": "yue", "zipvoice_voicepack": "温暖柔和-女声",
    })
    assert result is not None
    assert seen["fetch"] == (sink, ENGINE)
    assert seen["model_dir"] == "/models/zipvoice-multi"
    assert seen["cbs"] == callbacks
    assert seen["release"] == "/models/zipvoice-multi"
    assert seen["speed"] == 1.25
    assert seen["language"] == "yue"
    assert seen["voicepack"] == "温暖柔和-女声"
    assert seen["labels"] == SPEC["voicepacks"]
    assert seen["on_status"] is sink
    assert "device" not in seen, "GPU-only: device must not reach ZipVoiceAdapter"


def test_build_adapter_defaults_language_and_honours_model_dir(monkeypatch):
    _, seen, _, _ = _capture_build(monkeypatch, {
        "engine": ENGINE, "model_dir": "/models/custom", "device": "gpu",
    })
    assert seen["model_dir"] == "/models/custom"
    assert seen["release"] == "/models/custom"
    assert seen["language"] == "auto"
    assert seen["voicepack"] is None
    assert "device" not in seen


# ── dispatch config on the real SherpaOnnxTTSPlugin ──────────────────────────

class _Recorder:
    builds = 0

    def __init__(self, cfg):
        type(self).builds += 1
        self.cfg = dict(cfg)
        self.speeds, self.languages, self.voicepacks = [], [], []

    def synthesize(self, text):
        return b"\x00" * 3200

    def warmup(self):
        return 3200

    def set_speed(self, speed):
        self.speeds.append(speed)

    def set_language(self, language):
        self.languages.append(language)

    def set_voicepack(self, voicepack):
        self.voicepacks.append(voicepack)


@pytest.fixture
def _plugin(monkeypatch):
    _Recorder.builds = 0
    holder = {}

    def build(cfg, on_status=None):
        holder["adapter"] = _Recorder(cfg)
        return holder["adapter"]

    monkeypatch.setattr(tts, "_build_tts_adapter", build)
    plugin = tts.SherpaOnnxTTSPlugin({"engine": ENGINE, "speed": 1.0}, _FakeExecutor())
    return plugin, holder


def test_language_voicepack_and_speed_apply_to_the_resident_model(_plugin):
    plugin, holder = _plugin
    result = plugin.dispatch("tts", {
        "action": "config", "zipvoice_language": "yue",
        "zipvoice_voicepack": "明朗元气-女声", "speed": 1.2,
        "tts_language": "en-us",
    })
    assert result["rebuilt"] is False and _Recorder.builds == 1
    assert holder["adapter"].languages == ["yue"], "kokoro-multi's tts_language leaked in"
    assert holder["adapter"].voicepacks == ["明朗元气-女声"]
    assert holder["adapter"].speeds == [1.2]


def test_a_zipvoice_setting_survives_a_rebuild(_plugin):
    plugin, holder = _plugin
    plugin.dispatch("tts", {"action": "config", "zipvoice_voicepack": "温暖柔和-女声",
                            "zipvoice_language": "zh"})
    plugin.dispatch("tts", {"action": "config", "model_dir": "/models/elsewhere"})
    assert _Recorder.builds == 2
    assert holder["adapter"].cfg["zipvoice_voicepack"] == "温暖柔和-女声"
    assert holder["adapter"].cfg["zipvoice_language"] == "zh"


def test_the_facade_carries_zipvoice_fields_across_an_engine_switch(monkeypatch):
    built = {}

    class _FakeEngine:
        def __init__(self, name, cfg, executor):
            self.name = name
            self.cfg = dict(cfg)
            built[name] = self

        def get_tools(self):
            return tts.TOOLS

        def dispatch(self, name, args):
            action = args.get("action")
            if action == "info":
                return {"name": "TTS", "model": self.name, "state": "idle"}
            if action == "stop":
                return {"state": "idle"}
            return {"state": "running"}

    monkeypatch.setattr(
        tts, "SherpaOnnxTTSPlugin",
        lambda cfg, executor, on_status=None: _FakeEngine(cfg.get("engine"), cfg, executor))
    monkeypatch.setattr(
        tts.TTSPlugin, "_build_vits2",
        lambda self, cfg: _FakeEngine("vits2-zh-en", cfg, self._executor))
    monkeypatch.setattr(tts, "ENGINE_SWITCH_WAIT_S", 2)

    plugin = tts.TTSPlugin({"engine": "vits2-zh-en"}, _FakeExecutor())
    plugin.dispatch("tts", {"action": "config", "zipvoice_language": "yue",
                            "zipvoice_voicepack": "温暖柔和-女声"})
    plugin.dispatch("tts", {"action": "config", "tts_engine": ENGINE})
    assert built[ENGINE].cfg["zipvoice_language"] == "yue"
    assert built[ENGINE].cfg["zipvoice_voicepack"] == "温暖柔和-女声"


# ── parent adapter around a fake worker/proxy ────────────────────────────────

class _Proxy:
    def __init__(self, providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
                 wav=None, meta=None, describe_error=None):
        self.providers = list(providers)
        self.wav = np.zeros(24000, dtype=np.float32) if wav is None else wav
        self.meta = dict({"language": "en", "voicepack": "01yuewen",
                          "wav_seconds": 1.0, "rtf": 0.5},
                         **(meta or {}))
        self.describe_error = describe_error
        self.calls = []
        self.dropped = 0

    def describe(self):
        if self.describe_error is not None:
            raise self.describe_error
        return {"providers": self.providers, "threads": 4, "num_step": 8,
                "release_dir": "/models/zipvoice-multi", "ort_version": "1.24.0"}

    def call(self, method, timeout=None, **kwargs):
        self.calls.append((method, timeout, dict(kwargs)))
        return self.wav, self.meta

    def drop(self):
        self.dropped += 1


class _Worker:
    def __init__(self, proxy=None, error=None):
        self.proxy = proxy
        self.error = error
        self.services = []

    def service(self, key, module, func, **kwargs):
        self.services.append((key, module, func, dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self.proxy


def _release(tmp_path):
    (tmp_path / "onnx").mkdir(exist_ok=True)
    for name in ("text_encoder", "fm_decoder", "vocos"):
        (tmp_path / "onnx" / (name + ".onnx")).write_bytes(b"onnx")
    (tmp_path / "tokens.txt").write_text("0 <pad>\n", encoding="utf-8")
    (tmp_path / "voicepacks").mkdir(exist_ok=True)
    (tmp_path / "voicepacks" / "voicepacks.json").write_text("{}", encoding="utf-8")
    return tmp_path


def _adapter(monkeypatch, tmp_path, proxy=None, labels=None, **kwargs):
    proxy = proxy or _Proxy()
    worker = _Worker(proxy)
    monkeypatch.setattr(ort_worker, "get_worker", lambda: worker)
    statuses = []
    adapter = zipvoice.ZipVoiceAdapter(
        str(_release(tmp_path)),
        labels=SPEC["voicepacks"] if labels is None else labels,
        on_status=statuses.append, **kwargs)
    return adapter, proxy, worker, statuses


def test_the_adapter_asks_the_worker_for_a_cuda_only_service(monkeypatch, tmp_path):
    adapter, proxy, worker, statuses = _adapter(monkeypatch, tmp_path)
    assert statuses == ["Loading ZipVoice models"]
    assert worker.services == [(
        "tts.zipvoice", "plugins.zipvoice_service", "build",
        {"release_dir": str(tmp_path), "threads": 4, "num_step": 8,
         "device_id": 0})]
    assert adapter._voicepack == "01yuewen"
    assert adapter._language == "auto"
    assert adapter._speed == 1.0
    assert proxy.dropped == 0


def test_the_adapter_refuses_a_non_cuda_service_and_drops_it(monkeypatch, tmp_path):
    proxy = _Proxy(providers=("CPUExecutionProvider",))
    with pytest.raises(RuntimeError, match="CUDA"):
        _adapter(monkeypatch, tmp_path, proxy=proxy)
    assert proxy.dropped == 1


def test_the_adapter_drops_the_service_when_describe_raises(monkeypatch, tmp_path):
    proxy = _Proxy(describe_error=RuntimeError("worker died"))
    with pytest.raises(RuntimeError, match="worker died"):
        _adapter(monkeypatch, tmp_path, proxy=proxy)
    assert proxy.dropped == 1


def test_an_incomplete_release_fails_before_touching_the_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(ort_worker, "get_worker",
                        lambda: pytest.fail("worker must not be contacted"))
    (tmp_path / "onnx").mkdir()
    with pytest.raises(FileNotFoundError, match="tokens.txt"):
        zipvoice.ZipVoiceAdapter(str(tmp_path))


def test_labels_are_filtered_and_resolve_by_label_or_slug(monkeypatch, tmp_path):
    labels = {"stale": "not_a_speaker", "明朗元气-女声": "03yuanqi"}
    adapter, _, _, _ = _adapter(monkeypatch, tmp_path, labels=labels)
    assert adapter._voicepack == "03yuanqi"
    adapter.set_voicepack("明朗元气-女声")
    assert adapter._voicepack == "03yuanqi"
    adapter.set_voicepack("06qingyan")
    assert adapter._voicepack == "06qingyan"
    with pytest.raises(ValueError):
        adapter.set_voicepack("stale")
    with pytest.raises(ValueError):
        adapter.set_voicepack("不存在的音色")


def test_speed_and_language_are_validated():
    assert zipvoice.ZipVoiceAdapter.LANGUAGES == ("zh", "en", "yue", "mix")

    # Validated against the class/state helpers without a worker: construct the
    # object uninitialised, the setters only touch attributes.
    adapter = zipvoice.ZipVoiceAdapter.__new__(zipvoice.ZipVoiceAdapter)
    adapter._state_lock = threading.Lock()
    adapter.set_speed(0.5)
    adapter.set_speed(2.0)
    with pytest.raises(ValueError):
        adapter.set_speed(0.4)
    with pytest.raises(ValueError):
        adapter.set_speed(2.1)
    for language in ("auto", "zh", "en", "yue", "mix"):
        adapter.set_language(language)
    with pytest.raises(ValueError):
        adapter.set_language("ja")


def test_synthesize_forwards_kwargs_and_resamples_to_16k_pcm(monkeypatch, tmp_path):
    wav = (0.2 * np.sin(np.arange(24000) * 0.05)).astype(np.float32)
    proxy = _Proxy(wav=wav)
    adapter, _, _, _ = _adapter(monkeypatch, tmp_path, proxy=proxy,
                                speed=1.1, language="yue")
    adapter.set_voicepack("清晰干练-女声")
    pcm = adapter.synthesize("hello")
    assert isinstance(pcm, bytes) and len(pcm) == 16000 * 2
    assert pcm == zipvoice.downsample_24k_to_16k(wav)
    assert proxy.calls == [("synthesize", 65.0, {
        "text": "hello", "voicepack": "06qingyan", "language": "yue", "speed": 1.1})]

    # Speed and short settings change nothing on the child.
    adapter.set_speed(0.9)
    adapter.set_language("zh")
    adapter.set_voicepack("02zhushou")
    assert len(proxy.calls) == 1

    long_text = "x" * 300
    adapter.synthesize(long_text)
    assert proxy.calls[-1][1] == 240.0, "timeout is clamped to 240 s"
    assert adapter.synthesize("Hi.") == pcm


def test_synthesize_stream_yields_the_whole_sentence(monkeypatch, tmp_path):
    adapter, proxy, _, _ = _adapter(monkeypatch, tmp_path)
    chunks = list(adapter.synthesize_stream("Hi."))
    assert len(chunks) == 1 and len(chunks[0]) == 16000 * 2
    assert len(proxy.calls) == 1


def test_close_is_idempotent_and_refuses_later_synthesis(monkeypatch, tmp_path):
    adapter, proxy, _, _ = _adapter(monkeypatch, tmp_path)
    adapter.close()
    adapter.close()
    assert proxy.dropped == 1
    with pytest.raises(RuntimeError):
        adapter.synthesize("hi")


# ── child-side service ───────────────────────────────────────────────────────

def test_explicit_language_tag_wins_over_configured_and_auto():
    assert zvs.resolve_request_language("[yue] 你好", "zh") == ("yue", "[yue] 你好")
    assert zvs.resolve_request_language("[EN] hello", "auto") == ("en", "[EN] hello")


@pytest.mark.parametrize("language", ["zh", "en", "yue", "mix"])
def test_configured_language_prefixes_untagged_text(language):
    assert zvs.resolve_request_language("hello", language) == (
        language, "[{}] hello".format(language))


def test_auto_picks_mix_for_han_plus_latin():
    assert zvs.resolve_request_language("你好 hello", "auto") == (
        "mix", "[mix] 你好 hello")


@pytest.mark.parametrize("text, expected", [
    ("你好，今天天气很好。", "zh"),
    ("Hello there, how are you?", "en"),
    ("你喺边度？", "yue"),
])
def test_auto_detects_zh_en_yue(text, expected):
    assert zvs.resolve_request_language(text, "auto") == (
        expected, "[{}] {}".format(expected, text))


def test_unknown_configured_language_is_refused():
    with pytest.raises(ValueError):
        zvs.resolve_request_language("hello", "ja")


class _FakeRuntime:
    def __init__(self, wav=None):
        self.wav = (np.full(240, 0.25, dtype=np.float32) if wav is None else wav)
        self.loaded, self.generated = [], []

    def load_voicepack(self, stem):
        self.loaded.append(stem)
        return {"prompt_text": "prompt " + stem}

    def generate(self, text, prompt_text, stem, speed=None, seed=None):
        self.generated.append({"text": text, "prompt_text": prompt_text, "stem": stem,
                               "speed": speed, "seed": seed})
        return self.wav, {
            "rtf": 0.5, "wav_seconds": 0.01, "first_chunk_latency_s": 0.1,
            "n_chunks": 1, "num_step": 8, "speed": speed, "seed": seed,
            "stages_s": {}}


def _service(runtime):
    sessions = [zipvoice_service_session() for _ in range(3)]
    return zvs.ZipVoiceService("/models/zipvoice-multi", sessions[0], sessions[1],
                               sessions[2], runtime, threads=4, num_step=8)


def zipvoice_service_session():
    class _Session:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return _Session()


def test_the_service_resolves_language_and_selects_the_voicepack_stem():
    runtime = _FakeRuntime()
    svc = _service(runtime)
    wav, meta = svc.synthesize("[yue] 你好", voicepack="01yuewen",
                               language="auto", speed=1.1)
    assert runtime.loaded == ["01yuewen_yue"]
    assert runtime.generated == [{
        "text": "[yue] 你好", "prompt_text": "prompt 01yuewen_yue",
        "stem": "01yuewen_yue", "speed": 1.1, "seed": None}]
    assert meta["language"] == "yue" and meta["voicepack"] == "01yuewen"
    assert meta["stem"] == "01yuewen_yue" and meta["rtf"] == 0.5
    assert wav.dtype == np.float32 and wav.ndim == 1 and wav.size == 240

    svc.synthesize("你好 hello", voicepack="02zhushou", language="auto")
    assert runtime.loaded[-1] == "02zhushou_mix"
    assert runtime.generated[-1]["text"] == "[mix] 你好 hello"

    svc.synthesize("hello", voicepack="03yuanqi", language="zh")
    assert runtime.loaded[-1] == "03yuanqi_zh"
    assert runtime.generated[-1]["text"] == "[zh] hello"


def test_the_service_rejects_empty_text_empty_audio_and_nan():
    svc = _service(_FakeRuntime())
    with pytest.raises(ValueError):
        svc.synthesize("   ", voicepack="01yuewen")
    svc_nan = _service(_FakeRuntime(wav=np.array([np.nan], dtype=np.float32)))
    with pytest.raises(RuntimeError):
        svc_nan.synthesize("hello", voicepack="01yuewen")
    svc_empty = _service(_FakeRuntime(wav=np.zeros(0, dtype=np.float32)))
    with pytest.raises(RuntimeError):
        svc_empty.synthesize("hello", voicepack="01yuewen")


def test_close_releases_the_runtime_and_describe_reports_the_build():
    svc = _service(_FakeRuntime())
    described = svc.describe()
    assert described["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert described["threads"] == 4 and described["num_step"] == 8
    assert described["release_dir"] == "/models/zipvoice-multi"
    svc.close()
    with pytest.raises(RuntimeError):
        svc.synthesize("hello", voicepack="01yuewen")


# ── service build around a fake ort module ────────────────────────────────────

class _SessionOptions:
    def __init__(self):
        self.graph_optimization_level = None
        self.intra_op_num_threads = None
        self.inter_op_num_threads = None
        self.log_severity_level = None


class _BuiltSession:
    def __init__(self, path, options, providers, provider_options, reply_providers):
        self.path = path
        self.options = options
        self.providers = list(providers)
        self.provider_options = provider_options
        self._reply_providers = list(reply_providers)

    def get_providers(self):
        return list(self._reply_providers)


class _FakeOrt:
    __version__ = "1.24.0"

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = "ORT_ENABLE_ALL"

    def __init__(self, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
        self.reply_providers = list(providers)
        self.sessions = []

    def SessionOptions(self):
        return _SessionOptions()

    def InferenceSession(self, path, options, providers=None, provider_options=None):
        session = _BuiltSession(path, options, providers, provider_options,
                                self.reply_providers)
        self.sessions.append(session)
        return session


def _stub_tokenizer(monkeypatch):
    tokens = []
    stub = types.ModuleType("plugins.zipvoice_frontend.tokenizer_slim")

    class _Tokenizer:
        def __init__(self, token_file=None):
            tokens.append(token_file)

    stub.MultiLingualTokenizer = _Tokenizer
    monkeypatch.setitem(sys.modules, "plugins.zipvoice_frontend.tokenizer_slim", stub)
    return tokens


def test_build_creates_three_cuda_sessions_and_describes_them(monkeypatch, tmp_path):
    release = _release(tmp_path).resolve()
    fake_ort = _FakeOrt()
    monkeypatch.setattr(zvs, "ort", fake_ort)
    tokens = _stub_tokenizer(monkeypatch)

    svc = zvs.build(str(release), threads=2, num_step=6, device_id=1)
    assert [s.path for s in fake_ort.sessions] == [
        str(release / "onnx" / "text_encoder.onnx"),
        str(release / "onnx" / "fm_decoder.onnx"),
        str(release / "onnx" / "vocos.onnx"),
    ]
    for session in fake_ort.sessions:
        assert session.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        assert session.provider_options[0] == {
            "device_id": 1, "cudnn_conv_algo_search": "HEURISTIC"}
        assert session.options.graph_optimization_level == "ORT_ENABLE_ALL"
        assert session.options.intra_op_num_threads == 2
        assert session.options.inter_op_num_threads == 1
        assert session.options.log_severity_level == 3
    assert tokens == [str(release / "tokens.txt")]
    assert svc.describe() == {
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "threads": 2, "num_step": 6, "release_dir": str(release),
        "ort_version": "1.24.0"}
    svc.close()


def test_build_refuses_a_cpu_session(monkeypatch, tmp_path):
    fake_ort = _FakeOrt(providers=("CPUExecutionProvider",))
    monkeypatch.setattr(zvs, "ort", fake_ort)
    _stub_tokenizer(monkeypatch)
    with pytest.raises(RuntimeError, match="CUDA"):
        zvs.build(str(_release(tmp_path)))
    assert len(fake_ort.sessions) == 1, "must fail before touching the graph"


def test_build_requires_the_release_layout(monkeypatch, tmp_path):
    fake_ort = _FakeOrt()
    monkeypatch.setattr(zvs, "ort", fake_ort)
    with pytest.raises(FileNotFoundError, match="tokens.txt"):
        zvs.build(str(tmp_path))
    assert fake_ort.sessions == []


def test_build_without_onnxruntime_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(zvs, "ort", None)
    with pytest.raises(RuntimeError, match="onnxruntime"):
        zvs.build(str(_release(tmp_path)))


def test_the_load_lock_serializes_concurrent_holders(tmp_path):
    """Darvin starts three containers at once on one 8 GB Orin without a shared
    /models mount; their session builds must take turns through the same lock
    file instead of stacking three load peaks on one box."""
    first_in, release_first, second_in = (threading.Event(), threading.Event(),
                                          threading.Event())

    def hold():
        with zvs._load_lock(tmp_path):
            first_in.set()
            release_first.wait(5)

    def follow():
        first_in.wait(5)
        with zvs._load_lock(tmp_path):
            second_in.set()

    first = threading.Thread(target=hold)
    second = threading.Thread(target=follow)
    first.start()
    second.start()
    try:
        assert first_in.wait(5)
        assert not second_in.wait(0.3), "second holder entered while the first held the lock"
        release_first.set()
        assert second_in.wait(5)
    finally:
        release_first.set()
        first.join(5)
        second.join(5)


# ── vendored runtime with injected sessions ──────────────────────────────────

class _FakeTokenizer:
    def texts_to_tokens(self, texts):
        return [[ch for ch in text if not ch.isspace()] for text in texts]

    def tokens_to_token_ids(self, token_lists):
        return [[ord(tok[0]) % 50 + 1 for tok in toks] for toks in token_lists]


class _TeSess:
    def __init__(self, extra_frames=4):
        self.extra_frames = extra_frames
        self.calls = []

    def run(self, out_names, feed):
        self.calls.append((out_names, feed))
        n = int(feed["tokens"].shape[1])
        return [np.zeros((1, self.extra_frames + n, 100), dtype=np.float32)]


class _FmSess:
    def __init__(self):
        self.steps = 0

    def run(self, out_names, feed):
        assert out_names == ["v"]
        self.steps += 1
        return [np.zeros_like(feed["x"])]


class _VocosSess:
    def run(self, out_names, feed):
        assert out_names == ["wav"]
        frames = int(feed["mel"].shape[2])
        return [np.full((1, frames * 120), 0.2, dtype=np.float32)]


def _write_voicepack(release, stem):
    voicepacks = release / "voicepacks"
    voicepacks.mkdir(parents=True, exist_ok=True)
    np.savez(str(voicepacks / (stem + ".npz")),
             prompt_features=np.zeros((1, 4, 100), dtype=np.float32),
             prompt_features_len=np.array(4, dtype=np.int64),
             prompt_duration=np.array(2.0, dtype=np.float32),
             prompt_rms=np.array(0.05, dtype=np.float32),
             prompt_text=np.array("你好"),
             speaker=np.array("01yuewen"),
             language=np.array("yue"))


def test_runtime_generates_audio_with_injected_sessions(tmp_path):
    _write_voicepack(tmp_path, "01yuewen_yue")
    te, fm, vocos = _TeSess(), _FmSess(), _VocosSess()
    runtime = zvr.ZipVoiceRuntime(te, fm, vocos, _FakeTokenizer(), tmp_path, num_step=3)
    wav, metrics = runtime.generate("[yue] 你好", "你好", "01yuewen_yue",
                                    speed=1.2, seed=7)
    assert wav.ndim == 1 and wav.dtype == np.float32 and wav.size > 0
    assert np.all(np.isfinite(wav))
    assert fm.steps == 3 == metrics["num_step"]
    assert metrics["seed"] == 7 and metrics["speed"] == 1.2
    assert metrics["n_chunks"] == 1
    assert metrics["voicepack"]["stem"] == "01yuewen_yue"
    assert metrics["voicepack"]["language"] == "yue"
    assert metrics["first_chunk_latency_s"] is not None
    assert "rtf" in metrics
    assert np.allclose(te.calls[0][1]["speed"], [1.2])
    assert te.calls[0][1]["prompt_tokens"].shape[1] == 3


def test_text_helpers_match_the_release_behaviour():
    assert zvr.add_punctuation("你好") == "你好."
    assert zvr.add_punctuation("你好！") == "你好！"
    assert zvr.chunk_tokens_punctuation(["a", "b", ".", "c", "."], max_tokens=10) == [
        ["a", "b", ".", "c", "."]]
    assert zvr.chunk_tokens_punctuation(["a", "b", ".", "c", "."], max_tokens=3) == [
        ["a", "b", "."], ["c", "."]]
    fused = zvr.cross_fade_concat(
        [np.ones(1000, np.float32), np.ones(1000, np.float32)],
        fade_duration=0.01, sample_rate=24000)
    assert fused.shape == (1000 + 1000 - 240,)
    assert np.allclose(fused, 1.0)


def test_trim_edge_silence_keeps_speech_and_drops_dead_air():
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.2 * np.sin(2 * np.pi * 440 * t)
    padded = np.concatenate([np.zeros(sr, np.float32), tone, np.zeros(sr, np.float32)])
    trimmed = zvr.trim_edge_silence(padded, sr=sr, keep_silence_ms=100)
    assert 0 < trimmed.size < padded.size
    assert sr * 0.95 < trimmed.size < sr * 1.3


# ── model_downloader front door ───────────────────────────────────────────────

def _patch_archive(monkeypatch):
    seen = {}

    def fake_archive(name, model_dir, url, entry, progress_cb=None, stage_cb=None):
        seen.update(name=name, model_dir=model_dir, url=url, entry=entry,
                    progress_cb=progress_cb, stage_cb=stage_cb)

    monkeypatch.setattr(md, "ensure_verified_archive", fake_archive)
    monkeypatch.setattr(md, "require_models_subpath", lambda path: path)
    return seen


def test_ensure_zipvoice_model_forwards_the_pinned_archive(monkeypatch):
    seen = _patch_archive(monkeypatch)
    progress, stage = lambda *a: None, lambda *a: None
    out = md.ensure_zipvoice_model("/models/zipvoice-multi", progress, stage)
    assert out == "/models/zipvoice-multi"
    assert seen["name"] == "zipvoice-multi/v3"
    assert seen["entry"] is md.ZIPVOICE_MODEL_ARCHIVE
    assert seen["url"] == (
        md.ZIPVOICE_MODEL_BASE.rstrip("/") + "/"
        + md.ZIPVOICE_MODEL_ARCHIVE["archive"])
    assert seen["progress_cb"] is progress and seen["stage_cb"] is stage
    assert md.ZIPVOICE_MODEL_ARCHIVE["size"] > 0
    assert len(md.ZIPVOICE_MODEL_ARCHIVE["sha256"]) == 64
    assert "ruabick/zipvoice" in md.ZIPVOICE_MODEL_BASE


def test_the_zipvoice_base_url_supports_a_file_template(monkeypatch):
    seen = _patch_archive(monkeypatch)
    monkeypatch.setattr(
        md, "ZIPVOICE_MODEL_BASE",
        "https://modelscope.cn/api/v1/models/ruabick/zipvoice/repo"
        "?Revision=master&FilePath={file}")
    md.ensure_zipvoice_model("/models/zipvoice-multi")
    assert seen["url"].endswith("FilePath=zipvoice-multi-fp32-v3.tar.gz")


# ── vendored frontend smoke (skipped when its native deps are absent) ────────

_FRONTEND_DEPS = ("piper_phonemize", "pypinyin", "cn2an", "inflect", "num2words")
_HAS_FRONTEND_DEPS = all(
    importlib.util.find_spec(name) is not None for name in _FRONTEND_DEPS)


@pytest.mark.skipif(not _HAS_FRONTEND_DEPS,
                    reason="piper_phonemize / frontend deps not installed here")
def test_vendored_frontend_tokenizes_all_four_languages():
    from plugins.zipvoice_frontend.__main__ import self_check
    from plugins.zipvoice_frontend.tokenizer_slim import MultiLingualTokenizer

    tokenizer = MultiLingualTokenizer(token_file=str(FRONTEND_DIR / "tokens.txt"))
    for text in ("[zh] 你好", "[en] hello", "[yue] 你好", "[mix] 你好 hello"):
        ids = tokenizer.texts_to_token_ids([text])[0]
        assert ids and all(0 <= i <= 366 for i in ids), text
        tokens, trace = tokenizer.tokenize_with_trace(text)
        assert tokens == tokenizer.texts_to_tokens([text])[0], text
        assert trace["tokens"] == tokens and trace["lang"] and trace["tn"]
    self_check()


# ── the evaluation log must never echo test-set text ─────────────────────────

def test_adapter_logs_the_input_length_not_the_text(monkeypatch, tmp_path, caplog):
    adapter, _, _, _ = _adapter(monkeypatch, tmp_path)
    sentinel = "测试集里的秘密句子，不能出现在日志里"
    with caplog.at_level("INFO", logger=zipvoice.log.name):
        adapter.synthesize(sentinel)
    assert sentinel not in caplog.text
    assert "synthesizing {} chars".format(len(sentinel)) in caplog.text


@pytest.mark.parametrize("wav", [np.zeros(0, dtype=np.float32),
                                 np.array([np.nan], dtype=np.float32)])
def test_the_service_error_messages_do_not_echo_the_text(wav):
    svc = _service(_FakeRuntime(wav=wav))
    sentinel = "测试集里的秘密句子"
    with pytest.raises(RuntimeError) as excinfo:
        svc.synthesize(sentinel, voicepack="01yuewen")
    assert sentinel not in str(excinfo.value)
    assert "{} chars of input".format(len(sentinel)) in str(excinfo.value)


class _TracingTokenizer(_FakeTokenizer):
    def tokenize_with_trace(self, text):
        tokens = self.texts_to_tokens([text])[0]
        return tokens, {"lang": "zh", "raw": text, "tn": text, "tokens": tokens}


def test_runtime_logs_lengths_and_never_the_utterance(tmp_path, caplog):
    _write_voicepack(tmp_path, "01yuewen_yue")
    runtime = zvr.ZipVoiceRuntime(
        _TeSess(), _FmSess(), _VocosSess(), _TracingTokenizer(), tmp_path,
        num_step=1)
    sentinel = "测试集秘密句子XYZ"
    prompt = "提示词也保密"
    with caplog.at_level("INFO", logger=zvr.log.name):
        runtime.generate(sentinel, prompt, "01yuewen_yue", seed=1)
    assert sentinel not in caplog.text and prompt not in caplog.text
    assert "raw_chars=" in caplog.text and "tn_chars=" in caplog.text
    assert "g2p_tokens=" in caplog.text


class _EmptyTextTokenizer:
    def tokenize_with_trace(self, text):
        return [], {"lang": "zh", "raw": text, "tn": text, "tokens": []}

    def texts_to_tokens(self, texts):
        return [["a"] for _ in texts]

    def tokens_to_token_ids(self, token_lists):
        return [[1] for _ in token_lists]


def test_runtime_errors_name_the_length_not_the_text(tmp_path):
    _write_voicepack(tmp_path, "01yuewen_yue")
    runtime = zvr.ZipVoiceRuntime(
        _TeSess(), _FmSess(), _VocosSess(), _EmptyTextTokenizer(), tmp_path,
        num_step=1)
    sentinel = "测试集秘密句子"
    with pytest.raises(ValueError) as excinfo:
        runtime.generate(sentinel, "提示词", "01yuewen_yue", seed=1)
    assert sentinel not in str(excinfo.value)
    assert "empty text tokenization for {} chars".format(len(sentinel)) in str(excinfo.value)


def test_mcp_log_payloads_redact_free_text():
    import main

    sentinel = "测试集里的秘密句子，不能出现在日志里"
    args = {"action": "speak", "instance_id": "tts", "text": sentinel}
    brief = main._brief(args)
    assert sentinel not in brief
    assert "<{} chars>".format(len(sentinel)) in brief
    result = {"status": "queued", "action_id": "speak-1", "text": sentinel}
    assert sentinel not in main._brief(result)
    assert main._redact_for_log({"nested": [{"query": sentinel, "n": 1}]}) == {
        "nested": [{"query": "<{} chars>".format(len(sentinel)), "n": 1}]}


def test_mcp_http_logs_redact_utterance_but_reply_keeps_payload():
    import io
    import json
    import logging
    import urllib.request
    from unittest.mock import patch

    import main

    class _SpeakBundle:
        def get_all_tools(self):
            return [{"name": "tts"}]

        def dispatch(self, name, args):
            return {"status": "queued", "action_id": "speak-1",
                    "text": args.get("text", "")}

        def owns(self, name):
            return name == "tts"

    sentinel = "测试集里的秘密句子，不能出现在日志里"
    captured = io.StringIO()
    handler = logging.StreamHandler(captured)
    main.log.addHandler(handler)
    old_level = main.log.level
    main.log.setLevel(logging.INFO)
    server = main.ThreadingHTTPServer(("127.0.0.1", 0), main.make_handler())
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with patch.object(main, "_bundle", _SpeakBundle()):
            body = json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "tts", "arguments": {
                    "action": "speak", "text": sentinel}},
            }).encode()
            request = urllib.request.Request(
                "http://127.0.0.1:%d" % server.server_port, body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.load(response)["result"]["content"][0]["text"]
        assert json.loads(payload)["text"] == sentinel
        logged = captured.getvalue()
        assert sentinel not in logged
        assert "<{} chars>".format(len(sentinel)) in logged
    finally:
        server.shutdown()
        server.server_close()
        worker.join(2)
        main.log.removeHandler(handler)
        main.log.setLevel(old_level)

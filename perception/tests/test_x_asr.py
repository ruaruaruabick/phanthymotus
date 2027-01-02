"""Pure helpers of the X-ASR adapter: per-device weight names and lang tag.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest perception/tests/test_x_asr.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from plugins import x_asr  # noqa: E402


def test_cpu_and_gpu_load_their_own_weight_files():
    assert x_asr.weight_files("cpu") == (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
    )
    assert x_asr.weight_files("gpu") == (
        "encoder-epoch-99-avg-1.fp16.onnx",
        "decoder-epoch-99-avg-1.fp16.onnx",
        "joiner-epoch-99-avg-1.fp16.onnx",
    )
    # Unknown values fall back to the cpu bundle, same as normalize_device.
    assert x_asr.weight_files("cuda") == x_asr.weight_files("cpu")


def test_infer_language_from_transcript():
    assert x_asr.infer_language("今天天气不错，我们出发吧。") == "zh"
    assert x_asr.infer_language("Hello, how are you today?") == "en"
    assert x_asr.infer_language("今日天气唔错") == "yue"
    assert x_asr.infer_language("我们今天用 ROS 2 出发吧") == "zh"
    assert x_asr.infer_language("ok go 好的") == "en"
    assert x_asr.infer_language("12345 ...") == ""
    assert x_asr.infer_language("") == ""


def test_gpu_bundle_is_a_pinned_modelscope_archive(monkeypatch):
    from utils import model_downloader as md

    seen = {}

    def fake_archive(name, model_dir, url, entry, progress_cb=None, stage_cb=None):
        seen.update(name=name, model_dir=model_dir, url=url, entry=entry,
                    progress_cb=progress_cb, stage_cb=stage_cb)

    monkeypatch.setattr(md, "ensure_verified_archive", fake_archive)
    monkeypatch.setattr(md, "require_models_subpath", lambda path: path)
    progress, stage = object(), object()
    md.ensure_gpu_model("asr_x_asr_gpu", "/models/sherpa-onnx/x-asr-zh-en-gpu",
                        progress_cb=progress, stage_cb=stage)

    assert seen["name"] == "x-asr-zh-en/fp16"
    assert seen["model_dir"] == "/models/sherpa-onnx/x-asr-zh-en-gpu"
    assert seen["entry"] is md.X_ASR_GPU_ARCHIVE
    assert seen["url"] == (
        md.X_ASR_GPU_MODEL_BASE.rstrip("/") + "/"
        + md.X_ASR_GPU_ARCHIVE["archive"])
    assert seen["progress_cb"] is progress and seen["stage_cb"] is stage
    assert md.X_ASR_GPU_ARCHIVE["size"] > 0
    assert len(md.X_ASR_GPU_ARCHIVE["sha256"]) == 64
    assert "ruabick/x-asr" in md.X_ASR_GPU_MODEL_BASE


def test_install_x_asr_fp16_sources_and_private_host_detection():
    from utils import install_x_asr_fp16 as inst

    assert inst.RELEASE_BASE in inst.SOURCES
    assert inst.DARVIN_RELEASE_BASE in inst.SOURCES
    assert inst.SOURCES[-1].startswith("https://")
    assert inst._is_private_host(inst.RELEASE_BASE) is True
    assert inst._is_private_host(inst.DARVIN_RELEASE_BASE) is True
    assert inst._is_private_host("https://modelscope.cn/models/ruabick/x-asr") is False

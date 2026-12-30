"""Cantonese G2P layer aligned with the yue_e2e Kokoro frontend pipeline.

Pipeline (mirrors ``kokoro_trt_frontend.Frontend._cantonese``):
    NFKC / 〇->零 / 汉字间·->空格
      -> cn2an.transform(text.replace("–", "，"), "an2cn")
      -> _apply_yue_liang
      -> PureS2HK.convert_cantonese_safe
      -> ToJyutping 3.3.0 customize(cantonese_readings + 5 traditional
         overrides).get_ipa_list
      -> normalize_cantonese_ipa per syllable
      -> punctuation mapped to ZipVoice vocabulary symbols; whitespace dropped

Read-only frozen assets (SHA256 verified before load, shared by training,
inference and evaluation), vendored beside this module:
- ``ToJyutping/trie.txt``
  ``be226ae4105da8bbc81099f6a7db62faabea2db8f227ecd8264fb6b7bfa8c479`` (3.3.0)
- ``frontend_data/s2hk_pure.py``
  ``e759175aff14b1426bdeb13836b5e8dde0e5b630e7a88b678c5e14a38fb088a6``
- ``frontend_data/s2hk_cantonese.json.gz``
  ``4e506e6cd9a129f8d07e9d0a9fe93e32e06fb2dac1d5de609703b47e1d17faca``
- ``frontend_lexicon_zipvoice.json`` (ZipVoice-only
  subset of yue_e2e/release/assets/frontend_lexicon.json, verified in
  ``frontend_tn``) ``8a195a08a8a486bf2de4f06ba3a85d046022f8f9e10e38da595b26e34bcfc969``

The two asset directories default to the copies inside this package; the
``ZIPVOICE_FT_TOJYUTPING_DIR`` / ``ZIPVOICE_FT_FRONTEND_DATA_DIR`` environment
variables override them for local evaluation runs.

The ToJyutping package is loaded from its explicit source directory under a
private module name so it can never collide with a bundled 3.2.0 copy on
``sys.path``.
"""

import hashlib
import importlib.util
import os
import re
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cn2an

from .frontend_tn import _apply_yue_liang, cantonese_readings

_HERE = Path(__file__).resolve().parent
TOJYUTPING_PACKAGE_DIR = Path(
    os.environ.get("ZIPVOICE_FT_TOJYUTPING_DIR") or _HERE / "ToJyutping"
)
TOJYUTPING_VERSION = "3.3.0"
TOJYUTPING_TRIE_SHA256 = "be226ae4105da8bbc81099f6a7db62faabea2db8f227ecd8264fb6b7bfa8c479"

FRONTEND_DATA_DIR = Path(
    os.environ.get("ZIPVOICE_FT_FRONTEND_DATA_DIR") or _HERE / "frontend_data"
)
S2HK_PURE_SHA256 = "e759175aff14b1426bdeb13836b5e8dde0e5b630e7a88b678c5e14a38fb088a6"
S2HK_CANTONESE_SHA256 = (
    "4e506e6cd9a129f8d07e9d0a9fe93e32e06fb2dac1d5de609703b47e1d17faca"
)

# ToJyutping 3.3.0 updated dictionary entries for simplified 铺头/铺面/铺位/当铺/
# 杂货铺, but the pipeline converts to HK Traditional via s2hk before lookup.
# These five traditional overrides bring the 3.3.0 correction into the
# traditional path without touching frozen yue_e2e assets.
YUE_TRADITIONAL_READING_OVERRIDES: Dict[str, str] = {
    "鋪頭": "pou3 tau2",
    "鋪面": "pou3 min2",
    "鋪位": "pou3 wai2",
    "當鋪": "dong3 pou2",
    "雜貨鋪": "zaap6 fo3 pou2",
}

# ZipVoice vocabulary punctuation mapping (mirrors kokoro _YUE_PUNCT_TO_KOKORO
# but maps straight to the 367-token ZipVoice vocabulary).
_YUE_PUNCT_TO_TOKEN = str.maketrans(
    {
        "。": ".",
        "，": ",",
        "、": ",",
        "！": "!",
        "？": "?",
        "；": ";",
        "：": ":",
        "（": "(",
        "）": ")",
        "「": '"',
        "」": '"',
        "『": '"',
        "』": '"',
        "“": '"',
        "”": '"',
        "【": "(",
        "】": ")",
        "—": "-",
        "–": "-",
        "…": "-",
        "⋯": "-",
        "‘": "'",
        "’": "'",
    }
)

_YUE_HAN_DOT_RE = re.compile(r"(?<=[\u4e00-\u9fff])·(?=[\u4e00-\u9fff])")

_TOJYUTPING_MODULE_NAME = "_zipvoice_ft_tojyutping_3_3_0"
_S2HK_MODULE_NAME = "_zipvoice_ft_s2hk_pure"

_YUE_G2P: Optional[Tuple[object, object]] = None
_YUE_G2P_LOCK = threading.RLock()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_frozen_asset(path: Path, expected_sha256: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen {label} asset not found: {path}")
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"Frozen {label} asset hash mismatch: {path} "
            f"sha256={actual} expected={expected_sha256}"
        )


def _tojyutping_dir() -> Path:
    override = os.environ.get("ZIPVOICE_FT_TOJYUTPING_DIR")
    return Path(override) if override else TOJYUTPING_PACKAGE_DIR


def _frontend_data_dir() -> Path:
    override = os.environ.get("ZIPVOICE_FT_FRONTEND_DATA_DIR")
    return Path(override) if override else FRONTEND_DATA_DIR


def _load_module(
    module_name: str, file_path: Path, package_dir: Optional[Path] = None
):
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    kwargs = {}
    if package_dir is not None:
        kwargs["submodule_search_locations"] = [str(package_dir)]
    spec = importlib.util.spec_from_file_location(module_name, file_path, **kwargs)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _build_yue_g2p() -> Tuple[object, object]:
    tojyutping_dir = _tojyutping_dir()
    frontend_data_dir = _frontend_data_dir()
    trie_path = tojyutping_dir / "trie.txt"
    s2hk_pure_path = frontend_data_dir / "s2hk_pure.py"
    s2hk_table_path = frontend_data_dir / "s2hk_cantonese.json.gz"
    _verify_frozen_asset(trie_path, TOJYUTPING_TRIE_SHA256, "ToJyutping trie.txt")
    _verify_frozen_asset(s2hk_pure_path, S2HK_PURE_SHA256, "s2hk_pure.py")
    _verify_frozen_asset(
        s2hk_table_path, S2HK_CANTONESE_SHA256, "s2hk_cantonese.json.gz"
    )

    tojyutping = _load_module(
        _TOJYUTPING_MODULE_NAME,
        tojyutping_dir / "__init__.py",
        package_dir=tojyutping_dir,
    )
    version = getattr(tojyutping, "__version__", None)
    if version != TOJYUTPING_VERSION:
        raise RuntimeError(
            f"ToJyutping version mismatch: {version!r}, expected "
            f"{TOJYUTPING_VERSION!r} ({tojyutping_dir})"
        )

    s2hk_module = _load_module(_S2HK_MODULE_NAME, s2hk_pure_path)
    s2hk = s2hk_module.PureS2HK(s2hk_table_path)

    readings = dict(cantonese_readings())
    readings.update(YUE_TRADITIONAL_READING_OVERRIDES)
    g2p = tojyutping.customize(readings)
    return g2p, s2hk


def _get_yue_g2p() -> Tuple[object, object]:
    global _YUE_G2P
    if _YUE_G2P is not None:
        return _YUE_G2P
    with _YUE_G2P_LOCK:
        if _YUE_G2P is None:
            _YUE_G2P = _build_yue_g2p()
        return _YUE_G2P


def cantonese_readings_with_overrides() -> Dict[str, str]:
    readings = dict(cantonese_readings())
    readings.update(YUE_TRADITIONAL_READING_OVERRIDES)
    return readings


def normalize_cantonese_ipa(ipa: str) -> str:
    """Port of ``kokoro_trt_frontend.Frontend._normalize_cantonese_ipa``."""
    s = ipa.replace("t\u0361s", "ʦ").replace("kʰʷ", "kʰw").replace("kʷ", "kw")
    for combining in ("\u032f", "\u0311", "\u0329", "\u030d"):
        s = s.replace(combining, "")
    s = s.replace("˧˥", "²").replace("˨˩", "⁴").replace("˩˧", "⁵")
    s = s.replace("˥", "¹").replace("˧", "³").replace("˨", "⁶")
    return s


def prepare_yue_text(text: str) -> str:
    """Text preparation identical to the numeric/s2hk prefix of ``_cantonese``."""
    text = unicodedata.normalize("NFKC", text).replace("〇", "零")
    text = _YUE_HAN_DOT_RE.sub(" ", text)
    text = cn2an.transform(text.replace("–", "，"), "an2cn")
    text = _apply_yue_liang(text)
    _, s2hk = _get_yue_g2p()
    return s2hk.convert_cantonese_safe(text)


def text_to_yue_tokens(text: str) -> List[str]:
    """Convert Cantonese text to per-symbol ZipVoice tokens.

    Mirrors ``kokoro_trt_frontend.Frontend._cantonese`` (NFKC / cn2an / 两
    normalization / s2hk / ToJyutping 3.3.0 customize + 5 traditional overrides
    / IPA tone normalization) and maps punctuation to the ZipVoice vocabulary.
    Whitespace does not produce tokens.
    """
    if not text:
        return []
    g2p, s2hk = _get_yue_g2p()
    prepared = unicodedata.normalize("NFKC", text).replace("〇", "零")
    prepared = _YUE_HAN_DOT_RE.sub(" ", prepared)
    prepared = cn2an.transform(prepared.replace("–", "，"), "an2cn")
    prepared = _apply_yue_liang(prepared)
    hk = s2hk.convert_cantonese_safe(prepared)

    tokens: List[str] = []
    for ch, ipa in g2p.get_ipa_list(hk):
        if ipa is not None:
            for syllable in ipa.split("."):
                if syllable:
                    tokens.extend(normalize_cantonese_ipa(syllable))
            continue
        mapped = ch.translate(_YUE_PUNCT_TO_TOKEN)
        for symbol in mapped:
            if symbol and not symbol.isspace():
                tokens.append(symbol)
    return tokens

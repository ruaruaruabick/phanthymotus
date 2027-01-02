"""Install the X-ASR fp16 GPU weights into the image at build time.

`device: gpu` on X-ASR needs the seven all-fp16 files (299 MiB unpacked),
shipped as one tar.gz. The build layer fetches that archive and unpacks it into
MODEL_DIR so the ASR plugin never touches the network at run time: the
evaluation containers run with no egress of their own, and a startup download
that stalls is indistinguishable from a hung model load (it aborted the
2026-12-31 submission with exit code 1 three minutes in).

The archive is pinned by size (284,447,366 B) and SHA256, so the release can
be mirrored freely: the JuiceFS release server is tried first because it is
what the build hosts can reach, ModelScope stays as the second source (same
bytes, same pin). Downloaded through an opener with proxies disabled — the
build hosts export http_proxy, and the internal release server is not behind
it.
"""
from __future__ import annotations

import hashlib
import ipaddress
import os
import shutil
import tarfile
import tempfile
import time
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from utils.model_downloader import X_ASR_GPU_ARCHIVE, X_ASR_GPU_MODEL_BASE

REVISION = "x-asr-zh-en-punct-fp16-r1"
# JuiceFS release servers across the dev/build and Darvin Jetson subnets
# (http://<gateway>:34567/<user>/... → /mnt/data/<user>/...).
RELEASE_BASE = ("http://172.28.4.81:34567/liyuhan/asr/releases/" + REVISION)
DARVIN_RELEASE_BASE = ("http://172.23.4.31:34567/liyuhan/asr/releases/" + REVISION)

ARCHIVE = X_ASR_GPU_ARCHIVE["archive"]
ARCHIVE_SIZE = X_ASR_GPU_ARCHIVE["size"]
ARCHIVE_SHA256 = X_ASR_GPU_ARCHIVE["sha256"]
BASE_URL = RELEASE_BASE

# Revision in the directory name: bumping REVISION installs beside the old
# copy instead of reusing whatever the previous build left there (same
# convention as whisper-turbo / qwen3-asr).
MODEL_DIR = "/opt/asr-models/x-asr-zh-en-fp16/" + REVISION

SOURCES = (RELEASE_BASE, DARVIN_RELEASE_BASE, X_ASR_GPU_MODEL_BASE)

REQUIRED_FILES = (
    "encoder-epoch-99-avg-1.fp16.onnx",
    "decoder-epoch-99-avg-1.fp16.onnx",
    "joiner-epoch-99-avg-1.fp16.onnx",
    "tokens.txt",
    "bpe.model",
    "bpe.vocab",
    "hotwords.txt",
)


def _installed(root: str) -> bool:
    return all(
        os.path.isfile(os.path.join(root, name))
        and os.path.getsize(os.path.join(root, name)) > 0
        for name in REQUIRED_FILES
    )


def _verify(path: str) -> None:
    size = os.path.getsize(path)
    if size != ARCHIVE_SIZE:
        raise ValueError(f"size mismatch for {ARCHIVE}: expected "
                         f"{ARCHIVE_SIZE}, got {size}")
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"SHA256 mismatch for {ARCHIVE}: expected "
                         f"{ARCHIVE_SHA256}, got {actual}")


def _is_private_host(url: str) -> bool:
    host = urlparse(url).hostname or ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host in ("localhost",)
    return ip.is_private or ip.is_loopback


def _fetch(url: str, destination: str) -> None:
    """Download one URL, retrying and dropping partial files; verify the pin."""
    private = _is_private_host(url)
    # Build hosts may export http_proxy for internet access; bypass it only for
    # internal JuiceFS gateways so external fallbacks (ModelScope) still work.
    opener = build_opener(ProxyHandler({})) if private else build_opener()
    attempts = 2 if private else 3
    timeout = 20 if private else 120
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            print(f"[install_x_asr_fp16] downloading {url} "
                  f"(attempt {attempt}/{attempts})", flush=True)
            with opener.open(url, timeout=timeout) as response, \
                    open(destination, "wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
            _verify(destination)
            return
        except Exception as error:      # noqa: BLE001 — an unusable source
            last_error = error
            if os.path.exists(destination):
                os.unlink(destination)
            if attempt < attempts:
                time.sleep(2 if private else 3)
    raise RuntimeError(f"x-asr fp16: failed to download {url}") from last_error


def _extract(archive: str, destination: str) -> None:
    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        if not members:
            raise RuntimeError(f"Empty archive: {archive}")
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive entry: {member.name}")
            if member.name.startswith("/") or \
                    any(part in ("", ".", "..")
                        for part in member.name.split("/")):
                raise ValueError(f"Unsafe archive entry: {member.name}")
        handle.extractall(destination, members=members)


def ensure_installed(model_dir: str = MODEL_DIR) -> str:
    """Make MODEL_DIR hold the pinned weights; returns the directory."""
    root = os.path.normpath(model_dir)
    if _installed(root):
        print(f"[install_x_asr_fp16] already installed at {root}", flush=True)
        return root

    parent = os.path.dirname(root)
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".x-asr-fp16-", dir=parent)
    try:
        archive = os.path.join(staging, ARCHIVE)
        last_error = None
        for source in SOURCES:
            url = source.rstrip("/") + "/" + ARCHIVE
            try:
                _fetch(url, archive)
                last_error = None
                break
            except RuntimeError as error:
                last_error = error
                print(f"[install_x_asr_fp16] source failed: {error}", flush=True)
        if last_error is not None:
            raise last_error
        payload = os.path.join(staging, "payload")
        os.makedirs(payload)
        _extract(archive, payload)
        os.unlink(archive)
        missing = [name for name in REQUIRED_FILES
                   if not os.path.isfile(os.path.join(payload, name))]
        if missing:
            raise RuntimeError(f"x-asr fp16 archive is missing {missing}")
        if os.path.isdir(root):
            shutil.rmtree(root)
        os.replace(payload, root)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    total = sum(os.path.getsize(os.path.join(root, name))
                for name in REQUIRED_FILES)
    print(f"[install_x_asr_fp16] installed {len(REQUIRED_FILES)} files "
          f"({total / (1024 * 1024):.1f} MiB) at {root}", flush=True)
    return root


if __name__ == "__main__":
    ensure_installed()

"""ZipVoice generation core for the perception ORT worker child.

Vendored from ``zipvoice_js/release/runtime/zipvoice_js_runtime.py`` with the
CLI, WAV I/O, resampling and session construction removed: the three ONNX
sessions and the ``MultiLingualTokenizer`` are built in
``plugins/zipvoice_service.py`` (inside the spawned ort_worker child, the only
process allowed to own an ONNX Runtime session) and injected here. This module
imports numpy only.

Replicates upstream ``zipvoice/bin/infer_zipvoice.generate_sentence``:

  chunk_tokens_punctuation -> per chunk: text_encoder -> Euler ODE (t_shift,
  guidance via fm_decoder) -> drop prompt frames -> /feat_scale transpose ->
  vocos -> clamp(-1,1) -> rms rescale (if prompt_rms < target_rms) ->
  cross_fade_concat(0.1 s) -> remove edge silence (100 ms keep, -50 dBFS)

Output is 24 kHz mono float32; the parent adapter converts it to the 16 kHz
PCM the TTS node publishes (utils/resample.py::downsample_24k_to_16k).

Python 3.8 compatible (jp511 runs py3.8 / onnxruntime 1.15.1).
"""

import logging
import math
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLING_RATE = 24000
PUNCTUATION = {";", ":", ",", ".", "!", "?", "；", "：", "，", "。", "！", "？"}
VOICEPACKS_SUBDIR = "voicepacks"


# ---------------------------------------------------------------------------
# Text helpers (mirrors of zipvoice/utils/infer.py, numpy/str only)
# ---------------------------------------------------------------------------


def add_punctuation(text):
    text = text.strip()
    if not text:
        return "."
    if text[-1] not in PUNCTUATION:
        text += "."
    return text


def chunk_tokens_punctuation(tokens_list, max_tokens=100):
    sentences = []
    current_sentence = []
    for token in tokens_list:
        if (
            len(current_sentence) == 0
            and len(sentences) != 0
            and (token in PUNCTUATION or token == " ")
        ):
            sentences[-1].append(token)
        else:
            current_sentence.append(token)
            if token in PUNCTUATION:
                sentences.append(current_sentence)
                current_sentence = []
    if len(current_sentence) != 0:
        sentences.append(current_sentence)

    chunks = []
    current_chunk = []
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_tokens:
            current_chunk.extend(sentence)
        else:
            if len(current_chunk) > 0:
                chunks.append(current_chunk)
            current_chunk = sentence
    if len(current_chunk) > 0:
        chunks.append(current_chunk)
    return chunks


def cross_fade_concat(chunks, fade_duration=0.1, sample_rate=SAMPLING_RATE):
    if len(chunks) <= 1:
        return (
            np.asarray(chunks[0], dtype=np.float32)
            if chunks
            else np.zeros(0, dtype=np.float32)
        )
    fade_samples = int(fade_duration * sample_rate)
    if fade_samples <= 0:
        return np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
    final = np.asarray(chunks[0], dtype=np.float32)
    for next_chunk in chunks[1:]:
        next_chunk = np.asarray(next_chunk, dtype=np.float32)
        k = min(fade_samples, final.shape[-1], next_chunk.shape[-1])
        if k <= 0:
            final = np.concatenate([final, next_chunk])
            continue
        fade = np.linspace(1.0, 0.0, k).astype(np.float32)
        final = np.concatenate(
            [
                final[:-k],
                final[-k:] * fade + next_chunk[:k] * (1.0 - fade),
                next_chunk[k:],
            ]
        ).astype(np.float32)
    return final


# ---------------------------------------------------------------------------
# Edge silence removal: numpy replica of upstream
# remove_silence(tensor, sr, only_edge=True, trail_sil=0), i.e. pydub
# tensor_to_audiosegment -> remove_silence_edges(keep_silence=100, thresh=-50)
# -> audiosegment_to_tensor.
# ---------------------------------------------------------------------------


def _rms_int16(seg):
    if seg.size == 0:
        return 0
    vals = seg.astype(np.int64)
    ss = int(np.sum(vals * vals))
    if ss <= 0:
        return 0
    return int(math.sqrt(ss / float(vals.size)))


def _pydub_len_ms(pcm, sr=SAMPLING_RATE):
    # AudioSegment.__len__: round(1000 * frame_count / frame_rate)
    return int(round(1000.0 * int(pcm.size) / float(sr)))


def _pydub_slice_ms(pcm, start_ms, end_ms, sr=SAMPLING_RATE):
    """Replica of AudioSegment.__getitem__("ms slice") for mono int16.

    pydub converts ms to int(ms * sr / 1000) samples and zero-pads missing
    frames (up to 2 ms) when the rounded end exceeds the data length, which is
    how its final length ends up a multiple of ms boundaries.
    """
    len_ms = _pydub_len_ms(pcm, sr)
    if start_ms is None:
        start_ms = 0
    if end_ms is None:
        end_ms = len_ms
    if start_ms > len_ms:
        start_ms = len_ms
    if end_ms > len_ms:
        end_ms = len_ms
    start_f = int(start_ms * sr / 1000.0)
    end_f = int(end_ms * sr / 1000.0)
    seg = pcm[start_f:end_f]
    expected = end_f - start_f
    missing = expected - int(seg.size)
    if missing > 0:
        max_fill = int(2 * sr / 1000.0)
        if missing > max_fill:
            raise ValueError(
                "pydub slice missing too many frames: {}".format(missing)
            )
        seg = np.concatenate([seg, np.zeros(missing, dtype=np.int16)])
    return seg


def _detect_leading_silence_ms(pcm, sr=SAMPLING_RATE, thresh_db=-50.0, chunk_ms=10):
    len_ms = _pydub_len_ms(pcm, sr)
    trim_ms = 0
    while trim_ms < len_ms:
        chunk = _pydub_slice_ms(pcm, trim_ms, trim_ms + chunk_ms, sr)
        rms = _rms_int16(chunk)
        if rms <= 0:
            dbfs = float("-inf")
        else:
            dbfs = 20.0 * math.log10(rms / 32768.0)
        if not (dbfs < thresh_db):
            break
        trim_ms += chunk_ms
    return min(trim_ms, len_ms)


def trim_edge_silence(
    samples, sr=SAMPLING_RATE, keep_silence_ms=100, thresh_db=-50.0
):
    """Remove leading/trailing silence (>keep_silence_ms) like upstream."""
    a = np.asarray(samples, dtype=np.float32)
    if a.size == 0:
        return a
    pcm = np.clip(a * 32768.0, -32768.0, 32767.0).astype(np.int16)

    start_ms = _detect_leading_silence_ms(pcm, sr, thresh_db)
    keep_ms = start_ms - keep_silence_ms
    if keep_ms < 0:
        keep_ms = 0
    pcm = _pydub_slice_ms(pcm, keep_ms, None, sr)

    rev = pcm[::-1].copy()
    end_ms = _detect_leading_silence_ms(rev, sr, thresh_db)
    keep_ms = end_ms - keep_silence_ms
    if keep_ms < 0:
        keep_ms = 0
    rev = _pydub_slice_ms(rev, keep_ms, None, sr)
    pcm = rev[::-1].copy()

    return pcm.astype(np.float32) / 32768.0


def _scalar_str(npz, key):
    if key not in npz.files:
        return ""
    value = npz[key]
    return str(value.item()) if hasattr(value, "item") else str(value)


class ZipVoiceRuntime(object):
    """Single-utterance generator over injected ORT sessions + tokenizer."""

    def __init__(
        self,
        te_sess,
        fm_sess,
        vocos_sess,
        tokenizer,
        release_dir,
        num_step=8,
        guidance_scale=1.0,
        t_shift=0.5,
        speed=1.0,
        feat_scale=0.1,
        target_rms=0.1,
        seed=666,
        max_chunk_sec=25.0,
    ):
        self.te_sess = te_sess
        self.fm_sess = fm_sess
        self.vocos_sess = vocos_sess
        self.tokenizer = tokenizer
        self.release_dir = Path(release_dir).resolve()
        self.num_step = int(num_step)
        self.guidance_scale = float(guidance_scale)
        self.t_shift = float(t_shift)
        self.speed = float(speed)
        self.feat_scale = float(feat_scale)
        self.target_rms = float(target_rms)
        self.seed = int(seed)
        self.max_chunk_sec = float(max_chunk_sec)
        self.sampling_rate = SAMPLING_RATE

        timesteps = np.linspace(0.0, 1.0, self.num_step + 1).astype(np.float32)
        timesteps = (
            self.t_shift * timesteps / (1.0 + (self.t_shift - 1.0) * timesteps)
        ).astype(np.float32)
        self.timesteps = timesteps
        self.guidance_arr = np.array([self.guidance_scale], dtype=np.float32)
        self._voicepack_cache = {}

    # -- voicepack ---------------------------------------------------------

    def voicepack_path(self, stem):
        return self.release_dir / VOICEPACKS_SUBDIR / (str(stem) + ".npz")

    def load_voicepack(self, stem):
        cached = self._voicepack_cache.get(stem)
        if cached is not None:
            return cached
        path = self.voicepack_path(stem)
        if not path.is_file():
            raise FileNotFoundError("ZipVoice voicepack not found: {}".format(path))
        with np.load(str(path), allow_pickle=False) as npz:
            pack = {
                "path": str(path),
                "stem": str(stem),
                "prompt_features": np.ascontiguousarray(
                    npz["prompt_features"], dtype=np.float32
                ),
                "prompt_features_len": int(npz["prompt_features_len"]),
                "prompt_duration": float(npz["prompt_duration"]),
                "prompt_rms": float(npz["prompt_rms"]),
                "prompt_text": _scalar_str(npz, "prompt_text"),
                "speaker": _scalar_str(npz, "speaker"),
                "language": _scalar_str(npz, "language"),
            }
        self._voicepack_cache[stem] = pack
        return pack

    # -- generation --------------------------------------------------------

    def generate(
        self,
        text,
        prompt_text,
        stem,
        speed=None,
        seed=None,
    ):
        """Synthesize one utterance; returns (wav_float32_1d, metrics dict)."""
        t_call_start = time.perf_counter()
        pack = self.load_voicepack(stem)
        pack_s = time.perf_counter() - t_call_start
        if prompt_text is None:
            prompt_text = pack["prompt_text"]
        effective_speed = self.speed if speed is None else float(speed)
        if effective_speed <= 0:
            raise ValueError(
                "speed must be positive, got {}".format(effective_speed)
            )
        speed_arr = np.array([effective_speed], dtype=np.float32)
        prompt_features = pack["prompt_features"]  # (1, Tp, 100)
        prompt_features_len = pack["prompt_features_len"]
        prompt_duration = pack["prompt_duration"]
        prompt_rms = pack["prompt_rms"]
        if prompt_features.ndim != 3 or prompt_features.shape[0] != 1:
            raise ValueError(
                "bad prompt_features shape: {}".format(prompt_features.shape)
            )
        if prompt_features.shape[1] != prompt_features_len:
            raise ValueError(
                "prompt_features T={} != prompt_features_len={}".format(
                    prompt_features.shape[1], prompt_features_len
                )
            )

        # --- tokenize + chunk (mirrors generate_sentence) ---
        t0 = time.perf_counter()
        text_p = add_punctuation(text)
        prompt_p = add_punctuation(prompt_text)
        text_trace = {}
        tokenize_with_trace = getattr(self.tokenizer, "tokenize_with_trace", None)
        if callable(tokenize_with_trace):
            tokens_str, text_trace = tokenize_with_trace(text_p)
        else:
            tokens_str = self.tokenizer.texts_to_tokens([text_p])[0]
        prompt_tokens_str = self.tokenizer.texts_to_tokens([prompt_p])[0]
        if not prompt_tokens_str:
            raise ValueError(
                "empty prompt tokenization for {} chars".format(len(prompt_text))
            )
        if not tokens_str:
            raise ValueError(
                "empty text tokenization for {} chars".format(len(text))
            )

        token_duration = prompt_duration / (
            len(prompt_tokens_str) * effective_speed
        )
        max_tokens_raw = int((self.max_chunk_sec - prompt_duration) / token_duration)
        max_tokens = max_tokens_raw
        max_tokens_clamped = False
        if max_tokens < 1:
            max_tokens = 1
            max_tokens_clamped = True
        chunked_tokens_str = chunk_tokens_punctuation(tokens_str, max_tokens=max_tokens)
        chunked_ids = self.tokenizer.tokens_to_token_ids(chunked_tokens_str)
        log.info(
            "[zipvoice] text frontend: lang=%s raw_chars=%d tn_chars=%d "
            "g2p_tokens=%d chunks=%s",
            text_trace.get("lang", "?"),
            len(str(text_trace.get("raw", text) or "")),
            len(str(text_trace.get("tn", "") or "")),
            len(tokens_str),
            [len(ids) for ids in chunked_ids],
        )
        prompt_ids = self.tokenizer.tokens_to_token_ids([prompt_tokens_str])[0]
        if not prompt_ids:
            raise ValueError(
                "prompt tokens empty after id mapping for {} chars".format(
                    len(prompt_text))
            )
        tokenize_s = time.perf_counter() - t0

        seed_used = self.seed if seed is None else int(seed)
        seed_used = seed_used % (2 ** 31 - 1)
        rng = np.random.RandomState(seed_used)

        prompt_tokens_arr = np.asarray([prompt_ids], dtype=np.int64)
        pfl_arr = np.array([prompt_features_len], dtype=np.int64)
        g_arr = self.guidance_arr
        timesteps = self.timesteps
        num_step = self.num_step
        Tp = prompt_features_len
        feat_scale_f32 = np.float32(self.feat_scale)

        te_s = 0.0
        fm_s = 0.0
        vocos_s = 0.0
        chunk_wavs = []
        chunk_metrics = []
        first_chunk_latency_s = None

        for chunk_index, ids in enumerate(chunked_ids):
            if not ids:
                continue
            tokens_arr = np.asarray([ids], dtype=np.int64)
            t0 = time.perf_counter()
            text_condition = self.te_sess.run(
                ["text_condition"],
                {
                    "tokens": tokens_arr,
                    "prompt_tokens": prompt_tokens_arr,
                    "prompt_features_len": pfl_arr,
                    "speed": speed_arr,
                },
            )[0]
            te_chunk_s = time.perf_counter() - t0
            te_s += te_chunk_s

            T = int(text_condition.shape[1])
            if T <= Tp:
                raise RuntimeError(
                    "text_encoder produced T={} <= prompt frames {}".format(T, Tp)
                )
            speech_condition = np.zeros((1, T, 100), dtype=np.float32)
            speech_condition[0, :Tp, :] = prompt_features[0, :Tp, :]

            x = rng.randn(1, T, 100).astype(np.float32)
            t0 = time.perf_counter()
            for step in range(num_step):
                t_arr = np.array([timesteps[step]], dtype=np.float32)
                v = self.fm_sess.run(
                    ["v"],
                    {
                        "t": t_arr,
                        "x": x,
                        "text_condition": text_condition,
                        "speech_condition": speech_condition,
                        "guidance_scale": g_arr,
                    },
                )[0]
                dt = np.float32(timesteps[step + 1] - timesteps[step])
                x = (x + v * dt).astype(np.float32)
            fm_chunk_s = time.perf_counter() - t0
            fm_s += fm_chunk_s

            # Drop the prompt frames, scale back and transpose to mel (1,100,T)
            pred_features = x[:, Tp:, :]
            gen_frames = int(pred_features.shape[1])
            mel = np.ascontiguousarray(pred_features.transpose(0, 2, 1))
            mel = (mel / feat_scale_f32).astype(np.float32)

            t0 = time.perf_counter()
            wav = self.vocos_sess.run(["wav"], {"mel": mel})[0]  # (1, L)
            wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
            if prompt_rms < self.target_rms:
                wav = (wav * np.float32(prompt_rms / self.target_rms)).astype(
                    np.float32
                )
            vocos_chunk_s = time.perf_counter() - t0
            vocos_s += vocos_chunk_s

            chunk_wav = wav.reshape(-1)
            chunk_wavs.append(chunk_wav)
            chunk_metrics.append(
                {
                    "chunk_index": chunk_index,
                    "n_text_tokens": len(ids),
                    "num_frames_total": T,
                    "num_frames_gen": gen_frames,
                    "wav_samples": int(chunk_wav.shape[0]),
                    "text_encoder_s": round(te_chunk_s, 6),
                    "fm_decoder_s": round(fm_chunk_s, 6),
                    "fm_decoder_per_step_ms": round(
                        1000.0 * fm_chunk_s / max(1, num_step), 3
                    ),
                    "vocos_s": round(vocos_chunk_s, 6),
                }
            )
            if first_chunk_latency_s is None:
                first_chunk_latency_s = time.perf_counter() - t_call_start

        if not chunk_wavs:
            raise RuntimeError(
                "no audio chunks generated for {} chars".format(len(text))
            )

        t0 = time.perf_counter()
        if len(chunk_wavs) == 1:
            merged = chunk_wavs[0]
        else:
            merged = cross_fade_concat(
                chunk_wavs, fade_duration=0.1, sample_rate=self.sampling_rate
            )
        final_wav = trim_edge_silence(merged, sr=self.sampling_rate)
        post_s = time.perf_counter() - t0

        total_s = time.perf_counter() - t_call_start
        wav_seconds = float(final_wav.shape[0]) / self.sampling_rate
        rtf = total_s / wav_seconds if wav_seconds > 0 else float("inf")
        infer_s = te_s + fm_s + vocos_s
        rtf_infer = infer_s / wav_seconds if wav_seconds > 0 else float("inf")
        wav_rms = float(np.sqrt(np.mean(final_wav.astype(np.float64) ** 2)))
        wav_peak = float(np.max(np.abs(final_wav))) if final_wav.size else 0.0

        metrics = {
            "sampling_rate": self.sampling_rate,
            "wav_samples": int(final_wav.shape[0]),
            "wav_seconds": wav_seconds,
            "total_s": total_s,
            "rtf": rtf,
            "infer_s": infer_s,
            "rtf_infer": rtf_infer,
            "first_chunk_latency_s": first_chunk_latency_s,
            "stages_s": {
                "voicepack_load": round(pack_s, 6),
                "tokenize": round(tokenize_s, 6),
                "text_encoder": round(te_s, 6),
                "fm_decoder": round(fm_s, 6),
                "vocos": round(vocos_s, 6),
                "post": round(post_s, 6),
            },
            "num_step": num_step,
            "guidance_scale": self.guidance_scale,
            "t_shift": self.t_shift,
            "speed": effective_speed,
            "feat_scale": self.feat_scale,
            "target_rms": self.target_rms,
            "seed": seed_used,
            "max_chunk_sec": self.max_chunk_sec,
            "max_tokens": max_tokens,
            "max_tokens_raw": max_tokens_raw,
            "max_tokens_clamped": max_tokens_clamped,
            "n_prompt_tokens": len(prompt_tokens_str),
            "n_text_tokens": len(tokens_str),
            "n_chunks": len(chunk_metrics),
            "chunks": chunk_metrics,
            "voicepack": {
                "stem": pack["stem"],
                "path": pack["path"],
                "prompt_features_len": prompt_features_len,
                "prompt_duration": prompt_duration,
                "prompt_rms": prompt_rms,
                "speaker": pack["speaker"],
                "language": pack["language"],
                "prompt_text_matches": pack["prompt_text"].strip()
                == prompt_text.strip(),
            },
            "wav_rms": wav_rms,
            "wav_peak": wav_peak,
        }
        return final_wav.astype(np.float32), metrics

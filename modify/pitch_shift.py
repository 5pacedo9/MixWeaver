from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional, Literal, Tuple

import numpy as np
import soundfile as sf
import pyrubberband as pyrb


ChannelMode = Literal["preserve", "mono"]  # preserve: keep stereo; mono: fold down to mono
PeakNormMode = Literal["none", "peak"]     # Whether to peak-normalize to target_peak


@dataclass
class TimeStretchConfig:
    # --- Required / core ---
    src_bpm: float
    tgt_bpm: float

    # --- Audio I/O ---
    channel_mode: ChannelMode = "preserve"
    dtype: str = "float32"

    # --- RubberBand options ---
    # Keep a generic extra-options slot here; use it if pyrubberband supports it, ignore it otherwise.
    rb_extra_options: Optional[dict] = None

    # --- Output control ---
    peak_norm: PeakNormMode = "peak"
    target_peak: float = 0.98
    prevent_clipping: bool = True
    out_format_subtype: Optional[str] = None  # e.g. "PCM_16", "PCM_24"; None = library default output

    # --- Optional extra pitch shift (in semitones) ---
    pitch_shift_semitones: float = 0.0

    # --- Optional output-length alignment ---
    trim_to_input_scaled: bool = False


def _to_shape_for_sf(y: np.ndarray) -> np.ndarray:
    """soundfile write expects (n,) or (n, ch). We use (n, ch) for stereo."""
    if y.ndim == 1:
        return y
    # If (ch, n) -> (n, ch)
    if y.shape[0] < y.shape[1]:
        return y.T
    return y


def _read_audio(path: str, channel_mode: ChannelMode, dtype: str) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(path, dtype=dtype, always_2d=(channel_mode == "preserve"))
    # y is (n, ch) if always_2d True
    if channel_mode == "mono" and y.ndim == 2:
        y = np.mean(y, axis=1)  # (n,)
    return y, sr


def _peak_normalize(y: np.ndarray, target_peak: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 0:
        return y
    return y * (target_peak / peak)


def _prevent_clipping(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        return y / peak
    return y


def _expected_len_after_rate(n_samples: int, rate: float) -> int:
    # rate > 1 speeds up playback, so the output becomes shorter
    return int(round(n_samples / rate))


def _pad_or_trim(y: np.ndarray, target_len: int) -> np.ndarray:
    if y.ndim == 1:
        n = y.shape[0]
        if n == target_len:
            return y
        if n > target_len:
            return y[:target_len]
        return np.pad(y, (0, target_len - n), mode="constant")
    else:
        n = y.shape[0]  # (n, ch)
        if n == target_len:
            return y
        if n > target_len:
            return y[:target_len, :]
        return np.pad(y, ((0, target_len - n), (0, 0)), mode="constant")


def _rubberband_time_stretch(y: np.ndarray, sr: int, rate: float, extra: Optional[dict]) -> np.ndarray:
    """
    pyrubberband.time_stretch:
      - rate > 1.0 => speed up (shorter)
      - rate < 1.0 => slow down (longer)
    """
    extra = extra or {}
    try:
        return pyrb.time_stretch(y, sr, rate, **extra)
    except TypeError:
        return pyrb.time_stretch(y, sr, rate)


def _rubberband_pitch_shift(y: np.ndarray, sr: int, n_steps: float, extra: Optional[dict]) -> np.ndarray:
    extra = extra or {}
    try:
        return pyrb.pitch_shift(y, sr, n_steps, **extra)
    except TypeError:
        return pyrb.pitch_shift(y, sr, n_steps)


def bpm_time_stretch_file(
    in_path: str,
    out_path: str,
    src_bpm: float,
    tgt_bpm: float,
    *,
    pitch_shift_semitones: float = 0.0,
    channel_mode: ChannelMode = "preserve",
    rb_extra_options: Optional[dict] = None,
    peak_norm: PeakNormMode = "peak",
    target_peak: float = 0.98,
    prevent_clipping: bool = True,
    trim_to_input_scaled: bool = False,
    out_format_subtype: Optional[str] = None,
) -> dict:
    """
    Input file + original BPM + target BPM:
      - Always do time-stretch with pitch preserved first (RubberBand time-stretch)
      - If pitch_shift_semitones != 0, apply pitch shift afterward (RubberBand pitch-shift)

    Returns a dict with rate, sr, input/output lengths, etc. so beatgrid updates can use t_new = t_old / rate
    """
    if src_bpm <= 0 or tgt_bpm <= 0:
        raise ValueError("src_bpm and tgt_bpm must be > 0")

    cfg = TimeStretchConfig(
        src_bpm=src_bpm,
        tgt_bpm=tgt_bpm,
        channel_mode=channel_mode,
        rb_extra_options=rb_extra_options,
        peak_norm=peak_norm,
        target_peak=target_peak,
        prevent_clipping=prevent_clipping,
        out_format_subtype=out_format_subtype,
        pitch_shift_semitones=pitch_shift_semitones,
        trim_to_input_scaled=trim_to_input_scaled,
    )

    y, sr = _read_audio(in_path, cfg.channel_mode, cfg.dtype)
    y = np.asarray(y)

    rate = cfg.tgt_bpm / cfg.src_bpm  # >1 speeds up, <1 slows down
    in_len = y.shape[0]
    expected_len = _expected_len_after_rate(in_len, rate)

    # 1) Time-stretch while preserving pitch
    y_out = _rubberband_time_stretch(y, sr, rate, cfg.rb_extra_options)

    # 2) Optional pitch shift
    if abs(cfg.pitch_shift_semitones) > 1e-6:
        y_out = _rubberband_pitch_shift(y_out, sr, cfg.pitch_shift_semitones, cfg.rb_extra_options)

    # 3) Optional strict alignment to the theoretical output length for downstream grid/stitching constraints
    if cfg.trim_to_input_scaled:
        y_out = _pad_or_trim(y_out, expected_len)

    # 4) Prevent clipping / normalize
    if cfg.prevent_clipping:
        y_out = _prevent_clipping(y_out)

    if cfg.peak_norm == "peak":
        y_out = _peak_normalize(y_out, cfg.target_peak)

    # 5) Write the file
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    y_write = _to_shape_for_sf(y_out)
    sf.write(out_path, y_write, sr, subtype=cfg.out_format_subtype)

    return {
        "in_path": in_path,
        "out_path": out_path,
        "sr": sr,
        "src_bpm": float(src_bpm),
        "tgt_bpm": float(tgt_bpm),
        "rate": float(rate),
        "pitch_shift_semitones": float(pitch_shift_semitones),
        "input_samples": int(in_len),
        "expected_output_samples": int(expected_len),
        "actual_output_samples": int(y_write.shape[0] if y_write.ndim > 1 else len(y_write)),
        "grid_time_transform": "t_new = t_old / rate",
        "processing": "time_stretch_then_pitch_shift" if abs(pitch_shift_semitones) > 1e-6 else "time_stretch_only",
    }

if __name__ == "__main__":
    sample_input_path = "<DJ_ROOT>/Genre/Track.mp3"
    sample_output_path = "./result.mp3"
    if sample_input_path.startswith("<"):
        raise SystemExit("Update sample_input_path before running this example.")

    info = bpm_time_stretch_file(
        in_path=sample_input_path,
        out_path=sample_output_path,
        src_bpm=135.2,
        tgt_bpm=120,
        pitch_shift_semitones=1,
        channel_mode="preserve",
        peak_norm="peak",
        target_peak=0.98,
    )
    print(info)

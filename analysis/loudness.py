from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import soundfile as sf
import pyloudnorm as pyln


@dataclass
class LoudnessInfo:
    integrated_lufs: float
    peak_dbfs: float
    sr: int
    duration_sec: float


def measure_loudness(
    audio_path: str,
    *,
    block_size: float = 0.400,   # EBU commonly uses 400 ms
    dtype: str = "float32",
) -> LoudnessInfo:
    """
    Measure file loudness: Integrated LUFS + sample peak (dBFS).
    Note: peak_dbfs is sample peak, not true peak, which is stricter in production settings.
    """
    y, sr = sf.read(audio_path, dtype=dtype, always_2d=True)  # (n, ch)
    if y.size == 0:
        return LoudnessInfo(integrated_lufs=float("-inf"), peak_dbfs=float("-inf"), sr=sr, duration_sec=0.0)

    # pyloudnorm expects shape (n,) or (n, ch)
    meter = pyln.Meter(sr, block_size=block_size)
    lufs = float(meter.integrated_loudness(y))

    peak = float(np.max(np.abs(y)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))

    return LoudnessInfo(
        integrated_lufs=lufs,
        peak_dbfs=peak_dbfs,
        sr=sr,
        duration_sec=float(len(y) / sr),
    )


def compute_gain_db_to_match(
    lufs_a: float,
    lufs_b: float,
    *,
    max_up_db: float = 6.0,     # Avoid boosting quiet tracks too much and adding noise/distortion
    max_down_db: float = 24.0,  # Allow larger downward attenuation
) -> float:
    """
    Compute how many dB to add to match track A's loudness to track B.
    Approximation: gain_db = lufs_b - lufs_a
    The result is clipped to avoid extreme values.
    """
    if not np.isfinite(lufs_a) or not np.isfinite(lufs_b):
        raise ValueError(f"Invalid LUFS: lufs_a={lufs_a}, lufs_b={lufs_b}")

    gain_db = lufs_b - lufs_a
    gain_db = float(np.clip(gain_db, -max_down_db, max_up_db))
    return gain_db

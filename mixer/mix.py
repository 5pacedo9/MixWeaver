from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import List, Literal, Tuple, Dict, Any
import numpy as np
try:
    from scipy.signal import resample_poly
except ImportError:  # pragma: no cover - fallback when scipy is unavailable
    resample_poly = None


CurveKind = Literal["constant_db", "linear_db", "cosine_db", "points_db"]


@dataclass
class GainCurve:
    """
    Define a gain curve inside the segment (0..duration_sec), using dB by default.
    You can specify it via kind + parameters, or directly with points_db.
    """
    kind: CurveKind = "constant_db"

    # for constant_db
    db: float = 0.0

    # for linear_db / cosine_db
    db_start: float = 0.0
    db_end: float = 0.0

    # for points_db (piecewise linear)
    points_db: List[Tuple[float, float]] = field(default_factory=list)  # [(t_sec, db), ...]

    # safety
    db_floor: float = -120.0  # Treat anything below this as silence to avoid 10**(db/20) underflow


@dataclass
class TrackSpec:
    path: str
    start_sec: float # Start time relative to the final mix
    end_sec: float # End time relative to the final mix
    curve: GainCurve # Time/gain automation relative to the cropped audio; outside the range, reuse boundary values
    # For example, if a source file is cropped from 20-80, a gain change at source time 50 becomes 30 here
    source_offset_sec: float = 0.0 # Start offset in the source file in seconds, i.e. the crop start


def _db_to_lin(db: np.ndarray) -> np.ndarray:
    return np.power(10.0, db / 20.0, dtype=np.float32)


def _resample_audio(
    *,
    audio: np.ndarray,
    source_sample_rate: int,
    target_sample_rate: int,
) -> np.ndarray:
    if int(source_sample_rate) == int(target_sample_rate):
        return np.asarray(audio, dtype=np.float32)

    if resample_poly is not None:
        divisor = gcd(int(source_sample_rate), int(target_sample_rate))
        up = int(target_sample_rate // divisor)
        down = int(source_sample_rate // divisor)
        return np.asarray(
            resample_poly(audio, up=up, down=down, axis=0),
            dtype=np.float32,
        )

    source_num_samples = int(audio.shape[0])
    target_num_samples = int(round(source_num_samples * float(target_sample_rate) / float(source_sample_rate)))
    source_axis = np.linspace(0.0, 1.0, source_num_samples, endpoint=False, dtype=np.float64)
    target_axis = np.linspace(0.0, 1.0, target_num_samples, endpoint=False, dtype=np.float64)
    channels: list[np.ndarray] = []
    for channel_index in range(int(audio.shape[1])):
        channels.append(
            np.interp(
                target_axis,
                source_axis,
                audio[:, channel_index].astype(np.float64),
            ).astype(np.float32)
        )
    return np.stack(channels, axis=1)


def _make_gain_envelope_db(duration_sec: float, sr: int, curve: GainCurve) -> np.ndarray:
    """
    Return a dB envelope of shape (n,), later converted to linear gain for mixing.
    """
    n = int(round(duration_sec * sr))
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)

    t = np.arange(n, dtype=np.float32) / sr  # 0..duration

    if curve.kind == "constant_db":
        db = np.full(n, curve.db, dtype=np.float32)

    elif curve.kind == "linear_db":
        db = np.linspace(curve.db_start, curve.db_end, n, dtype=np.float32)

    elif curve.kind == "cosine_db":
        # Smooth 0..1 with a cosine easing.
        # Swap in a sqrt curve later if you need a strict equal-power crossfade in the linear domain.
        x = np.linspace(0.0, 1.0, n, dtype=np.float32)
        s = 0.5 - 0.5 * np.cos(np.pi * x)  # smoothstep-ish
        db = curve.db_start + (curve.db_end - curve.db_start) * s

    elif curve.kind == "points_db":
        if not curve.points_db or len(curve.points_db) < 1:
            raise ValueError("points_db curve requires non-empty points_db")

        pts = sorted(curve.points_db, key=lambda x: x[0])
        # clamp endpoints to [0, duration]
        xs = np.array([max(0.0, min(duration_sec, p[0])) for p in pts], dtype=np.float32)
        ys = np.array([p[1] for p in pts], dtype=np.float32)

        # If 0 or duration is not covered, add endpoints while keeping boundary values
        if xs[0] > 0.0:
            xs = np.insert(xs, 0, 0.0)
            ys = np.insert(ys, 0, ys[0])
        if xs[-1] < duration_sec:
            xs = np.append(xs, duration_sec)
            ys = np.append(ys, ys[-1])

        db = np.interp(t, xs, ys).astype(np.float32)

    else:
        raise ValueError(f"Unknown curve kind: {curve.kind}")

    # floor
    db = np.maximum(db, np.float32(curve.db_floor))
    return db


def _read_audio_segment(path: str, sr: int, duration_sec: float, source_offset_sec: float = 0.0) -> np.ndarray:
    """
    Read duration_sec from source_offset_sec in the source file and return (n, ch) float32.
    The file sample rate must equal sr; resampling is intentionally not handled here.
    """
    if source_offset_sec < 0:
        raise ValueError(f"source_offset_sec must be >= 0, got {source_offset_sec}")

    import soundfile as sf

    with sf.SoundFile(path) as f:
        file_sr = int(f.samplerate)
        src_start = int(round(source_offset_sec * file_sr))
        if src_start >= len(f):
            return np.zeros((0, f.channels), dtype=np.float32)
        f.seek(src_start)
        n = int(round(duration_sec * file_sr))
        y = f.read(frames=n, dtype="float32", always_2d=True)  # (n, ch) or shorter if file ends
    if file_sr != int(sr):
        y = _resample_audio(
            audio=y,
            source_sample_rate=file_sr,
            target_sample_rate=int(sr),
        )
    return y


def render_numpy_mix(
    tracks: List[TrackSpec],
    out_path: str,
    *,
    sr: int = 44100,
    channels: int = 2,
    normalize_peak: bool = True,
    target_peak: float = 0.98,
    prevent_clipping: bool = True,
) -> Dict[str, Any]:
    """
    Offline-render wav/flac from path + (start, end) + gain curve on the mix timeline.

    Supports TrackSpec.source_offset_sec so playback can begin mid-file.
    """
    if not tracks:
        raise ValueError("tracks is empty")

    import soundfile as sf

    # 1) Compute output length
    mix_end = max(t.end_sec for t in tracks)
    if mix_end <= 0:
        raise ValueError("mix_end_sec <= 0")

    mix_len = int(round(mix_end * sr))
    mix = np.zeros((mix_len, channels), dtype=np.float32)

    # 2) Render and sum tracks one by one
    for tr in tracks:
        if tr.end_sec <= tr.start_sec:
            continue

        seg_dur = tr.end_sec - tr.start_sec
        start = int(round(tr.start_sec * sr))
        end = int(round(tr.end_sec * sr))
        end = min(end, mix_len)
        n = end - start
        if n <= 0:
            continue

        # Read the stem segment from source_offset_sec for seg_dur; short files return fewer samples
        y = _read_audio_segment(
            tr.path,
            sr,
            seg_dur,
            source_offset_sec=tr.source_offset_sec,
        )  # (n_read, ch_in)
        if y.shape[0] == 0:
            continue

        # Trim to the required n; if the file is shorter, mix only what was read
        n_use = min(n, y.shape[0])
        y = y[:n_use, :]

        # Channel handling: duplicate mono to stereo; reject other mismatches to keep behavior simple
        if y.shape[1] == 1 and channels == 2:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] != channels:
            raise ValueError(f"Channel mismatch for {tr.path}: {y.shape[1]} != {channels}. "
                             f"Please convert all stems to {channels} channels first.")

        # gain envelope (dB -> linear)
        env_db = _make_gain_envelope_db(seg_dur, sr, tr.curve)  # (n_env,)
        env_db = env_db[:n_use]
        env_lin = _db_to_lin(env_db)[:, None]  # (n,1)

        # apply + mix
        mix[start:start + n_use, :] += y * env_lin

    # 3) Prevent clipping / normalize
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if prevent_clipping and peak > 1.0:
        mix = mix / peak

    if normalize_peak:
        peak2 = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak2 > 0:
            mix = mix * (target_peak / peak2)

    sf.write(out_path, mix, sr)

    return {
        "out_path": out_path,
        "sr": sr,
        "channels": channels,
        "duration_sec": mix_len / sr,
        "peak": float(np.max(np.abs(mix))) if mix.size else 0.0,
        "tracks": len(tracks),
    }


# tracks = [
#     # A drums: play from 0s to 40s, then fade out over the last 16s
#     TrackSpec(
#         path="<DJ_ROOT>/Genre/Track A.mp3",
#         start_sec=0.0,
#         end_sec=40.0,
#         curve=GainCurve(kind="points_db", points_db=[
#             (0.0, 0.0),
#             (24.0, 0.0),
#             (40.0, -30.0),
#         ])
#     ),
#
#     # B drums: play from 24s to 56s, then fade in over the first 16s
#     TrackSpec(
#         path="<DJ_ROOT>/Genre/Track B.mp3",
#         start_sec=24.0,
#         end_sec=56.0,
#         curve=GainCurve(kind="points_db", points_db=[
#             (0.0, -10.0),
#             (16.0, 0.0),
#             (32.0, 0.0),
#         ])
#     ),
# ]
#
# info = render_numpy_mix(tracks, "mix_out.mp3", sr=44100, channels=2)
# print(info)

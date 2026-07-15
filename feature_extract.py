import numpy as np
import soundfile as sf
from typing import Any

from trackInfo import Track


def compute_vocal_feature(
    vocal: np.ndarray,
    sr: int,
    beats: np.ndarray,              # shape [N, 2] => [time_sec, beat_type]
    mix_start_time: float,
    mix_end_time: float,
    hop_per_beat: int = 4,
    active_threshold_db: float = -45.0,
    min_active_duration_sec: float = 3,   # Added: filter short active segments
    return_raw_active: bool = False,        # Optional: return the pre-filter active mask for debugging
):
    """
    Beat-synchronous vocal features within the mix window, with min-duration de-spiking.
    Outputs:
      - vocal_rms_db: [T]
      - vocal_active: [T] (after min_duration filtering)
      - time_sec: [T]
      - is_downbeat: [T]
      - (optional) vocal_active_raw: [T] (before filtering)
    """

    if beats.ndim != 2 or beats.shape[1] != 2:
        raise ValueError("beats must have shape [N_beats, 2] where [:,0]=time_sec, [:,1]=beat_type")

    beats_sec = beats[:, 0].astype(np.float64)
    beat_type = beats[:, 1].astype(np.int32)

    # ---- mono ----
    if vocal.ndim == 2:
        vocal = vocal.mean(axis=1)
    vocal = vocal.astype(np.float32)

    # ---- select beats inside mix window ----
    mask = (beats_sec >= mix_start_time) & (beats_sec <= mix_end_time)
    beats_segment = beats_sec[mask]
    beat_type_segment = beat_type[mask]

    if len(beats_segment) < 2:
        raise ValueError("Not enough beats inside [mix_start_time, mix_end_time].")

    # ---- build beat-synchronous time grid ----
    times = []
    downbeat_flag = []
    hop = int(hop_per_beat)

    for i in range(len(beats_segment) - 1):
        t0, t1 = beats_segment[i], beats_segment[i + 1]

        for k in range(hop):
            alpha = k / float(hop)
            t = t0 * (1 - alpha) + t1 * alpha
            times.append(t)

            # downbeat only at beat start (k==0) and beat_type==1
            downbeat_flag.append(1.0 if (k == 0 and beat_type_segment[i] == 1) else 0.0)

    time_sec = np.array(times, dtype=np.float32)
    is_downbeat = np.array(downbeat_flag, dtype=np.float32)

    # ---- crop waveform to mix window ----
    start_sample = max(0, int(round(mix_start_time * sr)))
    end_sample = min(len(vocal), int(round(mix_end_time * sr)))
    vocal_segment = vocal[start_sample:end_sample]
    segment_offset = float(mix_start_time)

    # ---- compute RMS(dB) around each grid time ----
    window_size = max(1, int(round(0.2 * sr)))  # 200ms
    half = window_size // 2
    floor_db = -80.0

    rms_db = np.empty((len(time_sec),), dtype=np.float32)

    for i, t in enumerate(time_sec):
        rel_t = float(t) - segment_offset
        center = int(round(rel_t * sr))

        lo = max(0, center - half)
        hi = min(len(vocal_segment), center + half)

        if hi <= lo + 1:
            rms_db[i] = floor_db
            continue

        seg = vocal_segment[lo:hi]
        rms = np.sqrt(np.mean(seg * seg, dtype=np.float64) + 1e-12)
        db = 20.0 * np.log10(rms + 1e-12)
        rms_db[i] = max(db, floor_db)

    # ---- raw vocal_active ----
    vocal_active_raw = (rms_db >= float(active_threshold_db)).astype(np.float32)

    # ---- min_duration filtering (de-spike) ----
    vocal_active = vocal_active_raw.copy()
    if min_active_duration_sec is not None and min_active_duration_sec > 0:
        segments = []
        start_idx = None

        for i in range(len(vocal_active)):
            if vocal_active[i] == 1.0 and start_idx is None:
                start_idx = i
            elif vocal_active[i] == 0.0 and start_idx is not None:
                segments.append((start_idx, i - 1))
                start_idx = None

        if start_idx is not None:
            segments.append((start_idx, len(vocal_active) - 1))

        # Zero out segments shorter than min_active_duration_sec
        for s, e in segments:
            dur = float(time_sec[e] - time_sec[s])
            if dur < float(min_active_duration_sec):
                vocal_active[s:e+1] = 0.0

    out = {
        "vocal_rms_db": rms_db,
        "vocal_active": vocal_active,   # Already filtered
        "time_sec": time_sec,
        "is_downbeat": is_downbeat,
    }
    # Ignore many sub-second vocal fragments
    if return_raw_active:
        out["vocal_active_raw"] = vocal_active_raw

    return out

def _min_duration_filter_binary(
        x: np.ndarray, time_sec: np.ndarray, min_duration_sec: float
) -> np.ndarray:
    """
    Apply min-duration filtering to a binary sequence x by clearing
    contiguous runs of 1s whose duration is shorter than min_duration_sec.
    time_sec: float32, shape [T]
    """
    if min_duration_sec is None or min_duration_sec <= 0:
        return x

    y = x.copy()
    segments = []
    start_idx = None

    for i in range(len(y)):
        if y[i] == 1.0 and start_idx is None:
            start_idx = i
        elif y[i] == 0.0 and start_idx is not None:
            segments.append((start_idx, i - 1))
            start_idx = None

    if start_idx is not None:
        segments.append((start_idx, len(y) - 1))

    for s, e in segments:
        # The beat-synchronous grid is non-uniform, so use endpoint differences as a duration approximation
        dur = float(time_sec[e] - time_sec[s])
        if dur < float(min_duration_sec):
            y[s: e + 1] = 0.0

    return y

def compute_stem_feature(
        audio_path: str,
        sr: int,
        beats: np.ndarray,  # shape [N, 2] => [time_sec, beat_type]
        mix_start_time: float,  # Relative to the source track
        mix_end_time: float,  # Relative to the source track
        *,
        stem_name: str = "stem",
        hop_per_beat: int = 4,
        # RMS parameters
        rms_window_sec: float = 0.2,  # drums0.05-0.1, vocal0.15-0.25, bass0.25-0.4, other~0.2
        floor_db: float = -80.0,
        # Active parameters (optional)
        enable_active: bool = False,
        active_threshold_db: float = -45.0,
        min_active_duration_sec: float = 3.0,
        return_raw_active: bool = False,
) -> dict[str, np.ndarray]:
    """
    Generic beat-synchronous stem features within the mix window.

    Output fields (all prefixed with stem_name):
      - f"{stem_name}_rms_db": [T]
      - f"{stem_name}_active": [T] (only when enable_active=True)
      - f"{stem_name}_active_raw": [T] (only when enable_active=True and return_raw_active=True)
      - "time_sec": [T]
      - "is_downbeat": [T]
    """

    # ---- basic checks ----
    if sr <= 0:
        raise ValueError("sr must be positive")
    if mix_end_time <= mix_start_time:
        raise ValueError("mix_end_time must be > mix_start_time")
    if beats.ndim != 2 or beats.shape[1] != 2:
        raise ValueError("beats must have shape [N_beats, 2] where [:,0]=time_sec, [:,1]=beat_type")

    audio, samplerate = sf.read(audio_path)


    beats_sec = beats[:, 0].astype(np.float64)
    beat_type = beats[:, 1].astype(np.int32)

    # ---- mono ----
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # ---- select beats inside mix window ----
    mask = (beats_sec >= mix_start_time) & (beats_sec <= mix_end_time)
    beats_segment = beats_sec[mask]
    beat_type_segment = beat_type[mask]

    if len(beats_segment) < 2:
        raise ValueError("Not enough beats inside [mix_start_time, mix_end_time].")

    # ---- build beat-synchronous time grid ----
    hop = int(hop_per_beat)
    if hop <= 0:
        raise ValueError("hop_per_beat must be positive")

    times = []
    downbeat_flag = []

    for i in range(len(beats_segment) - 1):
        t0, t1 = beats_segment[i], beats_segment[i + 1]
        # Safety guard: skip invalid beat times that are not strictly increasing
        if t1 <= t0:
            continue

        for k in range(hop):
            alpha = k / float(hop)
            t = t0 * (1 - alpha) + t1 * alpha
            times.append(t)
            downbeat_flag.append(1.0 if (k == 0 and beat_type_segment[i] == 1) else 0.0)

    if len(times) == 0:
        raise ValueError("Time grid is empty after processing beats (check beats ordering).")

    time_sec = np.array(times, dtype=np.float32)
    is_downbeat = np.array(downbeat_flag, dtype=np.float32)

    # ---- crop waveform to mix window ----
    start_sample = max(0, int(round(mix_start_time * sr)))
    end_sample = min(len(audio), int(round(mix_end_time * sr)))
    if end_sample <= start_sample + 1:
        raise ValueError("Audio segment is too short in [mix_start_time, mix_end_time].")

    audio_segment = audio[start_sample:end_sample]
    segment_offset = float(mix_start_time)

    # ---- compute RMS(dB) around each grid time ----
    window_size = max(1, int(round(float(rms_window_sec) * sr)))
    half = window_size // 2
    floor_db = float(floor_db)

    rms_db = np.empty((len(time_sec),), dtype=np.float32)

    for i, t in enumerate(time_sec):
        rel_t = float(t) - segment_offset
        center = int(round(rel_t * sr))

        lo = max(0, center - half)
        hi = min(len(audio_segment), center + half)

        if hi <= lo + 1:
            rms_db[i] = floor_db
            continue

        seg = audio_segment[lo:hi]
        rms = np.sqrt(np.mean(seg * seg, dtype=np.float64) + 1e-12)
        db = 20.0 * np.log10(rms + 1e-12)
        rms_db[i] = max(float(db), floor_db)

    out: dict[str, Any] = {
        f"{stem_name}_rms_db": rms_db,
        "time_sec": time_sec,
        "is_downbeat": is_downbeat,
    }

    # ---- optional active ----
    if enable_active:
        active_raw = (rms_db >= float(active_threshold_db)).astype(np.float32)
        active = _min_duration_filter_binary(
            active_raw,
            time_sec=time_sec,
            min_duration_sec=float(min_active_duration_sec) if min_active_duration_sec is not None else 0.0,
        )
        out[f"{stem_name}_active"] = active
        if return_raw_active:
            out[f"{stem_name}_active_raw"] = active_raw

    return out


if __name__ == "__main__":
    sample_track_path = "<DJ_ROOT>/EDM Progressive House/Track.mp3"
    sample_vocals_path = "<STEMS_ROOT>/EDM Progressive House/Track_mp3/vocals.wav"
    if sample_track_path.startswith("<") or sample_vocals_path.startswith("<"):
        raise SystemExit("Update sample_track_path and sample_vocals_path before running this example.")

    trackA = Track()
    trackA.load_core_analysis_from_audio(sample_track_path)

    vocal_feat = compute_stem_feature(
        sample_vocals_path,
        trackA.sample_rate,
        trackA.beats,
        0,
        trackA.length,
        stem_name="vocals",
        rms_window_sec=0.20,
        enable_active=True,
        active_threshold_db=-45.0,
        min_active_duration_sec=3.0,
        return_raw_active=True,
    )


    print(vocal_feat["vocals_rms_db"].shape)
    print(trackA.beats.shape)
    np.set_printoptions(threshold=np.inf)
    print(vocal_feat["time_sec"])  # Replace arr with your array variable name

    #
    # vocal_active = vocal_feat["vocals_active"]
    # time_sec = vocal_feat["time_sec"]
    #
    # # Find contiguous runs equal to 1
    # segments = []
    # start_idx = None
    #
    # for i in range(len(vocal_active)):
    #     if vocal_active[i] == 1 and start_idx is None:
    #         start_idx = i
    #     elif vocal_active[i] == 0 and start_idx is not None:
    #         segments.append((start_idx, i - 1))
    #         start_idx = None
    #
    # # Handle the case where the sequence still ends with 1
    # if start_idx is not None:
    #     segments.append((start_idx, len(vocal_active) - 1))
    #
    # # Print the results
    # if len(segments) == 0:
    #     print("\nNo vocal segments detected.")
    # else:
    #     print(f"\nDetected {len(segments)} vocal segments:\n")
    #     for idx, (start, end) in enumerate(segments):
    #         start_time = time_sec[start]
    #         end_time = time_sec[end]
    #         duration = end_time - start_time
    #
    #         print(f"Segment {idx + 1}:")
    #         print(f"  Start time: {start_time:.2f} sec")
    #         print(f"  End time:   {end_time:.2f} sec")
    #         print(f"  Duration:   {duration:.2f} sec\n")

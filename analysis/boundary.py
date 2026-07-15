# Copyright (C) 2026 MixWeaver authors
#
# Portions of the MIREX segment-output logic are adapted from the MSAF
# quickstart tutorial. MSAF is Copyright (c) 2016 Oriol Nieto and is
# distributed under the MIT License.
# See THIRD_PARTY_NOTICES.md for the upstream source and license notice.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import print_function
import os
import json
import shutil
import tempfile
import msaf
from pathlib import Path
import numpy as np
import soundfile as sf

from analysis.beats import _analysis_json_path_for_audio, determine_beats_and_tempo
from trackInfo import Track

DEFAULT_SHORT_SILENCE_SEC = 3
PROJECT_ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MSAF_OUTPUT_DIR = PROJECT_ROOT_DIR / "output" / "runs" / "_adhoc" / "analysis"


def _load_cached_inoutro_and_segments_payload(
    audio_path: str,
    *,
    analysis_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> dict | None:
    json_path = _analysis_json_path_for_audio(
        audio_path,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )
    if not json_path.exists():
        return None

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        return None

    required_fields = (
        "intro_start_idx",
        "intro_end_idx",
        "outro_start_idx",
        "outro_end_idx",
        "segments_idx",
    )
    if any(payload.get(field) is None for field in required_fields):
        return None

    return payload


def load_cached_inoutro_and_segments(track: Track) -> bool:
    if track.modified:
        return False

    payload = _load_cached_inoutro_and_segments_payload(
        track.file_path,
        analysis_root=getattr(track, "analysis_root", None),
        dj_root=getattr(track, "dj_root", None),
    )
    if payload is None:
        return False

    track.intro_startIdx = int(payload["intro_start_idx"])
    track.intro_endIdx = int(payload["intro_end_idx"])
    track.outro_startIdx = int(payload["outro_start_idx"])
    track.outro_endIdx = int(payload["outro_end_idx"])
    track.segments_idx = payload["segments_idx"]
    return True


def load_or_calculate_track_inoutro_and_segments(
    track: Track,
    msaf_output_dir: str | Path = DEFAULT_MSAF_OUTPUT_DIR,
    *,
    short_silence_sec: float = DEFAULT_SHORT_SILENCE_SEC,
) -> bool:
    if load_cached_inoutro_and_segments(track):
        return True

    calculate_track_inoutro_and_segments(
        track,
        msaf_output_dir=msaf_output_dir,
        short_silence_sec=short_silence_sec,
    )
    return False

def run_msaf(
    filepath,
    boundaries_id,
    labels_id,
    feature,
    output_dir: str | Path = DEFAULT_MSAF_OUTPUT_DIR,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_work_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{Path(filepath).stem}_msaf_",
            dir=str(out_dir),
        )
    )
    previous_cwd = Path.cwd()
    try:
        # MSAF writes temporary feature files into the current working directory.
        # Give each invocation its own work directory so concurrent runs do not
        # race on fixed temp filenames such as ".features_msaf_tmp.json".
        os.chdir(temp_work_dir)
        boundaries, labels = msaf.process(
            in_path=filepath,
            boundaries_id=boundaries_id,
            labels_id=labels_id,
            feature=feature,
            annot_beats=False,
        )
    finally:
        os.chdir(previous_cwd)

    shutil.rmtree(temp_work_dir, ignore_errors=True)
    # print('Estimated boundaries:', boundaries)

    # 4. Save segments using the MIREX format
    out_file = out_dir / f"{Path(filepath).stem}_segments.txt"
    print('Saving output to %s' % out_file)
    msaf.io.write_mirex(boundaries, labels, str(out_file))

    # TODO: delete this code after pipeline is fully built, we will make a copy of original file in a task dir
    # Delete the generated jams file to avoid Windows-side errors
    audio_file = Path(filepath)
    dataset_root = audio_file.parent.parent
    estimations_dir = dataset_root / "estimations"
    jams_file = estimations_dir / (audio_file.stem + ".jams")

    if jams_file.exists():
        print(f"Deleting existing jams file: {jams_file}")
        jams_file.unlink()

    return boundaries, labels


def list_files(directory):
    directory = Path(directory)
    return [p.name for p in directory.iterdir() if p.is_file()]



def merge_segments(boundaries, labels):
    """
    Merge only adjacent segments that share the same label.

    Args:
        boundaries: Boundary array of length N+1.
        labels: Label array of length N.

    Returns:
        new_boundaries: Boundary array after merging.
        new_labels: Label list after merging.
    """
    boundaries = np.asarray(boundaries, dtype=float)
    labels = np.asarray(labels, dtype=float)

    if len(boundaries) != len(labels) + 1:
        raise ValueError("boundaries length must be labels length + 1")

    new_boundaries = [boundaries[0]]
    new_labels = []

    current_label = labels[0]

    for i in range(1, len(labels)):
        if labels[i] != current_label:
            new_labels.append(current_label)
            new_boundaries.append(boundaries[i])
            current_label = labels[i]

    # Append the final segment
    new_labels.append(current_label)
    new_boundaries.append(boundaries[-1])

    return np.array(new_boundaries), new_labels



def infer_intro_outro_by_short_edges(
    merged_boundaries,
    merged_labels,
    *,
    short_silence_sec: float = 0.35,
    min_core_segments: int = 1,
):
    """
    Infer intro/outro only by stripping very short edge segments.
    - Ignore labels
    - Ignore RMS
    - Assume silence segments are usually very short (0.x sec) and only appear at the edges

    Returns:
      intro_idx/outro_idx (indices in merged_labels)
      intro_range/outro_range (seconds)
      leading_short_range/trailing_short_range (stripped ranges)
      core_range (remaining valid range after stripping)
    """
    b = np.asarray(merged_boundaries, dtype=float)
    y = np.asarray(merged_labels, dtype=float)

    if len(b) != len(y) + 1:
        raise ValueError("merged_boundaries length must be merged_labels length + 1")
    if len(y) == 0:
        return {
            "intro_idx": None, "outro_idx": None,
            "intro_range": None, "outro_range": None,
            "leading_short_range": None, "trailing_short_range": None,
            "core_range": None,
            "reason": "empty_segments",
        }

    dur = b[1:] - b[:-1]

    # Strip consecutive short segments at the start
    i0 = 0
    while i0 < len(dur) and dur[i0] <= short_silence_sec:
        i0 += 1

    # Strip consecutive short segments at the end
    i1 = len(dur) - 1
    while i1 >= 0 and dur[i1] <= short_silence_sec:
        i1 -= 1

    # No valid core segments remain after stripping
    if i0 > i1 or (i1 - i0 + 1) < min_core_segments:
        return {
            "intro_idx": None,
            "outro_idx": None,
            "intro_range": None,
            "outro_range": None,
            "leading_short_range": tuple((float(b[0]), float(b[i0]))) if i0 > 0 else None,
            "trailing_short_range": tuple((float(b[i1 + 1]), float(b[-1]))) if i1 < len(dur) - 1 else None,
            "core_range": None,
            "reason": "no_core_after_stripping",
        }

    intro_idx = i0
    outro_idx = i1

    return {
        "intro_idx": int(intro_idx),
        "outro_idx": int(outro_idx),
        "intro_label": float(y[intro_idx]),
        "outro_label": float(y[outro_idx]),
        "intro_range": tuple((float(b[intro_idx]), float(b[intro_idx + 1]))),
        "outro_range": tuple((float(b[outro_idx]), float(b[outro_idx + 1]))),
        "leading_short_range": tuple((float(b[0]), float(b[i0]))) if i0 > 0 else None,
        "trailing_short_range": tuple((float(b[i1 + 1]), float(b[-1]))) if i1 < len(dur) - 1 else None,
        "core_range": tuple((float(b[i0]), float(b[i1 + 1]))),
        "reason": "ok",
    }

def nearest_downbeat_index(time_sec: float, target_beats: np.ndarray, *, downbeat_value: float = 1.0) -> int:
    """
    Find the index in target_beats of the downbeat closest to time_sec.

    Args:
        time_sec: Query time in seconds.
        target_beats: np.ndarray of shape (N, 2); [:, 0] is time and [:, 1] is beat_type.
        downbeat_value: Marker value for a downbeat (default 1.0).

    Returns:
        idx: Row index in target_beats (int).
    """
    tb = np.asarray(target_beats)
    if tb.ndim != 2 or tb.shape[1] < 2:
        raise ValueError("target_beats must be a 2D array with at least 2 columns: [time, beat_type].")

    times = tb[:, 0].astype(float)
    types = tb[:, 1].astype(float)

    mask = (types == float(downbeat_value))
    if not np.any(mask):
        raise ValueError("No downbeats found in target_beats (no rows with beat_type == downbeat_value).")

    downbeat_indices = np.flatnonzero(mask)              # Indices in the original target_beats array
    downbeat_times = times[downbeat_indices]             # Corresponding downbeat times

    # Find the nearest downbeat via argmin |t - time_sec|
    j = int(np.argmin(np.abs(downbeat_times - float(time_sec))))
    return int(downbeat_indices[j])

def intro_outro_to_downbeat_indices(
    intro_range: tuple[float, float],
    outro_range: tuple[float, float],
    target_beats: np.ndarray,
    *,
    downbeat_value: float = 1.0
) -> dict:
    """
    Map intro/outro (start_sec, end_sec) ranges to the nearest downbeat indices in target_beats.

    Returns a dict:
      {
        "intro": {"start_idx":..., "end_idx":..., "start_time":..., "end_time":...},
        "outro": {"start_idx":..., "end_idx":..., "start_time":..., "end_time":...},
      }
    """
    intro_start, intro_end = map(float, intro_range)
    outro_start, outro_end = map(float, outro_range)

    if intro_end < intro_start:
        raise ValueError("intro_range end must be >= start")
    if outro_end < outro_start:
        raise ValueError("outro_range end must be >= start")

    i_s = nearest_downbeat_index(intro_start, target_beats, downbeat_value=downbeat_value)
    i_e = nearest_downbeat_index(intro_end, target_beats, downbeat_value=downbeat_value)

    o_s = nearest_downbeat_index(outro_start, target_beats, downbeat_value=downbeat_value)
    o_e = nearest_downbeat_index(outro_end, target_beats, downbeat_value=downbeat_value)

    # Recover the actual downbeat times for sanity checks or persistence
    times = np.asarray(target_beats)[:, 0].astype(float)

    return {
        "intro": {
            "start_idx": int(i_s),
            "end_idx": int(i_e),
            "start_time": float(times[i_s]),
            "end_time": float(times[i_e]),
        },
        "outro": {
            "start_idx": int(o_s),
            "end_idx": int(o_e),
            "start_time": float(times[o_s]),
            "end_time": float(times[o_e]),
        },
    }


def merged_segments_to_downbeat_indices(
    merged_boundaries,
    merged_labels,
    target_beats: np.ndarray,
    *,
    short_silence_sec: float = DEFAULT_SHORT_SILENCE_SEC,
    downbeat_value: float = 1.0,
) -> list[dict]:
    """
    Convert merged segments into downbeat-aligned start/end indices.

    Leading and trailing short silence segments are stripped first so the saved
    segments stay consistent with the current intro/outro logic.
    """
    b = np.asarray(merged_boundaries, dtype=float)
    y = np.asarray(merged_labels, dtype=float)

    if len(b) != len(y) + 1:
        raise ValueError("merged_boundaries length must be merged_labels length + 1")
    if len(y) == 0:
        return []

    inferred_inoutro = infer_intro_outro_by_short_edges(
        b,
        y,
        short_silence_sec=short_silence_sec,
        min_core_segments=1,
    )
    first_kept_segment_idx = inferred_inoutro["intro_idx"]
    last_kept_segment_idx = inferred_inoutro["outro_idx"]

    if first_kept_segment_idx is None or last_kept_segment_idx is None:
        return []

    beat_times = np.asarray(target_beats)[:, 0].astype(float)
    merged_segment_indices = []

    for segment_idx in range(int(first_kept_segment_idx), int(last_kept_segment_idx) + 1):
        start_sec = float(b[segment_idx])
        end_sec = float(b[segment_idx + 1])
        start_idx = nearest_downbeat_index(
            start_sec,
            target_beats,
            downbeat_value=downbeat_value,
        )
        end_idx = nearest_downbeat_index(
            end_sec,
            target_beats,
            downbeat_value=downbeat_value,
        )

        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx

        merged_segment_indices.append(
            {
                "segment_idx": int(segment_idx),
                "label": float(y[segment_idx]),
                "start_idx": int(start_idx),
                "end_idx": int(end_idx),
                "length_beats": int(end_idx - start_idx + 1),
                "start_time_sec": float(beat_times[start_idx]),
                "end_time_sec": float(beat_times[end_idx]),
            }
        )

    return merged_segment_indices


def calculate_write_merged_segment_downbeat_indices(
    track: Track,
    msaf_output_dir: str | Path = DEFAULT_MSAF_OUTPUT_DIR,
    *,
    short_silence_sec: float = DEFAULT_SHORT_SILENCE_SEC,
):
    if track.modified:
        boundaries, labels = run_msaf(track.modified_path, "olda", "cnmf", "mfcc", output_dir=msaf_output_dir)
        merged_boundaries, merged_labels = merge_segments(boundaries, labels)
        beat_grid = track.target_beats
    else:
        boundaries, labels = run_msaf(track.file_path, "olda", "cnmf", "mfcc", output_dir=msaf_output_dir)
        merged_boundaries, merged_labels = merge_segments(boundaries, labels)
        beat_grid = track.beats

    track.segments_idx = merged_segments_to_downbeat_indices(
        merged_boundaries,
        merged_labels,
        beat_grid,
        short_silence_sec=short_silence_sec,
    )


def calculate_track_inoutro_and_segments(
    track: Track,
    msaf_output_dir: str | Path = DEFAULT_MSAF_OUTPUT_DIR,
    *,
    short_silence_sec: float = DEFAULT_SHORT_SILENCE_SEC,
):
    boundaries = []
    labels = []
    beat_grid = None
    if track.modified:
        boundaries, labels = run_msaf(track.modified_path, "olda", "cnmf", "mfcc", output_dir=msaf_output_dir)
        merged_boundaries, merged_labels = merge_segments(boundaries, labels)
        inferred_inoutro = infer_intro_outro_by_short_edges(
            merged_boundaries,
            merged_labels,
            short_silence_sec=short_silence_sec,
        )
        beat_grid = track.target_beats
        inferred_inoutro_idx = intro_outro_to_downbeat_indices(inferred_inoutro["intro_range"],
                                                               inferred_inoutro["outro_range"], beat_grid)
    else:
        boundaries, labels = run_msaf(track.file_path, "olda", "cnmf", "mfcc", output_dir=msaf_output_dir)
        merged_boundaries, merged_labels = merge_segments(boundaries, labels)
        inferred_inoutro = infer_intro_outro_by_short_edges(
            merged_boundaries,
            merged_labels,
            short_silence_sec=short_silence_sec,
        )
        beat_grid = track.beats
        inferred_inoutro_idx = intro_outro_to_downbeat_indices(inferred_inoutro["intro_range"],
                                                               inferred_inoutro["outro_range"], beat_grid)


    track.intro_startIdx = inferred_inoutro_idx["intro"]["start_idx"]
    track.intro_endIdx = inferred_inoutro_idx["intro"]["end_idx"]
    track.outro_startIdx = inferred_inoutro_idx["outro"]["start_idx"]
    track.outro_endIdx = inferred_inoutro_idx["outro"]["end_idx"]
    track.segments_idx = merged_segments_to_downbeat_indices(
        merged_boundaries,
        merged_labels,
        beat_grid,
        short_silence_sec=short_silence_sec,
    )

    intro_start_time = float(beat_grid[track.intro_startIdx, 0])
    intro_end_time = float(beat_grid[track.intro_endIdx, 0])
    outro_start_time = float(beat_grid[track.outro_startIdx, 0])
    outro_end_time = float(beat_grid[track.outro_endIdx, 0])

    print(f"[boundary] track={track.file_path}")
    print(
        "[boundary] intro "
        f"idx=({track.intro_startIdx}, {track.intro_endIdx}) "
        f"time=({intro_start_time:.3f}, {intro_end_time:.3f}) "
        f"beats={track.intro_endIdx - track.intro_startIdx + 1}"
    )
    print(
        "[boundary] outro "
        f"idx=({track.outro_startIdx}, {track.outro_endIdx}) "
        f"time=({outro_start_time:.3f}, {outro_end_time:.3f}) "
        f"beats={track.outro_endIdx - track.outro_startIdx + 1}"
    )
    print(
        "[boundary] stripped "
        f"leading={inferred_inoutro['leading_short_range']} "
        f"trailing={inferred_inoutro['trailing_short_range']} "
        f"core={inferred_inoutro['core_range']}"
    )
    if track.segments_idx:
        first_segment = track.segments_idx[0]
        last_segment = track.segments_idx[-1]
        print(
            "[boundary] segments "
            f"count={len(track.segments_idx)} "
            f"first=(idx={first_segment['segment_idx']}, beats={first_segment['length_beats']}, "
            f"time=({first_segment['start_time_sec']:.3f}, {first_segment['end_time_sec']:.3f})) "
            f"last=(idx={last_segment['segment_idx']}, beats={last_segment['length_beats']}, "
            f"time=({last_segment['start_time_sec']:.3f}, {last_segment['end_time_sec']:.3f}))"
        )




if __name__ == '__main__':
    sample_audio_path = "<DJ_ROOT>/Electro&BigRoom/Track.mp3"
    if sample_audio_path.startswith("<"):
        raise SystemExit("Update sample_audio_path before running this example.")
    boundaries, labels = run_msaf(sample_audio_path, "olda", "cnmf", "mfcc")
    merged_boundaries, merged_labels = merge_segments(boundaries, labels)
    print(merged_boundaries)
    print(merged_labels)
    a = infer_intro_outro_by_short_edges(merged_boundaries, merged_labels, short_silence_sec=DEFAULT_SHORT_SILENCE_SEC)
    print(a)

    info = sf.info(sample_audio_path)
    sample_rate = info.samplerate
    length = info.frames / sample_rate

    beats, bpm = determine_beats_and_tempo(sample_audio_path, length)

    b = intro_outro_to_downbeat_indices(a["intro_range"], a["outro_range"], beats)
    print(b)
    print("intro_start:", beats[b["intro"]["start_idx"]])
    print("intro_end:", beats[b["intro"]["end_idx"]])
    print("outro_start:", beats[b["outro"]["start_idx"]])
    print("outro_start:", beats[b["outro"]["end_idx"]])

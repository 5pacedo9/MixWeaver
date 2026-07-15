import json
import logging
from pathlib import Path

from BeatNet.BeatNet import BeatNet
import numpy as np
from scipy.optimize import minimize

from analysis.cache_paths import analysis_json_path_for_audio

logger = logging.getLogger(__name__)

MIN_BPM = 60.0
MAX_BPM = 190.0
BEATS_PER_BAR = 4
MAX_DOWNBEAT_OFFSET_SEC = 60.0 * BEATS_PER_BAR / MIN_BPM
BEAT_TYPE_PATTERN = np.asarray((1.0, 2.0, 3.0, 4.0), dtype=np.float32)


def _analysis_json_path_for_audio(
    audio_path: str,
    *,
    analysis_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> Path:
    return analysis_json_path_for_audio(
        audio_path,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )


def _load_cached_beats_and_tempo_from_json(json_path: Path) -> tuple[np.ndarray, float] | None:
    if not json_path.exists():
        return None

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    beat_grid = payload.get("beat_grid")
    tempo = payload.get("tempo", payload.get("bpm"))
    if beat_grid is None or tempo is None:
        return None

    beat_grid_array = np.asarray(beat_grid, dtype=np.float32)
    if beat_grid_array.ndim != 2 or beat_grid_array.shape[1] != 2:
        raise ValueError(
            f"Cached beat_grid in '{json_path}' must have shape [N, 2], got {beat_grid_array.shape}"
        )
    return beat_grid_array, float(tempo)


def _determine_beats_and_tempo_from_audio(audio_path: str, audio_length: float) -> tuple[np.ndarray, float]:
    beats_detected = detect_beats(audio_path)
    _, tempo_estimated = detect_downbeats_and_tempo(beats=beats_detected)
    beat_grid, tempo = create_beat_grid(audio_length, tempo_estimated, beats_detected)
    return beat_grid, tempo


def determine_beats_and_tempo(
    audio_path: str,
    audio_length: float,
    *,
    analysis_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> tuple[np.ndarray, float]:
    json_path = _analysis_json_path_for_audio(
        audio_path,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )
    cached = _load_cached_beats_and_tempo_from_json(json_path)
    if cached is not None:
        logger.info("Loading cached beat grid and tempo from %s", json_path)
        return cached

    return _determine_beats_and_tempo_from_audio(audio_path, audio_length)


def detect_beats(audio_path: str) -> np.ndarray:
    last_error: Exception | None = None
    for device in ("cuda", "cpu"):
        try:
            estimator = BeatNet(
                1,
                mode="offline",
                inference_model="DBN",
                plot=[],
                thread=False,
                device=device,
            )
            if device == "cpu":
                logger.warning("BeatNet running on CPU fallback for %s", audio_path)
            raw_beats = estimator.process(audio_path)
            return _validate_detected_beats(raw_beats)
        except Exception as exc:
            if device != "cuda":
                raise
            logger.warning(
                "BeatNet CUDA failed for %s; retrying on CPU. error=%s: %s",
                audio_path,
                type(exc).__name__,
                exc,
            )
            last_error = exc

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"BeatNet failed to initialize for {audio_path}")


def detect_downbeats_and_tempo(
    audio_path: str | None = None,
    beats: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    if audio_path is None and beats is None:
        raise RuntimeError("Either audio_path or beats must be provided.")
    if beats is None:
        beats = detect_beats(audio_path)
    else:
        beats = _validate_detected_beats(beats)

    downbeats = _extract_downbeats(beats)
    tempo = _estimate_initial_tempo(
        beat_times=beats[:, 0].astype(np.float64, copy=False),
        downbeat_times=downbeats[:, 0].astype(np.float64, copy=False),
    )
    return downbeats, tempo


def _validate_detected_beats(raw_beats: np.ndarray) -> np.ndarray:
    beats = np.asarray(raw_beats, dtype=np.float32)
    if beats.ndim != 2 or beats.shape[0] == 0 or beats.shape[1] < 2:
        raise ValueError(f"BeatNet output must have shape [N, >=2], got {beats.shape}")

    beats = beats[:, :2]
    finite_mask = np.isfinite(beats).all(axis=1)
    beats = beats[finite_mask]
    if beats.shape[0] < 2:
        raise ValueError("BeatNet returned fewer than two finite beat positions.")

    order = np.argsort(beats[:, 0], kind="mergesort")
    beats = beats[order]

    beat_types = np.rint(beats[:, 1]).astype(np.int32)
    valid_type_mask = (beat_types >= 1) & (beat_types <= BEATS_PER_BAR)
    beats = beats[valid_type_mask]
    beat_types = beat_types[valid_type_mask]
    if beats.shape[0] < 2:
        raise ValueError("BeatNet returned fewer than two beats with valid beat types.")

    beats[:, 1] = beat_types.astype(np.float32)
    unique_mask = np.ones(beats.shape[0], dtype=bool)
    unique_mask[1:] = np.diff(beats[:, 0]) > 1e-4
    beats = beats[unique_mask]
    if beats.shape[0] < 2:
        raise ValueError("BeatNet returned a degenerate beat sequence after deduplication.")

    return beats


def _extract_downbeats(beats: np.ndarray) -> np.ndarray:
    beat_types = np.rint(beats[:, 1]).astype(np.int32)
    downbeats = beats[beat_types == 1]
    if downbeats.size > 0:
        return downbeats

    fallback = beats[::BEATS_PER_BAR].copy()
    fallback[:, 1] = 1.0
    return fallback


def _estimate_initial_tempo(beat_times: np.ndarray, downbeat_times: np.ndarray) -> float:
    candidates = _bootstrap_tempo_candidates(beat_times=beat_times, downbeat_times=downbeat_times)
    return candidates[0]


def _bootstrap_tempo_candidates(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    preferred_tempo: float | None = None,
) -> list[float]:
    candidates: list[float] = []
    _append_unique_tempo(candidates, preferred_tempo)

    beat_based_tempo = _estimate_tempo_from_intervals(np.diff(beat_times), beats_per_interval=1.0)
    downbeat_based_tempo = _estimate_tempo_from_intervals(
        np.diff(downbeat_times),
        beats_per_interval=float(BEATS_PER_BAR),
    )

    for base_tempo in (beat_based_tempo, downbeat_based_tempo):
        if base_tempo is None:
            continue
        for tempo in (
            base_tempo,
            base_tempo * 0.5,
            base_tempo * 2.0,
            round(base_tempo * 10.0) / 10.0,
            round(base_tempo * 4.0) / 4.0,
        ):
            _append_unique_tempo(candidates, tempo)

    _append_unique_tempo(candidates, 120.0)
    return candidates


def _estimate_tempo_from_intervals(intervals: np.ndarray, *, beats_per_interval: float) -> float | None:
    intervals = np.asarray(intervals, dtype=np.float64)
    valid = intervals[np.isfinite(intervals) & (intervals > 1e-3)]
    if valid.size == 0:
        return None

    if valid.size >= 5:
        lower_quantile, upper_quantile = np.quantile(valid, [0.1, 0.9])
        valid = valid[(valid >= lower_quantile) & (valid <= upper_quantile)]
        if valid.size == 0:
            return None

    period = float(np.median(valid))
    if period <= 0:
        return None
    return _normalize_tempo(60.0 * beats_per_interval / period)


def _append_unique_tempo(candidates: list[float], tempo: float | None) -> None:
    normalized = _normalize_tempo(tempo)
    if normalized is None:
        return
    if any(abs(existing - normalized) <= 0.05 for existing in candidates):
        return
    candidates.append(normalized)


def _normalize_tempo(tempo: float | None) -> float | None:
    if tempo is None:
        return None
    if not np.isfinite(tempo) or tempo <= 0:
        return None

    normalized = float(tempo)
    while normalized < MIN_BPM:
        normalized *= 2.0
    while normalized > MAX_BPM:
        normalized /= 2.0

    if normalized < MIN_BPM or normalized > MAX_BPM:
        return None
    return normalized


def _build_regular_beat_grid(audio_length: float, bpm: float, downbeat_offset: float) -> np.ndarray:
    beat_period = 60.0 / bpm
    if beat_period <= 0:
        raise ValueError(f"beat_period must be positive, got {beat_period}")

    beat_times = np.arange(
        float(downbeat_offset),
        float(audio_length) + beat_period * 0.5,
        beat_period,
        dtype=np.float64,
    )
    beat_times = beat_times[beat_times <= audio_length + 1e-6]
    if beat_times.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if beat_times[-1] > audio_length:
        beat_times = beat_times[:-1]
    if beat_times.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    beat_types = np.resize(BEAT_TYPE_PATTERN, beat_times.size)
    return np.column_stack((beat_times.astype(np.float32), beat_types.astype(np.float32)))


def _mean_nearest_distance(source: np.ndarray, reference: np.ndarray) -> float:
    if source.size == 0 or reference.size == 0:
        return float("inf")

    indices = np.searchsorted(reference, source)
    left_indices = np.clip(indices - 1, 0, reference.size - 1)
    right_indices = np.clip(indices, 0, reference.size - 1)
    left_distances = np.abs(source - reference[left_indices])
    right_distances = np.abs(source - reference[right_indices])
    return float(np.mean(np.minimum(left_distances, right_distances)))


def _alignment_loss(observed_times: np.ndarray, reference_times: np.ndarray) -> float:
    if observed_times.size == 0 or reference_times.size == 0:
        return float("inf")

    observed_sorted = np.asarray(observed_times, dtype=np.float64)
    reference_sorted = np.asarray(reference_times, dtype=np.float64)
    return 0.5 * (
        _mean_nearest_distance(observed_sorted, reference_sorted)
        + _mean_nearest_distance(reference_sorted, observed_sorted)
    )


def _score_grid_fit(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_length: float,
    bpm: float,
    downbeat_offset: float,
) -> float:
    if not np.isfinite(bpm) or not np.isfinite(downbeat_offset):
        return float("inf")
    if bpm < MIN_BPM or bpm > MAX_BPM:
        return float("inf")
    if downbeat_offset < 0 or downbeat_offset > MAX_DOWNBEAT_OFFSET_SEC:
        return float("inf")

    beat_period = 60.0 / bpm
    bar_period = beat_period * BEATS_PER_BAR
    if downbeat_offset >= bar_period:
        return float("inf")

    grid = _build_regular_beat_grid(audio_length, bpm, downbeat_offset)
    if grid.shape[0] < 2:
        return float("inf")

    grid_beat_times = grid[:, 0].astype(np.float64, copy=False)
    grid_downbeat_times = grid[grid[:, 1] == 1.0, 0].astype(np.float64, copy=False)

    beat_loss = _alignment_loss(beat_times, grid_beat_times)
    downbeat_loss = _alignment_loss(downbeat_times, grid_downbeat_times)
    count_penalty = abs(grid_beat_times.size - beat_times.size) * 1e-3
    return beat_loss + 0.5 * downbeat_loss + count_penalty


def _candidate_downbeat_offsets(
    *,
    downbeat_times: np.ndarray,
    beat_times: np.ndarray,
    bar_period: float,
) -> list[float]:
    if bar_period <= 0:
        return [0.0]

    if downbeat_times.size > 0:
        wrapped = np.mod(downbeat_times, bar_period)
    else:
        wrapped = np.mod(beat_times[::BEATS_PER_BAR], bar_period)

    seeds = wrapped.tolist()
    if wrapped.size > 0:
        seeds.append(float(np.median(wrapped)))
        seeds.append(float(wrapped[0]))
    seeds.extend((0.0, min(bar_period * 0.25, bar_period - 1e-6), min(bar_period * 0.5, bar_period - 1e-6)))

    offsets = np.asarray(seeds, dtype=np.float64)
    offsets = offsets[np.isfinite(offsets)]
    if offsets.size == 0:
        return [0.0]

    offsets = np.clip(offsets, 0.0, max(0.0, bar_period - 1e-6))
    if offsets.size > 16:
        offsets = np.quantile(offsets, np.linspace(0.0, 1.0, 16))

    unique_offsets: list[float] = []
    for offset in np.unique(np.round(offsets, 3)):
        candidate = float(offset)
        if any(abs(existing - candidate) <= 1e-3 for existing in unique_offsets):
            continue
        unique_offsets.append(candidate)
    return unique_offsets or [0.0]


def _search_initial_grid_parameters(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_length: float,
    preferred_tempo: float | None,
) -> tuple[float, float]:
    tempo_candidates = _bootstrap_tempo_candidates(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        preferred_tempo=preferred_tempo,
    )

    best_bpm = tempo_candidates[0]
    best_offset = 0.0
    best_loss = float("inf")

    for bpm in tempo_candidates:
        bar_period = 60.0 * BEATS_PER_BAR / bpm
        for offset in _candidate_downbeat_offsets(
            downbeat_times=downbeat_times,
            beat_times=beat_times,
            bar_period=bar_period,
        ):
            loss = _score_grid_fit(
                beat_times=beat_times,
                downbeat_times=downbeat_times,
                audio_length=audio_length,
                bpm=bpm,
                downbeat_offset=offset,
            )
            if loss < best_loss:
                best_loss = loss
                best_bpm = bpm
                best_offset = offset

    return best_bpm, best_offset


def _refine_grid_parameters(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_length: float,
    initial_bpm: float,
    initial_offset: float,
) -> tuple[float, float]:
    bpm_lower = max(MIN_BPM, initial_bpm * 0.92)
    bpm_upper = min(MAX_BPM, initial_bpm * 1.08)
    bounds = ((bpm_lower, bpm_upper), (0.0, MAX_DOWNBEAT_OFFSET_SEC))

    def objective(x: np.ndarray) -> float:
        bpm = float(x[0])
        offset = float(x[1])
        return _score_grid_fit(
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            audio_length=audio_length,
            bpm=bpm,
            downbeat_offset=offset,
        )

    x0 = np.asarray((initial_bpm, initial_offset), dtype=np.float64)
    result = minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds)
    if not result.success or not np.isfinite(result.fun):
        return initial_bpm, initial_offset
    return float(result.x[0]), float(result.x[1])


def _refine_offset_for_fixed_bpm(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_length: float,
    bpm: float,
    initial_offset: float,
) -> tuple[float, float]:
    bounds = ((0.0, MAX_DOWNBEAT_OFFSET_SEC),)

    def objective(x: np.ndarray) -> float:
        return _score_grid_fit(
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            audio_length=audio_length,
            bpm=bpm,
            downbeat_offset=float(x[0]),
        )

    x0 = np.asarray((initial_offset,), dtype=np.float64)
    result = minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds)
    if not result.success or not np.isfinite(result.fun):
        score = objective(x0)
        return initial_offset, float(score)
    return float(result.x[0]), float(result.fun)


def _snap_bpm_if_helpful(
    *,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_length: float,
    bpm: float,
    downbeat_offset: float,
) -> tuple[float, float]:
    bpm_candidates: list[float] = []
    for candidate in (
        bpm,
        round(bpm * 10.0) / 10.0,
        round(bpm * 4.0) / 4.0,
    ):
        _append_unique_tempo(bpm_candidates, candidate)

    best_bpm = bpm
    best_offset = downbeat_offset
    best_score = _score_grid_fit(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_length=audio_length,
        bpm=bpm,
        downbeat_offset=downbeat_offset,
    )

    for candidate_bpm in bpm_candidates:
        candidate_offset, candidate_score = _refine_offset_for_fixed_bpm(
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            audio_length=audio_length,
            bpm=candidate_bpm,
            initial_offset=downbeat_offset,
        )
        if candidate_score <= best_score + 1e-4:
            best_bpm = candidate_bpm
            best_offset = candidate_offset
            best_score = candidate_score

    return best_bpm, best_offset


def create_beat_grid(audio_length: float, tempo_estimated: float, detected_beats: np.ndarray) -> tuple[np.ndarray, float]:
    beats = _validate_detected_beats(detected_beats)
    beat_times = beats[:, 0].astype(np.float64, copy=False)
    downbeats = _extract_downbeats(beats)
    downbeat_times = downbeats[:, 0].astype(np.float64, copy=False)

    coarse_bpm, coarse_offset = _search_initial_grid_parameters(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_length=audio_length,
        preferred_tempo=tempo_estimated,
    )
    refined_bpm, refined_offset = _refine_grid_parameters(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_length=audio_length,
        initial_bpm=coarse_bpm,
        initial_offset=coarse_offset,
    )
    final_bpm, final_offset = _snap_bpm_if_helpful(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_length=audio_length,
        bpm=refined_bpm,
        downbeat_offset=refined_offset,
    )

    beat_grid = _build_regular_beat_grid(audio_length, final_bpm, final_offset)
    if beat_grid.shape[0] < 2:
        raise RuntimeError("Failed to build a valid beat grid.")

    logger.debug(
        "Beat grid estimated for audio_length=%.3f: bpm=%.6f, downbeat_offset=%.6f, beats=%d",
        audio_length,
        final_bpm,
        final_offset,
        beat_grid.shape[0],
    )
    return beat_grid, float(final_bpm)

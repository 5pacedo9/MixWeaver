from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from math import gcd
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import soundfile as sf
try:
    from scipy.signal import resample_poly
except ImportError:  # pragma: no cover - fallback when scipy is unavailable
    resample_poly = None

from analysis.beats import determine_beats_and_tempo
from analysis.boundary import load_or_calculate_track_inoutro_and_segments
from analysis.cache_paths import resolve_cache_root
from analysis.musicTonality import findBestHarmonicShift, isHarmonic
from analysis.stem import load_precomputed_or_separate
from experiments.common import serialize_ga_convergence_history
from feature_extract import compute_stem_feature
from mixer.mix import GainCurve, TrackSpec, render_numpy_mix
from modify.pitch_shift import bpm_time_stretch_file
from searching.candidate.candidate_generator import (
    PairedStemGroupCandidate,
    TransitionContext,
    generate_group_candidate_banks,
)
from searching.common import DEFAULT_STEMS
from searching.genetic_algorithm import (
    GASearchResult,
    crossover_rate,
    early_stop,
    elite_ratio,
    ga_search,
    generations,
    mutation_rate,
    population_size,
    random_seed,
    tournament_size,
)
from searching.scoring import SOFT_RULES, SoftScoringConfig, default_rule_weights
from tools import (
    copy_source_tracks_to_run_dir,
    save_ga_convergence_visualization,
    save_transition_visualization,
    shift_points_db,
)
from trackInfo import Track


DEFAULT_HOP = 4
DEFAULT_STEMS = tuple(DEFAULT_STEMS)
DEFAULT_MIX_CROP_PADDING_SEC = 45.0
SEARCH_INPUT_DURATION_TOLERANCE_SEC = 0.5
STEM_FEATURE_CONFIGS: dict[str, dict[str, object]] = {
    "drums": {
        "rms_window_sec": 0.08,
    },
    "vocals": {
        "rms_window_sec": 0.20,
        "enable_active": True,
        "active_threshold_db": -20.0,
        "min_active_duration_sec": 3.0,
        "return_raw_active": True,
    },
    "bass": {
        "rms_window_sec": 0.25,
    },
    "other": {
        "rms_window_sec": 0.20,
        "enable_active": True,
        "active_threshold_db": -45.0,
        "min_active_duration_sec": 3.0,
        "return_raw_active": True,
    },
}


@dataclass(frozen=True)
class SearchWindow:
    mix_beats: int
    a_mix_start_idx: int
    a_mix_end_idx: int
    b_mix_start_idx: int
    b_mix_end_idx: int
    a_start_sec: float
    a_end_sec: float
    b_start_sec: float
    b_end_sec: float
    mix_duration: float
    total_length: float


@dataclass(frozen=True)
class SearchArtifacts:
    context: TransitionContext
    group_banks: dict[str, tuple[PairedStemGroupCandidate, ...]]
    total_search_space: int
    a_stem_features: dict[str, dict[str, np.ndarray]]
    b_stem_features: dict[str, dict[str, np.ndarray]]
    result: GASearchResult


class SearchInputValidationError(ValueError):
    pass


def build_search_config_snapshot(
    *,
    hop: int,
    stems: Sequence[str],
    soft_config: SoftScoringConfig | None = None,
    soft_enabled_rules: Iterable[str] | None = None,
    soft_weights_override: Mapping[str, float] | None = None,
    random_seed_override: int | None = None,
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]] | None = None,
    total_search_space: int | None = None,
    search_strategy: str = "ga",
    extra_search_params: Mapping[str, object] | None = None,
) -> dict[str, object]:
    stems_tuple = tuple(str(stem) for stem in stems)
    effective_soft_config = soft_config or SoftScoringConfig(stems=stems_tuple)
    enabled_soft_rules = tuple(str(rule_name) for rule_name in (soft_enabled_rules or SOFT_RULES.keys()))

    effective_soft_weights = default_rule_weights(effective_soft_config)
    if soft_weights_override:
        effective_soft_weights.update({str(name): float(value) for name, value in soft_weights_override.items()})
    effective_soft_weights = {
        rule_name: float(effective_soft_weights[rule_name])
        for rule_name in enabled_soft_rules
        if rule_name in effective_soft_weights
    }

    search_snapshot: dict[str, object] = {
        "search_strategy": str(search_strategy),
        "hop": int(hop),
        "stems": list(stems_tuple),
        "random_seed": int(random_seed if random_seed_override is None else random_seed_override),
        "soft_enabled_rules": list(enabled_soft_rules),
    }
    if group_banks is not None:
        search_snapshot["group_bank_sizes"] = {
            str(stem): int(len(group_banks[stem]))
            for stem in stems_tuple
            if stem in group_banks
        }
    if total_search_space is not None:
        search_snapshot["total_search_space"] = int(total_search_space)
    if extra_search_params:
        search_snapshot.update(
            {
                str(key): value
                for key, value in extra_search_params.items()
            }
        )

    ga_snapshot: dict[str, object] | None = None
    if search_strategy == "ga":
        ga_snapshot = {
            "population_size": int(population_size),
            "generations": int(generations),
            "mutation_rate": float(mutation_rate),
            "crossover_rate": float(crossover_rate),
            "tournament_size": int(tournament_size),
            "elite_ratio": float(elite_ratio),
            "early_stop": int(early_stop),
            "default_random_seed": int(random_seed),
        }

    return {
        "soft_config": asdict(effective_soft_config),
        "soft_weights": effective_soft_weights,
        "search": search_snapshot,
        "ga": ga_snapshot,
    }


def save_search_ga_convergence(
    *,
    artifacts: SearchArtifacts,
    output_dir: str | Path,
    output_prefix: str,
    title: str = "GA Convergence",
) -> str | None:
    convergence_history = getattr(artifacts.result, "convergence_history", ())
    if not convergence_history:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return save_ga_convergence_visualization(
        output_path=str(output_dir / f"{output_prefix}_ga_convergence.png"),
        convergence_history=convergence_history,
        title=str(title),
    )


def _normalize_stem_dir_path(stem_dir: str | Path) -> str:
    return f"{Path(stem_dir).as_posix()}/"


def save_ga_convergence_history_visualization(
    *,
    convergence_history: Sequence[Mapping[str, object]] | None,
    output_dir: str | Path,
    output_prefix: str,
    title: str = "GA Convergence",
) -> str | None:
    if not convergence_history:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_history = tuple(
        point
        if hasattr(point, "generation")
        else SimpleNamespace(**dict(point))
        for point in convergence_history
    )
    return save_ga_convergence_visualization(
        output_path=str(output_dir / f"{output_prefix}_ga_convergence.png"),
        convergence_history=normalized_history,
        title=str(title),
    )


def serialize_search_result_summary(
    *,
    artifacts: SearchArtifacts,
    config_snapshot: Mapping[str, object] | None = None,
    ga_convergence_visualization: str | None = None,
    rendered_result: Mapping[str, object] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    result = artifacts.result
    summary = {
        "status": "no_feasible_candidate",
        "total_search_space": int(artifacts.total_search_space),
        "evaluated_candidates": int(result.evaluated_candidates),
        "feasible_candidates": int(result.feasible_candidates),
        "generations_completed": int(result.generations_completed),
        "ga_convergence_visualization": ga_convergence_visualization,
        "ga_convergence_history": serialize_ga_convergence_history(result.convergence_history),
        "config_snapshot": {} if config_snapshot is None else dict(config_snapshot),
        "rendered_result": None if rendered_result is None else dict(rendered_result),
        "extra": {} if extra is None else dict(extra),
    }
    if result.best_candidate is None or result.best_soft_result is None:
        return summary

    summary.update(
        {
            "status": "ok",
            "total_score": float(result.best_soft_result.total_score),
            "total_penalty": float(result.best_soft_result.total_penalty),
            "best_candidate_id": str(result.best_candidate.candidate_id),
            "best_total_score": float(result.best_soft_result.total_score),
            "best_total_penalty": float(result.best_soft_result.total_penalty),
            "component_scores": {
                str(key): float(value)
                for key, value in result.best_soft_result.component_penalties.items()
            },
        }
    )
    return summary


def prepare_tracks_for_search(
    *,
    track_a_path: str,
    track_b_path: str,
    run_dir: str | Path,
    copy_sources: bool = False,
    stems: Sequence[str] = DEFAULT_STEMS,
    dj_root: str | Path | None = None,
    analysis_root: str | Path | None = None,
    stems_root: str | Path | None = None,
    device: str = "auto",
) -> tuple[Track, Track]:
    run_dir = Path(run_dir)
    msaf_output_dir = run_dir / "analysis"
    if (analysis_root is not None or stems_root is not None) and dj_root is None:
        raise ValueError("dj_root is required when analysis_root or stems_root is provided.")

    normalized_dj_root = None if dj_root is None else str(Path(dj_root).expanduser().resolve())
    normalized_analysis_root = None
    normalized_stems_root = None
    if normalized_dj_root is not None:
        normalized_analysis_root = str(
            resolve_cache_root(normalized_dj_root, analysis_root, default_name="Analysis")
        )
        normalized_stems_root = str(
            resolve_cache_root(normalized_dj_root, stems_root, default_name="Stems")
        )

    track_a = Track()
    track_a.load_core_analysis_from_audio(
        track_a_path,
        dj_root=normalized_dj_root,
        analysis_root=normalized_analysis_root,
    )

    track_b = Track()
    track_b.load_core_analysis_from_audio(
        track_b_path,
        dj_root=normalized_dj_root,
        analysis_root=normalized_analysis_root,
    )

    track_a.stem_path = load_precomputed_or_separate(
        track_a.file_path,
        stem_path=str(run_dir) + "/",
        stems_root=normalized_stems_root,
        dj_root=normalized_dj_root,
        device=device,
    )
    track_b.stem_path = load_precomputed_or_separate(
        track_b.file_path,
        stem_path=str(run_dir) + "/",
        stems_root=normalized_stems_root,
        dj_root=normalized_dj_root,
        device=device,
    )

    copy_source_tracks_to_run_dir(
        run_dir=run_dir,
        copy_sources=copy_sources,
        track_paths=(track_a.file_path, track_b.file_path),
    )

    _prepare_modified_track_a_for_track_b(track_a=track_a, track_b=track_b, run_dir=run_dir)

    load_or_calculate_track_inoutro_and_segments(track_a, msaf_output_dir=msaf_output_dir)
    load_or_calculate_track_inoutro_and_segments(track_b, msaf_output_dir=msaf_output_dir)
    track_a.stem_modified_path = _ensure_search_ready_stem_dir(
        track_label="track_a_modified",
        reference_audio_path=track_a.modified_path,
        reference_length_sec=float(track_a.stretched_length),
        beats=track_a.target_beats,
        stem_dir=track_a.stem_modified_path,
        stems=stems,
        repair_root_dir=run_dir / "normalized_stems",
    )
    track_b.stem_path = _ensure_search_ready_stem_dir(
        track_label="track_b_original",
        reference_audio_path=track_b.file_path,
        reference_length_sec=float(track_b.length),
        beats=track_b.beats,
        stem_dir=track_b.stem_path,
        stems=stems,
        repair_root_dir=run_dir / "normalized_stems",
    )
    return track_a, track_b


def is_recoverable_feature_extraction_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, SearchInputValidationError) or any(
        pattern in message
        for pattern in (
            "feature extraction failed",
            "audio segment is too short",
            "not enough beats inside",
            "time grid is empty",
        )
    )


def _validate_track_assets_for_search(
    *,
    track_label: str,
    reference_audio_path: str | Path,
    reference_length_sec: float,
    beats: np.ndarray,
    stem_dir: str | Path,
    stems: Sequence[str],
) -> None:
    reference_path = Path(reference_audio_path)
    stem_root = Path(stem_dir)
    errors: list[str] = []
    reference_sample_rate: int | None = None

    if not reference_path.exists():
        errors.append(f"missing reference audio: {reference_path}")
    else:
        reference_info = sf.info(str(reference_path))
        reference_sample_rate = int(reference_info.samplerate)
    if not stem_root.exists():
        errors.append(f"missing stem directory: {stem_root}")

    if beats.ndim != 2 or beats.shape[1] < 1 or len(beats) == 0:
        errors.append("beats array is empty or malformed")
        max_beat_sec = None
    else:
        max_beat_sec = float(np.max(beats[:, 0].astype(np.float64)))
        if max_beat_sec > float(reference_length_sec) + SEARCH_INPUT_DURATION_TOLERANCE_SEC:
            errors.append(
                f"beat timeline exceeds reference audio length "
                f"({max_beat_sec:.3f}s > {float(reference_length_sec):.3f}s)"
            )

    for stem in stems:
        stem_path = stem_root / f"{stem}.wav"
        if not stem_path.exists():
            errors.append(f"missing stem file for '{stem}': {stem_path}")
            continue
        stem_info = sf.info(str(stem_path))
        stem_sample_rate = int(stem_info.samplerate)
        stem_length_sec = float(stem_info.frames / stem_info.samplerate)
        if reference_sample_rate is not None and stem_sample_rate != reference_sample_rate:
            errors.append(
                f"stem '{stem}' sample rate mismatch "
                f"({stem_sample_rate} != {reference_sample_rate})"
            )
        if stem_length_sec + SEARCH_INPUT_DURATION_TOLERANCE_SEC < float(reference_length_sec):
            errors.append(
                f"stem '{stem}' is shorter than reference audio "
                f"({stem_length_sec:.3f}s < {float(reference_length_sec):.3f}s)"
            )
        if max_beat_sec is not None and stem_length_sec + SEARCH_INPUT_DURATION_TOLERANCE_SEC < max_beat_sec:
            errors.append(
                f"stem '{stem}' does not cover beat timeline "
                f"({stem_length_sec:.3f}s < max beat {max_beat_sec:.3f}s)"
            )

    if errors:
        raise SearchInputValidationError(
            f"Search input validation failed for {track_label}: " + "; ".join(errors)
        )


def _ensure_search_ready_stem_dir(
    *,
    track_label: str,
    reference_audio_path: str | Path,
    reference_length_sec: float,
    beats: np.ndarray,
    stem_dir: str | Path,
    stems: Sequence[str],
    repair_root_dir: str | Path,
) -> str:
    try:
        _validate_track_assets_for_search(
            track_label=track_label,
            reference_audio_path=reference_audio_path,
            reference_length_sec=reference_length_sec,
            beats=beats,
            stem_dir=stem_dir,
            stems=stems,
        )
        return _normalize_stem_dir_path(Path(stem_dir))
    except SearchInputValidationError as original_exc:
        repaired_dir = _repair_stem_dir_to_reference_audio(
            track_label=track_label,
            reference_audio_path=reference_audio_path,
            stem_dir=stem_dir,
            stems=stems,
            repair_root_dir=repair_root_dir,
        )
        try:
            _validate_track_assets_for_search(
                track_label=track_label,
                reference_audio_path=reference_audio_path,
                reference_length_sec=reference_length_sec,
                beats=beats,
                stem_dir=repaired_dir,
                stems=stems,
            )
            print(f"[stem] repaired stems for {track_label}: {repaired_dir}")
            return _normalize_stem_dir_path(Path(repaired_dir))
        except SearchInputValidationError:
            raise original_exc


def _repair_stem_dir_to_reference_audio(
    *,
    track_label: str,
    reference_audio_path: str | Path,
    stem_dir: str | Path,
    stems: Sequence[str],
    repair_root_dir: str | Path,
) -> Path:
    reference_info = sf.info(str(reference_audio_path))
    reference_sample_rate = int(reference_info.samplerate)
    reference_num_samples = int(reference_info.frames)

    source_root = Path(stem_dir)
    repaired_root = Path(repair_root_dir) / track_label
    repaired_root.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        source_path = source_root / f"{stem}.wav"
        if not source_path.exists():
            raise SearchInputValidationError(
                f"Search input validation failed for {track_label}: missing stem file for '{stem}': {source_path}"
            )

        audio, sample_rate = sf.read(str(source_path), dtype="float32", always_2d=True)
        normalized = _normalize_audio_to_reference(
            audio=audio,
            source_sample_rate=int(sample_rate),
            target_sample_rate=reference_sample_rate,
            target_num_samples=reference_num_samples,
        )
        sf.write(str(repaired_root / f"{stem}.wav"), normalized, reference_sample_rate)

    return repaired_root


def _normalize_audio_to_reference(
    *,
    audio: np.ndarray,
    source_sample_rate: int,
    target_sample_rate: int,
    target_num_samples: int,
) -> np.ndarray:
    normalized = np.asarray(audio, dtype=np.float32)
    if normalized.ndim == 1:
        normalized = normalized[:, np.newaxis]

    if int(source_sample_rate) != int(target_sample_rate):
        normalized = _resample_audio(
            audio=normalized,
            source_sample_rate=int(source_sample_rate),
            target_sample_rate=int(target_sample_rate),
        )

    current_num_samples = int(normalized.shape[0])
    if current_num_samples > int(target_num_samples):
        normalized = normalized[: int(target_num_samples), :]
    elif current_num_samples < int(target_num_samples):
        pad_width = int(target_num_samples) - current_num_samples
        normalized = np.pad(normalized, ((0, pad_width), (0, 0)), mode="constant")

    return normalized


def _resample_audio(
    *,
    audio: np.ndarray,
    source_sample_rate: int,
    target_sample_rate: int,
) -> np.ndarray:
    if source_sample_rate == target_sample_rate:
        return np.asarray(audio, dtype=np.float32)

    if resample_poly is not None:
        divisor = gcd(int(source_sample_rate), int(target_sample_rate))
        up = int(target_sample_rate // divisor)
        down = int(source_sample_rate // divisor)
        return np.asarray(
            resample_poly(audio, up=up, down=down, axis=0),
            dtype=np.float32,
        )

    # Fallback linear interpolation if scipy is unavailable.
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


def _prepare_modified_track_a_for_track_b(*, track_a: Track, track_b: Track, run_dir: Path) -> None:
    name, ext = os.path.splitext(os.path.basename(track_a.file_path))
    track_a.modified_path = str(run_dir / f"{name}_modified{ext}")
    track_a.target_bpm = track_b.bpm
    print(f"[prep] source_bpm: A={track_a.bpm:.6f}, B={track_b.bpm:.6f}")

    if isHarmonic(track_a.key, track_b.key):
        pitch_shift_semitones_for_a = 0.0
        track_a.target_key = track_a.key
    else:
        key_shift_info = findBestHarmonicShift(track_a.key, track_b.key)
        pitch_shift_semitones_for_a = float(key_shift_info["pitch_shift_semitones_for_a"])
        track_a.target_key = key_shift_info["target_key_for_a"]

    bpm_time_stretch_file(
        track_a.file_path,
        track_a.modified_path,
        track_a.bpm,
        track_a.target_bpm,
        pitch_shift_semitones=pitch_shift_semitones_for_a,
    )
    track_a.modified = True

    info = sf.info(track_a.modified_path)
    track_a.stretched_length = info.frames / info.samplerate
    track_a.target_beats, track_a.target_bpm = determine_beats_and_tempo(
        track_a.modified_path,
        track_a.stretched_length,
    )
    print(f"[prep] target_bpm: requested={track_b.bpm:.6f}, recomputed_A={track_a.target_bpm:.6f}")

    track_a.stem_modified_path = str(run_dir / f"{name}_modified") + "/"
    for stem in ("bass", "drums", "other", "vocals"):
        bpm_time_stretch_file(
            track_a.stem_path + f"{stem}.wav",
            track_a.stem_modified_path + f"{stem}.wav",
            track_a.bpm,
            track_a.target_bpm,
            pitch_shift_semitones=pitch_shift_semitones_for_a,
        )


def build_intro_outro_search_window(*, track_a: Track, track_b: Track) -> SearchWindow:
    a_outro_mix_beats = int(track_a.outro_endIdx - track_a.outro_startIdx + 1)
    b_intro_mix_beats = int(track_b.intro_endIdx - track_b.intro_startIdx + 1)
    mix_beats = min(a_outro_mix_beats, b_intro_mix_beats)
    if mix_beats < 2:
        raise ValueError(
            f"Invalid mix_beats from intro/outro ranges: A={a_outro_mix_beats}, B={b_intro_mix_beats}"
        )

    a_mix_end_idx = int(track_a.outro_endIdx)
    b_mix_end_idx = int(track_b.intro_endIdx)
    a_mix_start_idx = int(a_mix_end_idx - (mix_beats - 1))
    b_mix_start_idx = int(b_mix_end_idx - (mix_beats - 1))

    return build_search_window_from_indices(
        track_a=track_a,
        track_b=track_b,
        mix_beats=mix_beats,
        a_mix_start_idx=a_mix_start_idx,
        a_mix_end_idx=a_mix_end_idx,
        b_mix_start_idx=b_mix_start_idx,
        b_mix_end_idx=b_mix_end_idx,
    )


def build_search_window_from_indices(
    *,
    track_a: Track,
    track_b: Track,
    mix_beats: int,
    a_mix_start_idx: int,
    a_mix_end_idx: int,
    b_mix_start_idx: int,
    b_mix_end_idx: int,
) -> SearchWindow:
    if mix_beats < 2:
        raise ValueError(f"mix_beats must be >= 2, got {mix_beats}")

    mix_duration = min(
        float(track_a.target_beats[a_mix_end_idx, 0] - track_a.target_beats[a_mix_start_idx, 0]),
        float(track_b.beats[b_mix_end_idx, 0] - track_b.beats[b_mix_start_idx, 0]),
    )
    total_length = float(track_a.stretched_length + track_b.length - mix_duration)

    return SearchWindow(
        mix_beats=int(mix_beats),
        a_mix_start_idx=int(a_mix_start_idx),
        a_mix_end_idx=int(a_mix_end_idx),
        b_mix_start_idx=int(b_mix_start_idx),
        b_mix_end_idx=int(b_mix_end_idx),
        a_start_sec=float(track_a.target_beats[a_mix_start_idx, 0]),
        a_end_sec=float(track_a.target_beats[a_mix_end_idx, 0]),
        b_start_sec=float(track_b.beats[b_mix_start_idx, 0]),
        b_end_sec=float(track_b.beats[b_mix_end_idx, 0]),
        mix_duration=float(mix_duration),
        total_length=float(total_length),
    )


def extract_stem_features_for_window(
    *,
    track_a: Track,
    track_b: Track,
    search_window: SearchWindow,
    hop: int = DEFAULT_HOP,
    stems: Sequence[str] = DEFAULT_STEMS,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    a_stem_features: dict[str, dict[str, np.ndarray]] = {}
    b_stem_features: dict[str, dict[str, np.ndarray]] = {}

    for stem in stems:
        if stem not in STEM_FEATURE_CONFIGS:
            raise KeyError(f"Missing feature config for stem '{stem}'")

        feature_kwargs = dict(STEM_FEATURE_CONFIGS[stem])
        try:
            a_stem_features[stem] = compute_stem_feature(
                track_a.stem_modified_path + f"/{stem}.wav",
                track_a.sample_rate,
                track_a.target_beats,
                search_window.a_start_sec,
                search_window.a_end_sec,
                stem_name=stem,
                hop_per_beat=hop,
                **feature_kwargs,
            )
        except ValueError as exc:
            raise ValueError(
                "A feature extraction failed for "
                f"stem='{stem}', path='{track_a.stem_modified_path}/{stem}.wav', "
                f"start={search_window.a_start_sec:.6f}, end={search_window.a_end_sec:.6f}, "
                f"duration={search_window.a_end_sec - search_window.a_start_sec:.6f}. "
                f"Original error: {exc}"
            ) from exc
        try:
            b_stem_features[stem] = compute_stem_feature(
                track_b.stem_path + f"/{stem}.wav",
                track_b.sample_rate,
                track_b.beats,
                search_window.b_start_sec,
                search_window.b_end_sec,
                stem_name=stem,
                hop_per_beat=hop,
                **feature_kwargs,
            )
        except ValueError as exc:
            raise ValueError(
                "B feature extraction failed for "
                f"stem='{stem}', path='{track_b.stem_path}/{stem}.wav', "
                f"start={search_window.b_start_sec:.6f}, end={search_window.b_end_sec:.6f}, "
                f"duration={search_window.b_end_sec - search_window.b_start_sec:.6f}. "
                f"Original error: {exc}"
            ) from exc

    return a_stem_features, b_stem_features


def run_ga_search_for_window(
    *,
    track_a: Track,
    track_b: Track,
    search_window: SearchWindow,
    hop: int = DEFAULT_HOP,
    stems: Sequence[str] = DEFAULT_STEMS,
    group_configs: Mapping[str, object] | None = None,
    group_bank_filter: Callable[[dict[str, tuple[PairedStemGroupCandidate, ...]]], dict[str, tuple[PairedStemGroupCandidate, ...]]] | None = None,
    soft_config: SoftScoringConfig | None = None,
    soft_enabled_rules: Iterable[str] | None = None,
    soft_weights_override: Mapping[str, float] | None = None,
    random_seed_override: int | None = None,
) -> SearchArtifacts:
    a_stem_features, b_stem_features = extract_stem_features_for_window(
        track_a=track_a,
        track_b=track_b,
        search_window=search_window,
        hop=hop,
        stems=stems,
    )
    context = TransitionContext(
        mix_beats=search_window.mix_beats,
        hop=hop,
        stems=tuple(stems),
    )
    raw_group_banks = generate_group_candidate_banks(context, group_configs=group_configs)
    group_banks = {
        stem: tuple(raw_group_banks[stem])
        for stem in context.stems
    }
    if group_bank_filter is not None:
        group_banks = group_bank_filter(group_banks)

    _validate_group_banks(group_banks=group_banks, stems=context.stems)
    total_search_space = int(np.prod([len(group_banks[stem]) for stem in context.stems], dtype=np.int64))
    result = ga_search(
        context=context,
        group_banks=group_banks,
        mix_beats=search_window.mix_beats,
        hop=hop,
        a_stem_features=a_stem_features,
        b_stem_features=b_stem_features,
        stems=context.stems,
        soft_config=soft_config,
        soft_enabled_rules=soft_enabled_rules,
        soft_weights_override=soft_weights_override,
        random_seed_override=random_seed_override,
    )
    return SearchArtifacts(
        context=context,
        group_banks=group_banks,
        total_search_space=total_search_space,
        a_stem_features=a_stem_features,
        b_stem_features=b_stem_features,
        result=result,
    )


def render_search_result(
    *,
    track_a: Track,
    track_b: Track,
    search_window: SearchWindow,
    artifacts: SearchArtifacts,
    output_dir: str | Path,
    output_prefix: str = "full",
    include_ga_convergence: bool = True,
    ga_convergence_title: str = "GA Convergence",
    mix_crop_padding_sec: float = DEFAULT_MIX_CROP_PADDING_SEC,
) -> dict[str, object] | None:
    result = artifacts.result
    if result.best_candidate is None or result.best_transition_spec is None or result.best_soft_result is None:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    viz_path = save_transition_visualization(
        output_path=str(output_dir / f"{output_prefix}_transition_curves.png"),
        hop=int(artifacts.context.hop),
        mix_beats=int(search_window.mix_beats),
        a_stem_features=artifacts.a_stem_features,
        b_stem_features=artifacts.b_stem_features,
        best_candidate=result.best_candidate,
    )
    ga_convergence_path = None
    if include_ga_convergence:
        ga_convergence_path = save_search_ga_convergence(
            artifacts=artifacts,
            output_dir=output_dir,
            output_prefix=output_prefix,
            title=ga_convergence_title,
        )

    best_spec = result.best_transition_spec
    offset_b = float(track_b.beats[search_window.b_mix_start_idx, 0])
    mix_start_sec = float(search_window.a_start_sec)
    total_length = float(search_window.total_length)
    tracks: list[TrackSpec] = []

    for stem in artifacts.context.stems:
        tracks.append(
            TrackSpec(
                path=track_a.stem_modified_path + f"{stem}.wav",
                start_sec=0.0,
                end_sec=float(track_a.target_beats[track_a.outro_endIdx, 0]),
                curve=GainCurve(
                    kind="points_db",
                    points_db=[
                        (float(t_sec), float(db))
                        for t_sec, db in best_spec.a_gain_curves[stem].points_db
                    ],
                ),
                source_offset_sec=0.0,
            )
        )

    for stem in artifacts.context.stems:
        tracks.append(
            TrackSpec(
                path=track_b.stem_path + f"{stem}.wav",
                start_sec=mix_start_sec,
                end_sec=total_length,
                curve=GainCurve(
                    kind="points_db",
                    points_db=shift_points_db(
                        best_spec.b_gain_curves[stem].points_db,
                        -offset_b,
                    ),
                ),
                source_offset_sec=offset_b,
            )
        )

    mix_path = output_dir / f"{output_prefix}_mix.mp3"
    render_params = {
        "sr": 44100,
        "channels": 2,
        "normalize_peak": True,
        "target_peak": 0.98,
        "prevent_clipping": True,
    }
    mix_info = render_numpy_mix(
        tracks,
        str(mix_path),
        sr=int(render_params["sr"]),
        channels=int(render_params["channels"]),
        normalize_peak=bool(render_params["normalize_peak"]),
        target_peak=float(render_params["target_peak"]),
        prevent_clipping=bool(render_params["prevent_clipping"]),
    )
    crop_padding_sec = max(0.0, float(mix_crop_padding_sec))
    crop_start_sec = max(0.0, mix_start_sec - crop_padding_sec)
    crop_end_sec = min(total_length, mix_start_sec + float(search_window.mix_duration) + crop_padding_sec)
    cropped_tracks = _build_cropped_track_specs(
        tracks=tracks,
        crop_start_sec=crop_start_sec,
        crop_end_sec=crop_end_sec,
    )
    cropped_mix_path = output_dir / f"{output_prefix}_mix_cropped.mp3"
    cropped_mix_info = render_numpy_mix(
        cropped_tracks,
        str(cropped_mix_path),
        sr=int(render_params["sr"]),
        channels=int(render_params["channels"]),
        normalize_peak=bool(render_params["normalize_peak"]),
        target_peak=float(render_params["target_peak"]),
        prevent_clipping=bool(render_params["prevent_clipping"]),
    )
    return {
        "condition": output_prefix,
        "mix_path": str(mix_path),
        "cropped_mix_path": str(cropped_mix_path),
        "transition_visualization": str(viz_path),
        "transition_visualization_data": _build_transition_visualization_payload(
            artifacts=artifacts,
            search_window=search_window,
        ),
        "ga_convergence_visualization": ga_convergence_path,
        "best_candidate_id": result.best_candidate.candidate_id,
        "best_total_score": float(result.best_soft_result.total_score),
        "best_total_penalty": float(result.best_soft_result.total_penalty),
        "mix_info": mix_info,
        "cropped_mix_info": cropped_mix_info,
        "mix_render_spec": {
            "out_path": str(mix_path),
            "render_params": render_params,
            "tracks": [_serialize_track_spec(track) for track in tracks],
        },
        "cropped_mix_render_spec": {
            "out_path": str(cropped_mix_path),
            "render_params": render_params,
            "crop_range_sec": {
                "start": float(crop_start_sec),
                "end": float(crop_end_sec),
            },
            "crop_padding_sec": float(crop_padding_sec),
            "tracks": [_serialize_track_spec(track) for track in cropped_tracks],
        },
    }


def _build_transition_visualization_payload(
    *,
    artifacts: SearchArtifacts,
    search_window: SearchWindow,
) -> dict[str, object]:
    result = artifacts.result
    best_candidate = result.best_candidate
    if best_candidate is None:
        return {}

    stems = tuple(str(stem) for stem in artifacts.context.stems)
    if not stems:
        return {}

    reference_stem = stems[0]
    a_time_sec = np.asarray(artifacts.a_stem_features[reference_stem]["time_sec"], dtype=np.float32)
    b_time_sec = np.asarray(artifacts.b_stem_features[reference_stem]["time_sec"], dtype=np.float32)
    mix_time_sec = np.asarray(a_time_sec, dtype=np.float32)
    beat_axis = np.arange(len(a_time_sec), dtype=np.float32) / float(artifacts.context.hop)

    stem_payloads: dict[str, dict[str, object]] = {}
    for stem in stems:
        a_rms = np.asarray(artifacts.a_stem_features[stem][f"{stem}_rms_db"], dtype=np.float32)
        b_rms = np.asarray(artifacts.b_stem_features[stem][f"{stem}_rms_db"], dtype=np.float32)
        a_gain = np.asarray(best_candidate.a_gain_db_by_stem[stem], dtype=np.float32)
        b_gain = np.asarray(best_candidate.b_gain_db_by_stem[stem], dtype=np.float32)
        stem_payloads[stem] = {
            "a_rms_db": _serialize_float_array(a_rms),
            "b_rms_db": _serialize_float_array(b_rms),
            "a_gain_db": _serialize_float_array(a_gain),
            "b_gain_db": _serialize_float_array(b_gain),
            "a_effective_db": _serialize_float_array(a_rms + a_gain),
            "b_effective_db": _serialize_float_array(b_rms + b_gain),
        }

    return {
        "hop": int(artifacts.context.hop),
        "mix_beats": int(search_window.mix_beats),
        "num_steps": int(len(beat_axis)),
        "beat_axis": _serialize_float_array(beat_axis),
        "a_time_sec": _serialize_float_array(a_time_sec),
        "b_time_sec": _serialize_float_array(b_time_sec),
        "mix_time_sec": _serialize_float_array(mix_time_sec),
        "candidate_id": str(best_candidate.candidate_id),
        "candidate_extras": {
            str(key): value
            for key, value in dict(best_candidate.extras).items()
        },
        "stems": stem_payloads,
    }


def _serialize_track_spec(track: TrackSpec) -> dict[str, object]:
    return {
        "path": str(track.path),
        "start_sec": float(track.start_sec),
        "end_sec": float(track.end_sec),
        "source_offset_sec": float(track.source_offset_sec),
        "curve": _serialize_gain_curve(track.curve),
    }


def _serialize_gain_curve(curve: GainCurve) -> dict[str, object]:
    return {
        "kind": str(curve.kind),
        "db": float(curve.db),
        "db_start": float(curve.db_start),
        "db_end": float(curve.db_end),
        "points_db": [
            [float(t_sec), float(db)]
            for t_sec, db in curve.points_db
        ],
        "db_floor": float(curve.db_floor),
    }


def _build_cropped_track_specs(
    *,
    tracks: Sequence[TrackSpec],
    crop_start_sec: float,
    crop_end_sec: float,
) -> list[TrackSpec]:
    if crop_end_sec <= crop_start_sec:
        raise ValueError(
            f"crop_end_sec must be > crop_start_sec, got {crop_end_sec} <= {crop_start_sec}"
        )

    cropped_tracks: list[TrackSpec] = []
    for track in tracks:
        overlap_start = max(float(track.start_sec), float(crop_start_sec))
        overlap_end = min(float(track.end_sec), float(crop_end_sec))
        if overlap_end <= overlap_start:
            continue

        segment_offset_sec = overlap_start - float(track.start_sec)
        cropped_duration_sec = overlap_end - overlap_start
        cropped_tracks.append(
            TrackSpec(
                path=str(track.path),
                start_sec=float(overlap_start - crop_start_sec),
                end_sec=float(overlap_end - crop_start_sec),
                source_offset_sec=float(track.source_offset_sec + segment_offset_sec),
                curve=_crop_gain_curve(
                    curve=track.curve,
                    start_offset_sec=segment_offset_sec,
                    duration_sec=cropped_duration_sec,
                ),
            )
        )

    if not cropped_tracks:
        raise ValueError("No tracks overlap with requested crop range")
    return cropped_tracks


def _crop_gain_curve(
    *,
    curve: GainCurve,
    start_offset_sec: float,
    duration_sec: float,
) -> GainCurve:
    if curve.kind != "points_db":
        return GainCurve(
            kind=curve.kind,
            db=float(curve.db),
            db_start=float(curve.db_start),
            db_end=float(curve.db_end),
            points_db=[(float(t_sec), float(db)) for t_sec, db in curve.points_db],
            db_floor=float(curve.db_floor),
        )

    original_points = sorted(
        (float(t_sec), float(db))
        for t_sec, db in curve.points_db
    )
    if not original_points:
        return GainCurve(kind="points_db", points_db=[(0.0, 0.0), (float(duration_sec), 0.0)])

    def value_at(time_sec: float) -> float:
        if time_sec <= original_points[0][0]:
            return float(original_points[0][1])
        if time_sec >= original_points[-1][0]:
            return float(original_points[-1][1])

        for (left_t, left_db), (right_t, right_db) in zip(original_points, original_points[1:]):
            if left_t <= time_sec <= right_t:
                if right_t == left_t:
                    return float(right_db)
                alpha = (time_sec - left_t) / (right_t - left_t)
                return float(left_db + (right_db - left_db) * alpha)
        return float(original_points[-1][1])

    crop_start = float(start_offset_sec)
    crop_end = float(start_offset_sec + duration_sec)
    new_points: list[tuple[float, float]] = [(0.0, value_at(crop_start))]

    for point_t, point_db in original_points:
        if crop_start < point_t < crop_end:
            new_points.append((float(point_t - crop_start), float(point_db)))

    new_points.append((float(duration_sec), value_at(crop_end)))
    deduped_points: list[tuple[float, float]] = []
    for point_t, point_db in new_points:
        if deduped_points and abs(deduped_points[-1][0] - point_t) < 1e-6:
            deduped_points[-1] = (float(point_t), float(point_db))
        else:
            deduped_points.append((float(point_t), float(point_db)))

    return GainCurve(
        kind="points_db",
        points_db=deduped_points,
        db_floor=float(curve.db_floor),
    )


def _serialize_float_array(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float32).tolist()]


def _validate_group_banks(
    *,
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
    stems: Sequence[str],
) -> None:
    missing = [stem for stem in stems if stem not in group_banks]
    if missing:
        raise KeyError(f"Missing group banks for stems: {missing}")
    empty = [stem for stem in stems if len(group_banks[stem]) == 0]
    if empty:
        raise ValueError(f"Empty group banks for stems after filtering: {empty}")

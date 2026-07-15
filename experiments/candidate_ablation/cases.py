from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from experiments.common import (
    is_better_seed_result,
    seed_or_default_config_snapshot,
)
from experiments.search_pipeline_utils import (
    SearchArtifacts,
    SearchWindow,
    build_search_config_snapshot,
    is_recoverable_feature_extraction_error,
    run_ga_search_for_window,
)
from searching.candidate.candidate_generator import (
    DEFAULT_STEM_GROUP_CONFIGS,
    PairedStemGroupCandidate,
    StemGroupConfig,
    TransitionContext,
    TransitionWindow,
    build_windowed_group_candidate,
)

from .models import AblationResult, AblationSeedResult, aggregate_seed_results, failed_seed_result, seed_result_from_artifacts


def run_full_ablation(
    *,
    track_a,
    track_b,
    search_window: SearchWindow,
    hop: int,
    stems: Sequence[str],
    seeds: Sequence[int],
    output_dir: str | Path | None = None,
) -> AblationResult:
    condition_start = time.perf_counter()
    seed_results: list[AblationSeedResult] = []
    best_artifacts: SearchArtifacts | None = None
    for seed_index, seed in enumerate(seeds):
        try:
            seed_result, artifacts = _run_single_window_condition(
                name="full",
                mode="intro_outro",
                track_a=track_a,
                track_b=track_b,
                search_window=search_window,
                hop=hop,
                stems=stems,
                seed=int(seed),
                extra={
                    "mix_beats": int(search_window.mix_beats),
                    "a_mix_start_idx": int(search_window.a_mix_start_idx),
                    "a_mix_end_idx": int(search_window.a_mix_end_idx),
                    "b_mix_start_idx": int(search_window.b_mix_start_idx),
                    "b_mix_end_idx": int(search_window.b_mix_end_idx),
                },
            )
        except ValueError as exc:
            if not is_recoverable_feature_extraction_error(exc):
                raise
            seed_results.extend(
                _build_failed_seed_results(
                    seeds=seeds[seed_index:],
                    name="full",
                    mode="intro_outro",
                    status="input_validation_failed",
                    error_message=str(exc),
                    extra={
                        "mix_beats": int(search_window.mix_beats),
                    },
                )
            )
            break
        seed_results.append(seed_result)
        if is_better_seed_result(seed_result, best_artifacts):
            best_artifacts = artifacts

    condition_runtime_sec = time.perf_counter() - condition_start
    return aggregate_seed_results(
        name="full",
        mode="intro_outro",
        seed_results=seed_results,
        runtime_sec=condition_runtime_sec,
        config_snapshot=seed_or_default_config_snapshot(seed_results),
        ga_convergence_visualization=None,
        extra={"mix_beats": int(search_window.mix_beats)},
    )


def run_basic_swap_ablation(
    *,
    track_a,
    track_b,
    search_window: SearchWindow,
    hop: int,
    stems: Sequence[str],
    seeds: Sequence[int],
    output_dir: str | Path | None = None,
) -> AblationResult:
    def _basic_swap_only_filter(
        group_banks: dict[str, tuple[PairedStemGroupCandidate, ...]],
    ) -> dict[str, tuple[PairedStemGroupCandidate, ...]]:
        return build_basic_swap_group_banks_from_source_windows(
            mix_beats=search_window.mix_beats,
            hop=hop,
            stems=stems,
            source_group_banks=group_banks,
        )

    condition_start = time.perf_counter()
    seed_results: list[AblationSeedResult] = []
    best_artifacts: SearchArtifacts | None = None
    for seed_index, seed in enumerate(seeds):
        try:
            seed_result, artifacts = _run_single_window_condition(
                name="basic_swap_only",
                mode="intro_outro",
                track_a=track_a,
                track_b=track_b,
                search_window=search_window,
                hop=hop,
                stems=stems,
                seed=int(seed),
                group_bank_filter=_basic_swap_only_filter,
                extra={
                    "mix_beats": int(search_window.mix_beats),
                    "variants": {stem: ["basic_swap"] for stem in stems},
                },
            )
        except ValueError as exc:
            if not is_recoverable_feature_extraction_error(exc):
                raise
            seed_results.extend(
                _build_failed_seed_results(
                    seeds=seeds[seed_index:],
                    name="basic_swap_only",
                    mode="intro_outro",
                    status="input_validation_failed",
                    error_message=str(exc),
                    extra={
                        "mix_beats": int(search_window.mix_beats),
                        "variants": {stem: ["basic_swap"] for stem in stems},
                    },
                )
            )
            break
        seed_results.append(seed_result)
        if is_better_seed_result(seed_result, best_artifacts):
            best_artifacts = artifacts

    condition_runtime_sec = time.perf_counter() - condition_start
    return aggregate_seed_results(
        name="basic_swap_only",
        mode="intro_outro",
        seed_results=seed_results,
        runtime_sec=condition_runtime_sec,
        config_snapshot=seed_or_default_config_snapshot(seed_results),
        ga_convergence_visualization=None,
        extra={
            "mix_beats": int(search_window.mix_beats),
            "variants": {stem: ["basic_swap"] for stem in stems},
        },
    )


def run_fixed_window_ablation(
    *,
    track_a,
    track_b,
    search_window: SearchWindow,
    hop: int,
    stems: Sequence[str],
    seeds: Sequence[int],
    fixed_window_length_beats: int | None,
    fixed_window_start_beat: int,
    output_dir: str | Path | None = None,
) -> AblationResult:
    window_length_beats = (
        search_window.mix_beats
        if fixed_window_length_beats is None
        else int(fixed_window_length_beats)
    )

    def _fixed_window_filter(
        group_banks: dict[str, tuple[PairedStemGroupCandidate, ...]],
    ) -> dict[str, tuple[PairedStemGroupCandidate, ...]]:
        filtered: dict[str, tuple[PairedStemGroupCandidate, ...]] = {}
        for stem, bank in group_banks.items():
            filtered[stem] = tuple(
                candidate
                for candidate in bank
                if candidate.extras.get("window_length_beats") == window_length_beats
                and candidate.extras.get("window_start_beat") == fixed_window_start_beat
            )
        return filtered

    condition_start = time.perf_counter()
    seed_results: list[AblationSeedResult] = []
    best_artifacts: SearchArtifacts | None = None
    for seed_index, seed in enumerate(seeds):
        try:
            seed_result, artifacts = _run_single_window_condition(
                name="fixed_window",
                mode="intro_outro",
                track_a=track_a,
                track_b=track_b,
                search_window=search_window,
                hop=hop,
                stems=stems,
                seed=int(seed),
                group_bank_filter=_fixed_window_filter,
                extra={
                    "mix_beats": int(search_window.mix_beats),
                    "window_length_beats": int(window_length_beats),
                    "window_start_beat": int(fixed_window_start_beat),
                },
            )
        except ValueError as exc:
            if not is_recoverable_feature_extraction_error(exc):
                raise
            seed_results.extend(
                _build_failed_seed_results(
                    seeds=seeds[seed_index:],
                    name="fixed_window",
                    mode="intro_outro",
                    status="input_validation_failed",
                    error_message=str(exc),
                    extra={
                        "mix_beats": int(search_window.mix_beats),
                        "window_length_beats": int(window_length_beats),
                        "window_start_beat": int(fixed_window_start_beat),
                    },
                )
            )
            break
        seed_results.append(seed_result)
        if is_better_seed_result(seed_result, best_artifacts):
            best_artifacts = artifacts

    condition_runtime_sec = time.perf_counter() - condition_start
    return aggregate_seed_results(
        name="fixed_window",
        mode="intro_outro",
        seed_results=seed_results,
        runtime_sec=condition_runtime_sec,
        config_snapshot=seed_or_default_config_snapshot(seed_results),
        ga_convergence_visualization=None,
        extra={
            "mix_beats": int(search_window.mix_beats),
            "window_length_beats": int(window_length_beats),
            "window_start_beat": int(fixed_window_start_beat),
        },
    )


def _run_single_window_condition(
    *,
    name: str,
    mode: str,
    track_a,
    track_b,
    search_window: SearchWindow,
    hop: int,
    stems: Sequence[str],
    seed: int,
    group_bank_filter=None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[AblationSeedResult, SearchArtifacts]:
    seed_start = time.perf_counter()
    artifacts = run_ga_search_for_window(
        track_a=track_a,
        track_b=track_b,
        search_window=search_window,
        hop=hop,
        stems=stems,
        group_bank_filter=group_bank_filter,
        random_seed_override=int(seed),
    )
    seed_result = seed_result_from_artifacts(
        seed=int(seed),
        name=name,
        mode=mode,
        artifacts=artifacts,
        runtime_sec=float(time.perf_counter() - seed_start),
        config_snapshot=build_search_config_snapshot(
            hop=hop,
            stems=stems,
            group_banks=artifacts.group_banks,
            total_search_space=artifacts.total_search_space,
            extra_search_params={
                "mix_beats": int(search_window.mix_beats),
                "mode": str(mode),
            },
            random_seed_override=int(seed),
        ),
        extra=extra,
    )
    return seed_result, artifacts


def _build_failed_seed_results(
    *,
    seeds: Sequence[int],
    name: str,
    mode: str,
    status: str,
    error_message: str,
    extra: Mapping[str, Any] | None = None,
) -> list[AblationSeedResult]:
    return [
        failed_seed_result(
            seed=int(seed),
            name=name,
            mode=mode,
            status=status,
            runtime_sec=None,
            extra={
                **dict(extra or {}),
                "error_message": str(error_message),
            },
        )
        for seed in seeds
    ]


def build_basic_swap_group_banks_from_source_windows(
    *,
    mix_beats: int,
    hop: int,
    stems: Sequence[str],
    source_group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
) -> dict[str, tuple[PairedStemGroupCandidate, ...]]:
    context = TransitionContext(
        mix_beats=int(mix_beats),
        hop=int(hop),
        stems=tuple(stems),
    )
    basic_swap_banks: dict[str, tuple[PairedStemGroupCandidate, ...]] = {}

    for stem in stems:
        source_bank = tuple(source_group_banks.get(stem, ()))
        if not source_bank:
            basic_swap_banks[stem] = ()
            continue

        config = StemGroupConfig(
            min_gain_db=float(DEFAULT_STEM_GROUP_CONFIGS[stem].min_gain_db),
            max_gain_db=float(DEFAULT_STEM_GROUP_CONFIGS[stem].max_gain_db),
            variants=("basic_swap",),
        )
        windows: dict[tuple[int, int], TransitionWindow] = {}
        for candidate in source_bank:
            window_start_beat = candidate.extras.get("window_start_beat")
            window_length_beats = candidate.extras.get("window_length_beats")
            if window_start_beat is None or window_length_beats is None:
                continue
            key = (int(window_start_beat), int(window_length_beats))
            windows.setdefault(
                key,
                TransitionWindow(
                    start_beat=int(window_start_beat),
                    length_beats=int(window_length_beats),
                ),
            )

        basic_swap_banks[stem] = tuple(
            build_windowed_group_candidate(
                context=context,
                stem=stem,
                variant_name="basic_swap",
                config=config,
                window=window,
                a_anchors=((0.0, config.max_gain_db), (1.0, config.min_gain_db)),
                b_anchors=((0.0, config.min_gain_db), (1.0, config.max_gain_db)),
            )
            for _, window in sorted(windows.items())
        )

    return basic_swap_banks

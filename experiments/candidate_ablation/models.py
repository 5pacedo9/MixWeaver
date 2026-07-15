from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from experiments.common import mean_std, serialize_ga_convergence_history
from experiments.search_pipeline_utils import SearchArtifacts


@dataclass(frozen=True)
class AblationSeedResult:
    seed: int
    name: str
    mode: str
    status: str
    total_score: float | None
    total_penalty: float | None
    component_scores: dict[str, float]
    candidate_space_size: int
    runtime_sec: float | None
    config_snapshot: dict[str, Any]
    ga_convergence_history: list[dict[str, object]]
    extra: dict[str, Any]


@dataclass(frozen=True)
class AblationResult:
    name: str
    mode: str
    status: str
    total_score_mean: float | None
    total_score_std: float | None
    total_penalty_mean: float | None
    total_penalty_std: float | None
    component_scores_mean: dict[str, float]
    component_scores_std: dict[str, float]
    candidate_space_size: int
    runtime_sec: float | None
    config_snapshot: dict[str, Any]
    ga_convergence_visualization: str | None
    ga_convergence_history: list[dict[str, object]]
    seed_results: list[AblationSeedResult]
    extra: dict[str, Any]


def seed_result_from_artifacts(
    *,
    seed: int,
    name: str,
    mode: str,
    artifacts: SearchArtifacts,
    runtime_sec: float | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> AblationSeedResult:
    result = artifacts.result
    if result.best_candidate is None or result.best_soft_result is None:
        return AblationSeedResult(
            seed=int(seed),
            name=name,
            mode=mode,
            status="no_feasible_candidate",
            total_score=None,
            total_penalty=None,
            component_scores={},
            candidate_space_size=int(artifacts.total_search_space),
            runtime_sec=None if runtime_sec is None else float(runtime_sec),
            config_snapshot=dict(config_snapshot or {}),
            ga_convergence_history=serialize_ga_convergence_history(result.convergence_history),
            extra=dict(extra or {}),
        )

    return AblationSeedResult(
        seed=int(seed),
        name=name,
        mode=mode,
        status="ok",
        total_score=float(result.best_soft_result.total_score),
        total_penalty=float(result.best_soft_result.total_penalty),
        component_scores={
            key: float(value)
            for key, value in result.best_soft_result.component_penalties.items()
        },
        candidate_space_size=int(artifacts.total_search_space),
        runtime_sec=None if runtime_sec is None else float(runtime_sec),
        config_snapshot=dict(config_snapshot or {}),
        ga_convergence_history=serialize_ga_convergence_history(result.convergence_history),
        extra={
            **dict(extra or {}),
            "best_candidate_id": result.best_candidate.candidate_id,
            "evaluated_candidates": int(result.evaluated_candidates),
            "feasible_candidates": int(result.feasible_candidates),
            "generations_completed": int(result.generations_completed),
        },
    )


def failed_seed_result(
    *,
    seed: int,
    name: str,
    mode: str,
    status: str,
    runtime_sec: float | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    candidate_space_size: int = 0,
) -> AblationSeedResult:
    return AblationSeedResult(
        seed=int(seed),
        name=name,
        mode=mode,
        status=str(status),
        total_score=None,
        total_penalty=None,
        component_scores={},
        candidate_space_size=int(candidate_space_size),
        runtime_sec=None if runtime_sec is None else float(runtime_sec),
        config_snapshot=dict(config_snapshot or {}),
        ga_convergence_history=[],
        extra=dict(extra or {}),
    )


def aggregate_seed_results(
    *,
    name: str,
    mode: str,
    seed_results: Sequence[AblationSeedResult],
    runtime_sec: float | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    ga_convergence_visualization: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> AblationResult:
    feasible_seed_results = [seed_result for seed_result in seed_results if seed_result.total_score is not None]

    total_score_mean, total_score_std = mean_std(
        [float(seed_result.total_score) for seed_result in feasible_seed_results if seed_result.total_score is not None]
    )
    total_penalty_mean, total_penalty_std = mean_std(
        [float(seed_result.total_penalty) for seed_result in feasible_seed_results if seed_result.total_penalty is not None]
    )

    component_names = sorted(
        {
            component_name
            for seed_result in feasible_seed_results
            for component_name in seed_result.component_scores.keys()
        }
    )
    component_scores_mean: dict[str, float] = {}
    component_scores_std: dict[str, float] = {}
    for component_name in component_names:
        mean_value, std_value = mean_std(
            [
                float(seed_result.component_scores[component_name])
                for seed_result in feasible_seed_results
                if component_name in seed_result.component_scores
            ]
        )
        if mean_value is not None and std_value is not None:
            component_scores_mean[component_name] = mean_value
            component_scores_std[component_name] = std_value

    candidate_space_size = 0
    if seed_results:
        candidate_space_size = int(seed_results[0].candidate_space_size)
    best_seed_result = None
    if feasible_seed_results:
        best_seed_result = max(feasible_seed_results, key=lambda seed_result: float(seed_result.total_score))

    return AblationResult(
        name=name,
        mode=mode,
        status="ok" if feasible_seed_results else "no_feasible_candidate",
        total_score_mean=total_score_mean,
        total_score_std=total_score_std,
        total_penalty_mean=total_penalty_mean,
        total_penalty_std=total_penalty_std,
        component_scores_mean=component_scores_mean,
        component_scores_std=component_scores_std,
        candidate_space_size=int(candidate_space_size),
        runtime_sec=None if runtime_sec is None else float(runtime_sec),
        config_snapshot=dict(config_snapshot or {}),
        ga_convergence_visualization=ga_convergence_visualization,
        ga_convergence_history=(
            []
            if best_seed_result is None
            else list(best_seed_result.ga_convergence_history)
        ),
        seed_results=list(seed_results),
        extra={
            **dict(extra or {}),
            "num_seeds": int(len(seed_results)),
            "num_successful_seeds": int(len(feasible_seed_results)),
        },
    )

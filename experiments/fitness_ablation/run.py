from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

from experiments.candidate_ablation.models import (
    AblationResult,
    AblationSeedResult,
    aggregate_seed_results,
    failed_seed_result,
    seed_result_from_artifacts,
)
from experiments.analysis_exports import build_ablation_analysis_rows, write_csv_rows
from experiments.batch_visualization import save_batch_result_visualizations
from experiments.common import (
    config_values_match,
    find_best_seed_result,
    is_better_seed_result,
    load_pair_result_from_resume_or_jobs,
    mean_std,
    prune_pair_dependent_search_snapshot,
    resolve_batch_run_dir,
    run_parallel_batch_jobs,
    scan_resumable_pairs,
    seed_or_default_config_snapshot,
    serialize_ablation_result,
    serialize_search_window,
    serialize_track_summary,
)
from experiments.data.exp_data import DEFAULT_SONG_PAIR_MANIFEST, SongPairSpec, load_song_pair_manifest
from experiments.fitness_ablation.config import (
    COPY_SOURCE_TRACKS_TO_RUN_DIR,
    DEFAULT_CONDITIONS,
    DEFAULT_SEEDS,
    HOP,
    MIX_CROP_PADDING_SEC,
    OUTPUT_ROOT_DIR,
    STEMS,
)
from experiments.fitness_ablation.reporting import export_fitness_ablation_report_tables
from experiments.fitness_ablation.visualization import save_fitness_ablation_visualizations
from experiments.search_pipeline_utils import (
    build_search_config_snapshot,
    build_intro_outro_search_window,
    is_recoverable_feature_extraction_error,
    prepare_tracks_for_search,
    render_search_result,
    save_ga_convergence_history_visualization,
    run_ga_search_for_window,
)
from searching.scoring import SOFT_RULES, evaluate_soft_scoring
from tools import create_run_output_dir, resolve_named_output_dir_path

COMPARISON_SCORE_FIELD = "full_rescored_total_score"
REFERENCE_SEARCH_SCORE_FIELD = "search_total_score"
FULL_SOFT_RULES = tuple(SOFT_RULES.keys())


def run_fitness_ablation(
    *,
    track_a_path: str,
    track_b_path: str,
    output_root_dir: str | Path = OUTPUT_ROOT_DIR,
    copy_sources: bool = COPY_SOURCE_TRACKS_TO_RUN_DIR,
    hop: int = HOP,
    stems: Sequence[str] = STEMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[Mapping[str, object]] = DEFAULT_CONDITIONS,
    render_full_result: bool = False,
    mix_crop_padding_sec: float = MIX_CROP_PADDING_SEC,
    run_dir_name: str | None = None,
    allow_existing_run_dir: bool = False,
    dj_root: str | Path | None = None,
    analysis_root: str | Path | None = None,
    stems_root: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    experiment_start = time.perf_counter()
    normalized_conditions = [_normalize_condition(condition) for condition in conditions]
    run_dir = create_run_output_dir(
        output_root_dir=Path(output_root_dir),
        experiment_name="fitness_ablation",
        run_name=run_dir_name,
        exist_ok=bool(allow_existing_run_dir),
    )
    print("run_output_dir:", run_dir)
    print("step 1/4: preparing tracks and shared analysis...")

    track_a, track_b = prepare_tracks_for_search(
        track_a_path=track_a_path,
        track_b_path=track_b_path,
        run_dir=run_dir,
        copy_sources=copy_sources,
        stems=stems,
        dj_root=dj_root,
        analysis_root=analysis_root,
        stems_root=stems_root,
        device=device,
    )
    intro_outro_window = build_intro_outro_search_window(track_a=track_a, track_b=track_b)
    pair_run_config = _build_fitness_pair_run_config(
        track_a_path=track_a_path,
        track_b_path=track_b_path,
        copy_sources=copy_sources,
        hop=hop,
        stems=stems,
        seeds=seeds,
        conditions=normalized_conditions,
        render_full_result=render_full_result,
        mix_crop_padding_sec=mix_crop_padding_sec,
        dj_root=dj_root,
        analysis_root=analysis_root,
        stems_root=stems_root,
        device=device,
    )

    print("step 2/4: running fitness ablations...")
    results: list[AblationResult] = []
    for condition in normalized_conditions:
        print(f"  - {condition['name']}")
        results.append(
            _run_condition(
                track_a=track_a,
                track_b=track_b,
                search_window=intro_outro_window,
                hop=hop,
                stems=stems,
                seeds=seeds,
                condition=condition,
                output_dir=run_dir,
            )
        )

    serialized_results = [_serialize_fitness_ablation_result(result) for result in results]
    summary = {
        "experiment_name": "fitness_ablation",
        "track_a_path": track_a.file_path,
        "track_b_path": track_b.file_path,
        "run_dir": str(run_dir),
        "runtime_sec": float(time.perf_counter() - experiment_start),
        "run_status": "running",
        "pair_run_config": pair_run_config,
        "experiment_config": {
            "copy_sources": bool(copy_sources),
            "hop": int(hop),
            "stems": [str(stem) for stem in stems],
            "seeds": [int(seed) for seed in seeds],
            "conditions": normalized_conditions,
            "comparison_score_field": COMPARISON_SCORE_FIELD,
            "reference_search_score_field": REFERENCE_SEARCH_SCORE_FIELD,
            "best_seed_selection_score_field": REFERENCE_SEARCH_SCORE_FIELD,
        },
        "config_snapshot": build_search_config_snapshot(
            hop=hop,
            stems=stems,
            extra_search_params={
                "conditions": normalized_conditions,
                "mix_crop_padding_sec": float(mix_crop_padding_sec),
            },
        ),
        "track_a": serialize_track_summary(track_a),
        "track_b": serialize_track_summary(track_b),
        "intro_outro_window": serialize_search_window(intro_outro_window),
        "results": serialized_results,
        "results_by_name": {
            result["name"]: result
            for result in serialized_results
        },
        "visualizations": {},
        "ga_convergence_visualizations": {},
        "rendered_full_result": None,
    }

    analysis_csv_path = write_csv_rows(
        output_path=Path(run_dir) / "fitness_ablation_analysis.csv",
        rows=build_ablation_analysis_rows(summary),
        metadata={
            "source_run_dir": str(run_dir),
            "score_scope": "condition",
            "seed_aggregation": "seed_aggregated",
        },
    )
    summary["analysis_exports"] = {
        "analysis_csv": analysis_csv_path,
    }

    output_path = run_dir / "fitness_ablation_results.json"
    print("step 3/5: writing summary json..." if render_full_result else "step 3/4: writing summary json...")
    summary["run_status"] = "completed"
    _write_json_summary(output_path=output_path, summary=summary)

    print("step 4/5: saving ablation visualizations..." if render_full_result else "step 4/4: saving ablation visualizations...")
    summary["visualizations"] = save_fitness_ablation_visualizations(
        run_dir=run_dir,
        results=results,
    )
    summary["ga_convergence_visualizations"] = _save_result_ga_convergence_visualizations(
        run_dir=run_dir,
        results=results,
        summary=summary,
    )

    if render_full_result:
        full_result = next((result for result in results if result.name == "full"), None)
        best_seed_result = None if full_result is None else find_best_seed_result(full_result.seed_results)
        if best_seed_result is not None:
            print("step 5/5: rendering best full-result mix...")
            best_full_artifacts = run_ga_search_for_window(
                track_a=track_a,
                track_b=track_b,
                search_window=intro_outro_window,
                hop=hop,
                stems=stems,
                soft_enabled_rules=_enabled_soft_rules(()),
                random_seed_override=int(best_seed_result.seed),
            )
            summary["rendered_full_result"] = render_search_result(
                track_a=track_a,
                track_b=track_b,
                search_window=intro_outro_window,
                artifacts=best_full_artifacts,
                output_dir=run_dir,
                output_prefix="full",
                mix_crop_padding_sec=float(mix_crop_padding_sec),
            )

    _write_json_summary(output_path=output_path, summary=summary)
    print("fitness_ablation_results:", output_path)
    return summary


def run_fitness_ablation_from_manifest(
    *,
    manifest_path: str | Path = DEFAULT_SONG_PAIR_MANIFEST,
    output_root_dir: str | Path = OUTPUT_ROOT_DIR,
    copy_sources: bool = COPY_SOURCE_TRACKS_TO_RUN_DIR,
    hop: int = HOP,
    stems: Sequence[str] = STEMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    conditions: Sequence[Mapping[str, object]] = DEFAULT_CONDITIONS,
    render_full_result: bool = False,
    mix_crop_padding_sec: float = MIX_CROP_PADDING_SEC,
    pair_ids: Sequence[str] | None = None,
    max_workers: int = 1,
    resume_run_dir: str | Path | None = None,
    dj_root: str | Path | None = None,
    analysis_root: str | Path | None = None,
    stems_root: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    experiment_start = time.perf_counter()
    manifest = load_song_pair_manifest(manifest_path)
    selected_pairs = _select_manifest_pairs(manifest.pairs, pair_ids=pair_ids)
    if not selected_pairs:
        raise ValueError(
            "No enabled song pairs selected from manifest. "
            "Check 'enabled' flags or pass pair_ids explicitly."
        )

    normalized_conditions = [_normalize_condition(condition) for condition in conditions]
    batch_run_dir = resolve_batch_run_dir(
        output_root_dir=Path(output_root_dir),
        experiment_name="fitness_ablation_batch",
        create_run_dir=create_run_output_dir,
        resume_run_dir=resume_run_dir,
        allowed_experiment_names=("fitness_ablation_batch", "fitness_ablation"),
    )
    print("batch_run_output_dir:", batch_run_dir)
    print(
        f"{'resuming' if resume_run_dir is not None else 'running'} fitness ablation for "
        f"{len(selected_pairs)} pairs from manifest..."
    )

    resumed_pair_summaries, pending_pairs = scan_resumable_pairs(
        selected_pairs=selected_pairs,
        result_path_getter=lambda pair: _fitness_summary_json_path(
            batch_run_dir=batch_run_dir,
            pair_id=pair.pair_id,
        ),
        load_result=_load_summary_json,
        build_expected_config=lambda pair: _build_fitness_pair_run_config(
            track_a_path=pair.track_a_path,
            track_b_path=pair.track_b_path,
            copy_sources=copy_sources,
            hop=hop,
            stems=stems,
            seeds=seeds,
            conditions=normalized_conditions,
            render_full_result=render_full_result,
            mix_crop_padding_sec=mix_crop_padding_sec,
            dj_root=dj_root,
            analysis_root=analysis_root,
            stems_root=stems_root,
            device=device,
        ),
        is_resumable=lambda result_payload, expected_config: _is_resumable_fitness_summary(
            summary=result_payload,
            expected_config=expected_config,
        ),
        invalid_result_label="summary",
        pair_run_dir_getter=lambda pair: _fitness_pair_run_dir_path(
            batch_run_dir=batch_run_dir,
            pair_id=pair.pair_id,
        ),
    )
    print(
        f"fitness resume summary: reused={len(resumed_pair_summaries)} "
        f"pending={len(pending_pairs)}"
    )

    batch_analysis_rows: list[dict[str, object]] = []
    pair_job_results = (
        run_parallel_batch_jobs(
            jobs=[
                {
                    "pair": pair,
                    "batch_run_dir": str(batch_run_dir),
                    "copy_sources": bool(copy_sources),
                    "hop": int(hop),
                    "stems": [str(stem) for stem in stems],
                    "seeds": [int(seed) for seed in seeds],
                    "conditions": normalized_conditions,
                    "render_full_result": bool(render_full_result),
                    "mix_crop_padding_sec": float(mix_crop_padding_sec),
                    "reuse_run_dir": bool(resume_run_dir is not None),
                    "dj_root": None if dj_root is None else str(dj_root),
                    "analysis_root": None if analysis_root is None else str(analysis_root),
                    "stems_root": None if stems_root is None else str(stems_root),
                    "device": str(device),
                }
                for pair in pending_pairs
            ],
            worker=_run_fitness_ablation_manifest_job,
            max_workers=int(max_workers),
            progress_label="completed",
            job_name_getter=lambda job: job["pair"].pair_id,
            continue_on_error=True,
        )
        if pending_pairs
        else []
    )
    pending_results_by_pair_id = {
        str(job_result["job_name"]): job_result
        for job_result in pair_job_results
    }

    pair_results: list[dict[str, object]] = []
    failed_pairs: list[dict[str, object]] = []
    successful_pair_summaries: list[dict[str, object]] = []
    for pair in selected_pairs:
        pair_summary, result_origin, failure_payload = load_pair_result_from_resume_or_jobs(
            pair=pair,
            resumed_results_by_pair_id=resumed_pair_summaries,
            pending_results_by_pair_id=pending_results_by_pair_id,
            load_result_from_job=lambda job_result: _load_summary_json(job_result["result"]["summary_json"]),
        )
        if failure_payload is not None or pair_summary is None or result_origin is None:
            failed_pairs.append(failure_payload or {"pair_id": pair.pair_id})
            continue
        successful_pair_summaries.append(pair_summary)
        pair_run_dir = Path(str(pair_summary["run_dir"]))
        pair_results.append(
            {
                "pair_id": pair.pair_id,
                "track_a_path": pair.track_a_path,
                "track_b_path": pair.track_b_path,
                "notes": pair.notes,
                "tags": list(pair.tags),
                "run_dir": str(pair_run_dir),
                "summary_json": str(pair_run_dir / "fitness_ablation_results.json"),
                "result_origin": result_origin,
                "best_full_total_score": _extract_named_best_score(
                    pair_summary,
                    result_name="full",
                ),
                "best_full_search_total_score": _extract_named_best_score(
                    pair_summary,
                    result_name="full",
                    field_name="best_seed_search_total_score",
                ),
                "best_full_rescored_total_score": _extract_named_best_score(
                    pair_summary,
                    result_name="full",
                    field_name="best_seed_full_rescored_total_score",
                ),
            }
        )
        batch_analysis_rows.extend(
            build_ablation_analysis_rows(
                pair_summary,
                pair_context={
                    "pair_id": pair.pair_id,
                    "notes": pair.notes,
                    "tags": list(pair.tags),
                },
            )
        )

    summary = {
        "experiment_name": "fitness_ablation_batch",
        "manifest_path": str(Path(manifest.manifest_path)),
        "dataset_name": manifest.dataset_name,
        "dataset_description": manifest.description,
        "run_dir": str(batch_run_dir),
        "runtime_sec": float(time.perf_counter() - experiment_start),
        "experiment_config": {
            "copy_sources": bool(copy_sources),
            "hop": int(hop),
            "stems": [str(stem) for stem in stems],
            "seeds": [int(seed) for seed in seeds],
            "conditions": normalized_conditions,
            "render_full_result": bool(render_full_result),
            "mix_crop_padding_sec": float(mix_crop_padding_sec),
            "max_workers": int(max_workers),
            "pair_ids_override": None if pair_ids is None else [str(pair_id) for pair_id in pair_ids],
            "resume_run_dir": None if resume_run_dir is None else str(Path(resume_run_dir)),
            "dj_root": None if dj_root is None else str(dj_root),
            "analysis_root": None if analysis_root is None else str(analysis_root),
            "stems_root": None if stems_root is None else str(stems_root),
            "device": str(device),
        },
        "config_snapshot": _build_batch_config_snapshot(successful_pair_summaries),
        "selection_summary": {
            "selected_pair_count": int(len(selected_pairs)),
            "successful_pair_count": int(len(pair_results)),
            "failed_pair_count": int(len(failed_pairs)),
            "resumed_pair_count": int(len(resumed_pair_summaries)),
            "pending_pair_count": int(len(pending_pairs)),
            "selected_pair_ids": [pair.pair_id for pair in selected_pairs],
            "comparison_score_field": COMPARISON_SCORE_FIELD,
            "reference_search_score_field": REFERENCE_SEARCH_SCORE_FIELD,
            "best_seed_selection_score_field": REFERENCE_SEARCH_SCORE_FIELD,
        },
        "pair_results": pair_results,
        "failed_pairs": failed_pairs,
    }

    seed_aggregated_analysis_csv_path = write_csv_rows(
        output_path=Path(batch_run_dir) / "fitness_ablation_seed_aggregated_analysis.csv",
        rows=batch_analysis_rows,
        metadata={
            "source_run_dir": str(batch_run_dir),
            "score_scope": "pair_condition",
            "seed_aggregation": "seed_aggregated",
        },
    )
    report_exports = export_fitness_ablation_report_tables(
        summaries=successful_pair_summaries,
        pair_contexts=[
            {
                "pair_id": pair_result["pair_id"],
                "notes": pair_result["notes"],
                "tags": pair_result["tags"],
            }
            for pair_result in pair_results
        ],
        output_dir=batch_run_dir,
    )
    summary["analysis_exports"] = {
        "seed_aggregated_analysis_csv": seed_aggregated_analysis_csv_path,
        **report_exports,
    }
    output_path = Path(batch_run_dir) / "fitness_ablation_batch_results.json"
    summary["run_status"] = "running"
    _write_json_summary(output_path=output_path, summary=summary)
    summary["batch_visualizations"] = save_batch_result_visualizations(
        batch_summary=summary,
        output_dir=batch_run_dir,
    )
    summary["run_status"] = "completed"
    _write_json_summary(output_path=output_path, summary=summary)
    print("fitness_ablation_batch_results:", output_path)
    return summary


def _run_condition(
    *,
    track_a,
    track_b,
    search_window,
    hop: int,
    stems: Sequence[str],
    seeds: Sequence[int],
    condition: Mapping[str, object],
    output_dir: str | Path | None = None,
) -> AblationResult:
    condition_start = time.perf_counter()
    disabled_rules = tuple(str(rule) for rule in condition["disabled_rules"])
    enabled_rules = _enabled_soft_rules(disabled_rules)
    seed_results: list[AblationSeedResult] = []
    best_artifacts = None

    for seed_index, seed in enumerate(seeds):
        seed_start = time.perf_counter()
        try:
            artifacts = run_ga_search_for_window(
                track_a=track_a,
                track_b=track_b,
                search_window=search_window,
                hop=hop,
                stems=stems,
                soft_enabled_rules=enabled_rules,
                random_seed_override=int(seed),
            )
        except ValueError as exc:
            if not is_recoverable_feature_extraction_error(exc):
                raise
            seed_results.extend(
                _build_failed_seed_results(
                    seeds=seeds[seed_index:],
                    name=str(condition["name"]),
                    mode="intro_outro",
                    status="input_validation_failed",
                    error_message=str(exc),
                    extra={
                        "mix_beats": int(search_window.mix_beats),
                        "disabled_rules": list(disabled_rules),
                        "enabled_rules": list(enabled_rules),
                    },
                )
            )
            break
        seed_result = _build_fitness_seed_result(
            seed=int(seed),
            name=str(condition["name"]),
            mode="intro_outro",
            artifacts=artifacts,
            runtime_sec=float(time.perf_counter() - seed_start),
            config_snapshot=build_search_config_snapshot(
                hop=hop,
                stems=stems,
                soft_enabled_rules=enabled_rules,
                group_banks=artifacts.group_banks,
                total_search_space=artifacts.total_search_space,
                extra_search_params={
                    "mix_beats": int(search_window.mix_beats),
                    "disabled_rules": list(disabled_rules),
                },
                random_seed_override=int(seed),
            ),
            extra={
                "mix_beats": int(search_window.mix_beats),
                "disabled_rules": list(disabled_rules),
                "enabled_rules": list(enabled_rules),
            },
        )
        seed_results.append(seed_result)
        if is_better_seed_result(seed_result, best_artifacts):
            best_artifacts = artifacts

    return aggregate_seed_results(
        name=str(condition["name"]),
        mode="intro_outro",
        seed_results=seed_results,
        runtime_sec=float(time.perf_counter() - condition_start),
        config_snapshot=seed_or_default_config_snapshot(seed_results),
        ga_convergence_visualization=None,
        extra={
            "mix_beats": int(search_window.mix_beats),
            "disabled_rules": list(disabled_rules),
            "enabled_rules": list(enabled_rules),
        },
    )


def _enabled_soft_rules(disabled_rules: Sequence[str]) -> tuple[str, ...]:
    disabled = set(disabled_rules)
    unknown = sorted(disabled - set(SOFT_RULES.keys()))
    if unknown:
        raise KeyError(f"Unknown soft scoring rules in fitness ablation: {unknown}")
    return tuple(rule_name for rule_name in SOFT_RULES.keys() if rule_name not in disabled)


def _normalize_condition(condition: Mapping[str, object]) -> dict[str, object]:
    if "name" not in condition:
        raise KeyError("Fitness ablation condition requires 'name'")
    disabled_rules = tuple(str(rule) for rule in condition.get("disabled_rules", ()))
    return {
        "name": str(condition["name"]),
        "disabled_rules": list(disabled_rules),
    }


def _select_manifest_pairs(
    pairs,
    *,
    pair_ids: Sequence[str] | None,
):
    enabled_pairs = [pair for pair in pairs if pair.enabled]
    if pair_ids is None:
        return enabled_pairs
    pair_id_set = {str(pair_id) for pair_id in pair_ids}
    return [pair for pair in enabled_pairs if pair.pair_id in pair_id_set]


def _run_fitness_ablation_manifest_job(job: dict[str, object]) -> dict[str, object]:
    pair = job["pair"]
    if not isinstance(pair, SongPairSpec):
        raise TypeError(f"Expected SongPairSpec job payload, got {type(pair).__name__}")
    summary = run_fitness_ablation(
        track_a_path=pair.track_a_path,
        track_b_path=pair.track_b_path,
        output_root_dir=str(job["batch_run_dir"]),
        copy_sources=bool(job["copy_sources"]),
        hop=int(job["hop"]),
        stems=tuple(str(stem) for stem in job["stems"]),
        seeds=tuple(int(seed) for seed in job["seeds"]),
        conditions=tuple(dict(condition) for condition in job["conditions"]),
        render_full_result=bool(job["render_full_result"]),
        mix_crop_padding_sec=float(job["mix_crop_padding_sec"]),
        run_dir_name=pair.pair_id,
        allow_existing_run_dir=bool(job.get("reuse_run_dir", False)),
        dj_root=job.get("dj_root"),
        analysis_root=job.get("analysis_root"),
        stems_root=job.get("stems_root"),
        device=str(job["device"]),
    )
    pair_run_dir = Path(str(summary["run_dir"]))
    return {
        "pair_id": pair.pair_id,
        "run_dir": str(pair_run_dir),
        "summary_json": str(pair_run_dir / "fitness_ablation_results.json"),
    }


def _load_summary_json(summary_json_path: str | Path) -> dict[str, object]:
    with Path(summary_json_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_fitness_pair_run_config(
    *,
    track_a_path: str,
    track_b_path: str,
    copy_sources: bool,
    hop: int,
    stems: Sequence[str],
    seeds: Sequence[int],
    conditions: Sequence[Mapping[str, object]],
    render_full_result: bool,
    mix_crop_padding_sec: float,
    dj_root: str | Path | None,
    analysis_root: str | Path | None,
    stems_root: str | Path | None,
    device: str,
) -> dict[str, object]:
    return {
        "track_a_path": str(track_a_path),
        "track_b_path": str(track_b_path),
        "copy_sources": bool(copy_sources),
        "hop": int(hop),
        "stems": [str(stem) for stem in stems],
        "seeds": [int(seed) for seed in seeds],
        "conditions": [dict(condition) for condition in conditions],
        "render_full_result": bool(render_full_result),
        "mix_crop_padding_sec": float(mix_crop_padding_sec),
        "dj_root": None if dj_root is None else str(dj_root),
        "analysis_root": None if analysis_root is None else str(analysis_root),
        "stems_root": None if stems_root is None else str(stems_root),
        "device": str(device),
        "comparison_score_field": COMPARISON_SCORE_FIELD,
        "reference_search_score_field": REFERENCE_SEARCH_SCORE_FIELD,
        "best_seed_selection_score_field": REFERENCE_SEARCH_SCORE_FIELD,
    }


def _fitness_summary_json_path(*, batch_run_dir: Path, pair_id: str) -> Path:
    return _fitness_pair_run_dir_path(
        batch_run_dir=batch_run_dir,
        pair_id=pair_id,
    ) / "fitness_ablation_results.json"


def _fitness_pair_run_dir_path(*, batch_run_dir: Path, pair_id: str) -> Path:
    return resolve_named_output_dir_path(
        output_root_dir=batch_run_dir,
        run_name=str(pair_id),
    )


def _is_resumable_fitness_summary(
    *,
    summary: Mapping[str, object],
    expected_config: Mapping[str, object],
) -> bool:
    if str(summary.get("experiment_name")) != "fitness_ablation":
        return False
    if str(summary.get("run_status")) != "completed":
        return False
    saved_config = summary.get("pair_run_config")
    if not isinstance(saved_config, Mapping):
        return False
    return config_values_match(expected_config, saved_config)


def _build_batch_config_snapshot(
    pair_summaries: Sequence[dict[str, object]],
) -> dict[str, object]:
    if not pair_summaries:
        return {}
    first_snapshot = pair_summaries[0].get("config_snapshot", {})
    if not isinstance(first_snapshot, dict):
        return {}
    return prune_pair_dependent_search_snapshot(first_snapshot)


def _extract_named_best_score(
    summary: dict[str, object],
    *,
    result_name: str,
    field_name: str = "best_seed_total_score",
) -> float | None:
    results_by_name = summary.get("results_by_name", {})
    if not isinstance(results_by_name, dict):
        return None
    result = results_by_name.get(result_name)
    if not isinstance(result, dict):
        return None
    summary_block = result.get("summary")
    if not isinstance(summary_block, dict):
        return None
    value = summary_block.get(field_name)
    return None if value is None else float(value)


def _build_fitness_seed_result(
    *,
    seed: int,
    name: str,
    mode: str,
    artifacts,
    runtime_sec: float | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> AblationSeedResult:
    seed_result = seed_result_from_artifacts(
        seed=seed,
        name=name,
        mode=mode,
        artifacts=artifacts,
        runtime_sec=runtime_sec,
        config_snapshot=config_snapshot,
        extra=extra,
    )
    full_rescored_result = None
    if artifacts.result.best_transition_spec is not None:
        full_rescored_result = evaluate_soft_scoring(
            artifacts.result.best_transition_spec,
            enabled_rules=FULL_SOFT_RULES,
        )
    return replace(
        seed_result,
        extra={
            **dict(seed_result.extra),
            "search_total_score": (
                None
                if seed_result.total_score is None
                else float(seed_result.total_score)
            ),
            "search_total_penalty": (
                None
                if seed_result.total_penalty is None
                else float(seed_result.total_penalty)
            ),
            "search_component_scores": {
                str(key): float(value)
                for key, value in seed_result.component_scores.items()
            },
            "full_rescored_total_score": (
                None
                if full_rescored_result is None
                else float(full_rescored_result.total_score)
            ),
            "full_rescored_total_penalty": (
                None
                if full_rescored_result is None
                else float(full_rescored_result.total_penalty)
            ),
            "full_rescored_component_scores": (
                {}
                if full_rescored_result is None
                else {
                    str(key): float(value)
                    for key, value in full_rescored_result.component_penalties.items()
                }
            ),
            "full_rescored_enabled_rules": list(FULL_SOFT_RULES),
        },
    )


def _serialize_fitness_ablation_result(result: AblationResult) -> dict[str, object]:
    result_dict = serialize_ablation_result(result)
    seed_results = result_dict.get("seed_results", [])
    if not isinstance(seed_results, list):
        seed_results = []
        result_dict["seed_results"] = seed_results

    for seed_result in seed_results:
        if not isinstance(seed_result, dict):
            continue
        extra = seed_result.get("extra", {})
        seed_result["search_total_score"] = seed_result.get("total_score")
        seed_result["search_total_penalty"] = seed_result.get("total_penalty")
        seed_result["search_component_scores"] = (
            dict(seed_result["component_scores"])
            if isinstance(seed_result.get("component_scores"), Mapping)
            else {}
        )
        seed_result["full_rescored_total_score"] = (
            None
            if not isinstance(extra, Mapping)
            else extra.get("full_rescored_total_score")
        )
        seed_result["full_rescored_total_penalty"] = (
            None
            if not isinstance(extra, Mapping)
            else extra.get("full_rescored_total_penalty")
        )
        seed_result["full_rescored_component_scores"] = (
            {}
            if not isinstance(extra, Mapping) or not isinstance(extra.get("full_rescored_component_scores"), Mapping)
            else dict(extra["full_rescored_component_scores"])
        )

    search_total_score_mean = result_dict.get("total_score_mean")
    search_total_score_std = result_dict.get("total_score_std")
    search_total_penalty_mean = result_dict.get("total_penalty_mean")
    search_total_penalty_std = result_dict.get("total_penalty_std")
    search_component_scores_mean = (
        dict(result_dict["component_scores_mean"])
        if isinstance(result_dict.get("component_scores_mean"), Mapping)
        else {}
    )
    search_component_scores_std = (
        dict(result_dict["component_scores_std"])
        if isinstance(result_dict.get("component_scores_std"), Mapping)
        else {}
    )

    full_total_score_mean, full_total_score_std = _mean_std_from_seed_results(
        seed_results,
        field_name="full_rescored_total_score",
    )
    full_total_penalty_mean, full_total_penalty_std = _mean_std_from_seed_results(
        seed_results,
        field_name="full_rescored_total_penalty",
    )
    full_component_scores_mean, full_component_scores_std = _component_stats_from_seed_results(
        seed_results,
        component_field_name="full_rescored_component_scores",
    )

    result_dict["search_total_score_mean"] = search_total_score_mean
    result_dict["search_total_score_std"] = search_total_score_std
    result_dict["search_total_penalty_mean"] = search_total_penalty_mean
    result_dict["search_total_penalty_std"] = search_total_penalty_std
    result_dict["search_component_scores_mean"] = search_component_scores_mean
    result_dict["search_component_scores_std"] = search_component_scores_std
    result_dict["full_rescored_total_score_mean"] = full_total_score_mean
    result_dict["full_rescored_total_score_std"] = full_total_score_std
    result_dict["full_rescored_total_penalty_mean"] = full_total_penalty_mean
    result_dict["full_rescored_total_penalty_std"] = full_total_penalty_std
    result_dict["full_rescored_component_scores_mean"] = full_component_scores_mean
    result_dict["full_rescored_component_scores_std"] = full_component_scores_std
    result_dict["comparison_score_field"] = COMPARISON_SCORE_FIELD
    result_dict["reference_search_score_field"] = REFERENCE_SEARCH_SCORE_FIELD

    result_dict["total_score_mean"] = full_total_score_mean
    result_dict["total_score_std"] = full_total_score_std
    result_dict["total_penalty_mean"] = full_total_penalty_mean
    result_dict["total_penalty_std"] = full_total_penalty_std
    result_dict["component_scores_mean"] = full_component_scores_mean
    result_dict["component_scores_std"] = full_component_scores_std

    summary_block = result_dict.get("summary", {})
    if isinstance(summary_block, dict):
        summary_block["best_seed_search_total_score"] = summary_block.get("best_seed_total_score")
        summary_block["best_seed_search_total_penalty"] = summary_block.get("best_seed_total_penalty")
        best_seed_result = _find_serialized_seed_result(seed_results, summary_block.get("best_seed"))
        best_seed_full_scores = _extract_component_mapping(
            best_seed_result,
            field_name="full_rescored_component_scores",
        )
        best_seed_search_scores = _extract_component_mapping(
            best_seed_result,
            field_name="search_component_scores",
        )
        best_seed_full_total_score = _extract_seed_metric(
            best_seed_result,
            field_name="full_rescored_total_score",
        )
        best_seed_full_total_penalty = _extract_seed_metric(
            best_seed_result,
            field_name="full_rescored_total_penalty",
        )
        summary_block["best_seed_search_component_scores"] = best_seed_search_scores
        summary_block["best_seed_full_rescored_component_scores"] = best_seed_full_scores
        summary_block["best_seed_full_rescored_total_score"] = best_seed_full_total_score
        summary_block["best_seed_full_rescored_total_penalty"] = best_seed_full_total_penalty
        summary_block["best_seed_total_score"] = best_seed_full_total_score
        summary_block["best_seed_total_penalty"] = best_seed_full_total_penalty
        summary_block["component_names"] = sorted(full_component_scores_mean.keys())
        summary_block["comparison_score_field"] = COMPARISON_SCORE_FIELD
        summary_block["reference_search_score_field"] = REFERENCE_SEARCH_SCORE_FIELD

    return result_dict


def _mean_std_from_seed_results(
    seed_results: Sequence[object],
    *,
    field_name: str,
) -> tuple[float | None, float | None]:
    values = [
        float(value)
        for seed_result in seed_results
        if isinstance(seed_result, Mapping)
        for value in [seed_result.get(field_name)]
        if value is not None
    ]
    return mean_std(values)


def _component_stats_from_seed_results(
    seed_results: Sequence[object],
    *,
    component_field_name: str,
) -> tuple[dict[str, float], dict[str, float]]:
    component_names = sorted(
        {
            str(component_name)
            for seed_result in seed_results
            if isinstance(seed_result, Mapping)
            for component_name in _extract_component_mapping(seed_result, field_name=component_field_name).keys()
        }
    )
    component_means: dict[str, float] = {}
    component_stds: dict[str, float] = {}
    for component_name in component_names:
        mean_value, std_value = mean_std(
            [
                float(component_scores[component_name])
                for seed_result in seed_results
                if isinstance(seed_result, Mapping)
                for component_scores in [_extract_component_mapping(seed_result, field_name=component_field_name)]
                if component_name in component_scores
            ]
        )
        if mean_value is not None and std_value is not None:
            component_means[component_name] = mean_value
            component_stds[component_name] = std_value
    return component_means, component_stds


def _find_serialized_seed_result(
    seed_results: Sequence[object],
    seed: object,
) -> dict[str, object] | None:
    if seed is None:
        return None
    for seed_result in seed_results:
        if not isinstance(seed_result, dict):
            continue
        if seed_result.get("seed") == seed:
            return seed_result
    return None


def _extract_seed_metric(
    seed_result: Mapping[str, object] | None,
    *,
    field_name: str,
) -> float | None:
    if not isinstance(seed_result, Mapping):
        return None
    value = seed_result.get(field_name)
    return None if value is None else float(value)


def _extract_component_mapping(
    seed_result: Mapping[str, object] | None,
    *,
    field_name: str,
) -> dict[str, float]:
    if not isinstance(seed_result, Mapping):
        return {}
    value = seed_result.get(field_name)
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): float(component_value)
        for key, component_value in value.items()
    }


def _write_json_summary(*, output_path: str | Path, summary: Mapping[str, object]) -> None:
    with Path(output_path).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def _save_result_ga_convergence_visualizations(
    *,
    run_dir: str | Path,
    results: Sequence[AblationResult],
    summary: dict[str, object],
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for result in results:
        path = save_ga_convergence_history_visualization(
            convergence_history=result.ga_convergence_history,
            output_dir=run_dir,
            output_prefix=str(result.name),
        )
        if path is None:
            continue
        paths[result.name] = path
        _update_result_ga_convergence_path(summary=summary, result_name=result.name, path=path)
    return paths


def _update_result_ga_convergence_path(
    *,
    summary: dict[str, object],
    result_name: str,
    path: str,
) -> None:
    for result in summary.get("results", []):
        if isinstance(result, dict) and result.get("name") == result_name:
            result["ga_convergence_visualization"] = path
            summary_block = result.get("summary")
            if isinstance(summary_block, dict):
                summary_block["ga_convergence_visualization"] = path

    results_by_name = summary.get("results_by_name")
    if isinstance(results_by_name, dict):
        result = results_by_name.get(result_name)
        if isinstance(result, dict):
            result["ga_convergence_visualization"] = path
            summary_block = result.get("summary")
            if isinstance(summary_block, dict):
                summary_block["ga_convergence_visualization"] = path


def _build_failed_seed_results(
    *,
    seeds: Sequence[int],
    name: str,
    mode: str,
    status: str,
    error_message: str,
    extra: Mapping[str, object] | None = None,
) -> list[AblationSeedResult]:
    return [
        failed_seed_result(
            seed=int(seed),
            name=name,
            mode=mode,
            status=status,
            extra={
                **dict(extra or {}),
                "error_message": str(error_message),
            },
        )
        for seed in seeds
    ]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MixWeaver fitness ablation from a song-pair manifest.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON song-pair manifest; start from experiments/data/song_pairs.template.json.",
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_root_dir",
        type=Path,
        default=OUTPUT_ROOT_DIR,
        help="Directory in which the timestamped batch run is created.",
    )
    parser.add_argument("--dj-root", type=Path, help="Root of the source audio library.")
    parser.add_argument(
        "--analysis-root",
        type=Path,
        help="Precomputed analysis cache root (requires --dj-root).",
    )
    parser.add_argument(
        "--stems-root",
        type=Path,
        help="Precomputed Demucs stem cache root (requires --dj-root).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for fallback stem separation (default: auto).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=tuple(DEFAULT_SEEDS),
        help="GA seeds to evaluate.",
    )
    parser.add_argument(
        "--pair-id",
        dest="pair_ids",
        action="append",
        help="Run only this pair ID; repeat the option to select multiple pairs.",
    )
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--resume-run-dir", type=Path)
    parser.add_argument(
        "--render-full-result",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--copy-source-tracks",
        action=argparse.BooleanOptionalAction,
        default=COPY_SOURCE_TRACKS_TO_RUN_DIR,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    if (args.analysis_root is not None or args.stems_root is not None) and args.dj_root is None:
        parser.error("--analysis-root and --stems-root require --dj-root")

    summary = run_fitness_ablation_from_manifest(
        manifest_path=args.manifest,
        output_root_dir=args.output_root_dir,
        copy_sources=args.copy_source_tracks,
        seeds=args.seeds,
        render_full_result=args.render_full_result,
        pair_ids=args.pair_ids,
        max_workers=args.max_workers,
        resume_run_dir=args.resume_run_dir,
        dj_root=args.dj_root,
        analysis_root=args.analysis_root,
        stems_root=args.stems_root,
        device=args.device,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

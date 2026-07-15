from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping, Sequence


def write_csv_rows(
    *,
    output_path: str | Path,
    rows: Sequence[Mapping[str, object]],
    metadata: Mapping[str, object] | None = None,
) -> str:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    metadata_dict = dict(metadata or {})
    fieldnames = _collect_fieldnames(rows, metadata=metadata_dict)
    with output_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = {
                **metadata_dict,
                **dict(row),
            }
            writer.writerow(
                {
                    fieldname: _normalize_csv_value(csv_row.get(fieldname))
                    for fieldname in fieldnames
                }
            )
    return str(output_file)


def build_ablation_analysis_rows(
    summary: Mapping[str, object],
    *,
    pair_context: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    pair_context_dict = dict(pair_context or {})
    for result in summary.get("results", []):
        if not isinstance(result, Mapping):
            continue
        summary_block = result.get("summary", {})
        extra = result.get("extra", {})
        row = {
            **pair_context_dict,
            "experiment_name": summary.get("experiment_name"),
            "run_dir": summary.get("run_dir"),
            "track_a_path": summary.get("track_a_path"),
            "track_b_path": summary.get("track_b_path"),
            "condition_name": result.get("name"),
            "mode": result.get("mode"),
            "status": result.get("status"),
            "runtime_sec": result.get("runtime_sec"),
            "total_score_mean": result.get("total_score_mean"),
            "total_score_std": result.get("total_score_std"),
            "total_penalty_mean": result.get("total_penalty_mean"),
            "total_penalty_std": result.get("total_penalty_std"),
            "search_total_score_mean": result.get("search_total_score_mean"),
            "search_total_score_std": result.get("search_total_score_std"),
            "search_total_penalty_mean": result.get("search_total_penalty_mean"),
            "search_total_penalty_std": result.get("search_total_penalty_std"),
            "full_rescored_total_score_mean": result.get("full_rescored_total_score_mean"),
            "full_rescored_total_score_std": result.get("full_rescored_total_score_std"),
            "full_rescored_total_penalty_mean": result.get("full_rescored_total_penalty_mean"),
            "full_rescored_total_penalty_std": result.get("full_rescored_total_penalty_std"),
            "candidate_space_size": result.get("candidate_space_size"),
            "best_seed": summary_block.get("best_seed"),
            "best_seed_total_score": summary_block.get("best_seed_total_score"),
            "best_seed_total_penalty": summary_block.get("best_seed_total_penalty"),
            "best_seed_search_total_score": summary_block.get("best_seed_search_total_score"),
            "best_seed_search_total_penalty": summary_block.get("best_seed_search_total_penalty"),
            "best_seed_full_rescored_total_score": summary_block.get("best_seed_full_rescored_total_score"),
            "best_seed_full_rescored_total_penalty": summary_block.get("best_seed_full_rescored_total_penalty"),
            "ga_convergence_visualization": result.get("ga_convergence_visualization"),
        }
        row.update(_flatten_prefixed_mapping("component_mean", result.get("component_scores_mean", {})))
        row.update(_flatten_prefixed_mapping("component_std", result.get("component_scores_std", {})))
        row.update(_flatten_prefixed_mapping("search_component_mean", result.get("search_component_scores_mean", {})))
        row.update(_flatten_prefixed_mapping("search_component_std", result.get("search_component_scores_std", {})))
        row.update(_flatten_prefixed_mapping("full_rescored_component_mean", result.get("full_rescored_component_scores_mean", {})))
        row.update(_flatten_prefixed_mapping("full_rescored_component_std", result.get("full_rescored_component_scores_std", {})))
        row.update(_flatten_extra_fields(extra))
        rows.append(row)
    return rows


def build_subjective_analysis_rows(
    summary: Mapping[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pair_result in summary.get("pair_results", []):
        if not isinstance(pair_result, Mapping):
            continue
        methods = pair_result.get("methods", {})
        if not isinstance(methods, Mapping):
            continue
        for method_name, method_result in methods.items():
            if not isinstance(method_result, Mapping):
                continue
            representative_result = method_result.get("representative_result")
            if not isinstance(representative_result, Mapping):
                continue
            row = {
                "experiment_name": summary.get("experiment_name"),
                "run_dir": summary.get("run_dir"),
                "pair_id": pair_result.get("pair_id"),
                "track_a_path": pair_result.get("track_a_path"),
                "track_b_path": pair_result.get("track_b_path"),
                "notes": pair_result.get("notes"),
                "tags": pair_result.get("tags"),
                "method_name": method_name,
                "selection": method_result.get("selection"),
                "status": method_result.get("status"),
                "pair_runtime_sec": pair_result.get("runtime_sec"),
                "method_runtime_sec": method_result.get("runtime_sec"),
                "best_seed": representative_result.get("seed"),
                "total_score": representative_result.get("total_score"),
                "total_penalty": representative_result.get("total_penalty"),
                "candidate_space_size": representative_result.get("candidate_space_size"),
                "ga_convergence_visualization": method_result.get("ga_convergence_visualization"),
            }
            row.update(_flatten_prefixed_mapping("component", representative_result.get("component_scores", {})))
            rendered_result = representative_result.get("rendered_result")
            if isinstance(rendered_result, Mapping):
                row["mix_path"] = rendered_result.get("mix_path")
                row["transition_visualization"] = rendered_result.get("transition_visualization")
                row["render_ga_convergence_visualization"] = rendered_result.get("ga_convergence_visualization")
            row.update(_flatten_extra_fields(representative_result.get("extra", {}), prefix="extra"))
            rows.append(row)
    return rows


def build_search_pipeline_analysis_rows(
    summary: Mapping[str, object],
) -> list[dict[str, object]]:
    search_result = summary.get("search_result")
    if not isinstance(search_result, Mapping):
        return []

    row = {
        "pipeline_name": summary.get("pipeline_name"),
        "mode": summary.get("mode"),
        "run_dir": summary.get("run_dir"),
        "track_a_path": summary.get("track_a_path"),
        "track_b_path": summary.get("track_b_path"),
        "status": search_result.get("status"),
        "best_seed": search_result.get("best_seed"),
        "total_score": search_result.get("total_score"),
        "total_penalty": search_result.get("total_penalty"),
        "total_search_space": search_result.get("total_search_space"),
        "evaluated_candidates": search_result.get("evaluated_candidates"),
        "feasible_candidates": search_result.get("feasible_candidates"),
        "generations_completed": search_result.get("generations_completed"),
        "ga_convergence_visualization": search_result.get("ga_convergence_visualization"),
    }
    row.update(_flatten_prefixed_mapping("component", search_result.get("component_scores", {})))
    rendered_result = search_result.get("rendered_result")
    if isinstance(rendered_result, Mapping):
        row["mix_path"] = rendered_result.get("mix_path")
        row["cropped_mix_path"] = rendered_result.get("cropped_mix_path")
        row["transition_visualization"] = rendered_result.get("transition_visualization")
    return [row]


def _collect_fieldnames(
    rows: Sequence[Mapping[str, object]],
    *,
    metadata: Mapping[str, object] | None = None,
) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for key in (metadata or {}).keys():
        key_str = str(key)
        if key_str in seen:
            continue
        seen.add(key_str)
        fieldnames.append(key_str)
    for row in rows:
        for key in row.keys():
            key_str = str(key)
            if key_str in seen:
                continue
            seen.add(key_str)
            fieldnames.append(key_str)
    return fieldnames


def _flatten_prefixed_mapping(prefix: str, values: object) -> dict[str, object]:
    if not isinstance(values, Mapping):
        return {}
    return {
        f"{prefix}_{key}": value
        for key, value in values.items()
    }


def _flatten_extra_fields(extra: object, *, prefix: str = "extra") -> dict[str, object]:
    if not isinstance(extra, Mapping):
        return {}
    flattened: dict[str, object] = {}
    for key, value in extra.items():
        flattened[f"{prefix}_{key}"] = value
    return flattened


def _normalize_csv_value(value: object) -> object:
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(item) for item in value)
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value

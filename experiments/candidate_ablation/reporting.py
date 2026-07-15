from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

try:
    from experiments.analysis_exports import write_csv_rows
    from experiments.common import mean_std
except ModuleNotFoundError:
    from analysis_exports import write_csv_rows
    from common import mean_std

COMPONENT_FIELDS = (
    "vocals_overlap",
    "bass_overlap",
    "drums_overlap",
    "other_overlap",
    "gain_smoothness",
    "total_energy_stability",
)


def build_candidate_pair_setting_rows(
    summaries: Sequence[Mapping[str, object]],
    *,
    pair_contexts: Sequence[Mapping[str, object]] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    context_list = list(pair_contexts or [])
    for index, summary in enumerate(summaries):
        pair_context = context_list[index] if index < len(context_list) else {}
        rows.extend(_build_pair_setting_rows_for_summary(summary, pair_context=pair_context))
    return rows


def summarize_candidate_pair_setting_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        setting = row.get("candidate_setting")
        if setting is None:
            continue
        grouped.setdefault(str(setting), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for setting in sorted(grouped.keys()):
        setting_rows = grouped[setting]
        search_space_mean, search_space_std = _mean_std_from_rows(setting_rows, "search_space_size")
        total_score_mean, total_score_std = _mean_std_from_rows(setting_rows, "total_score")
        total_penalty_mean, total_penalty_std = _mean_std_from_rows(setting_rows, "total_penalty")
        runtime_mean, runtime_std = _mean_std_from_rows(setting_rows, "runtime_sec")
        delta_mean, delta_std = _mean_std_from_rows(setting_rows, "delta_vs_full")
        drop_values = [
            -float(row["delta_vs_full"])
            for row in setting_rows
            if row.get("delta_vs_full") is not None
        ]
        average_drop_vs_full, average_drop_vs_full_std = mean_std(drop_values)

        summary_row = {
            "candidate_setting": setting,
            "num_pairs": int(len({str(row.get('pair_id')) for row in setting_rows if row.get('pair_id') is not None})),
            "num_rows": int(len(setting_rows)),
            "search_space_size_mean": search_space_mean,
            "search_space_size_std": search_space_std,
            "total_score_mean": total_score_mean,
            "total_score_std": total_score_std,
            "total_penalty_mean": total_penalty_mean,
            "total_penalty_std": total_penalty_std,
            "runtime_sec_mean": runtime_mean,
            "runtime_sec_std": runtime_std,
            "delta_vs_full_mean": delta_mean,
            "delta_vs_full_std": delta_std,
            "average_drop_vs_full": average_drop_vs_full,
            "average_drop_vs_full_std": average_drop_vs_full_std,
        }
        for component in COMPONENT_FIELDS:
            component_mean, component_std = _mean_std_from_rows(setting_rows, component)
            summary_row[f"{component}_mean"] = component_mean
            summary_row[f"{component}_std"] = component_std
        summary_rows.append(summary_row)
    return summary_rows


def export_candidate_ablation_report_tables(
    *,
    summaries: Sequence[Mapping[str, object]],
    output_dir: str | Path,
    pair_contexts: Sequence[Mapping[str, object]] | None = None,
    detail_filename: str = "candidate_ablation_pair_setting_details.csv",
    summary_filename: str = "candidate_ablation_setting_summary.csv",
) -> dict[str, str]:
    detail_rows = build_candidate_pair_setting_rows(summaries, pair_contexts=pair_contexts)
    summary_rows = summarize_candidate_pair_setting_rows(detail_rows)
    output_root = Path(output_dir)
    detail_csv = write_csv_rows(
        output_path=output_root / detail_filename,
        rows=detail_rows,
        metadata={
            "source_run_dir": str(output_root),
            "score_scope": "pair_setting",
            "seed_aggregation": "best_of_k",
        },
    )
    summary_csv = write_csv_rows(
        output_path=output_root / summary_filename,
        rows=summary_rows,
        metadata={
            "source_run_dir": str(output_root),
            "score_scope": "setting",
            "seed_aggregation": "best_of_k",
        },
    )
    return {
        "pair_setting_detail_csv": detail_csv,
        "setting_summary_csv": summary_csv,
    }


def export_candidate_ablation_report_tables_from_results(
    *,
    result_json_paths: Sequence[str | Path],
    output_dir: str | Path,
    detail_filename: str = "candidate_ablation_pair_setting_details.csv",
    summary_filename: str = "candidate_ablation_setting_summary.csv",
) -> dict[str, str]:
    summaries: list[dict[str, object]] = []
    pair_contexts: list[dict[str, object]] = []
    for result_json_path in result_json_paths:
        result_path = Path(result_json_path)
        with result_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summaries.append(summary)
        pair_contexts.append(
            {
                "pair_id": result_path.parent.name,
            }
        )
    return export_candidate_ablation_report_tables(
        summaries=summaries,
        pair_contexts=pair_contexts,
        output_dir=output_dir,
        detail_filename=detail_filename,
        summary_filename=summary_filename,
    )


def collect_candidate_result_json_paths(root_dir: str | Path) -> list[str]:
    root_path = Path(root_dir)
    return sorted(str(path) for path in root_path.rglob("candidate_ablation_results.json"))


def _build_pair_setting_rows_for_summary(
    summary: Mapping[str, object],
    *,
    pair_context: Mapping[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    results_by_name = summary.get("results_by_name", {})
    if not isinstance(results_by_name, Mapping):
        return rows

    full_result = results_by_name.get("full")
    full_best_score = _extract_best_score(full_result if isinstance(full_result, Mapping) else None)

    for setting_name, result in results_by_name.items():
        if not isinstance(result, Mapping):
            continue
        summary_block = result.get("summary", {})
        best_seed = summary_block.get("best_seed") if isinstance(summary_block, Mapping) else None
        component_scores = _extract_best_component_scores(result)
        total_score = _extract_best_score(result)
        total_penalty = _extract_best_penalty(result)
        row = {
            **dict(pair_context),
            "pair_id": pair_context.get("pair_id"),
            "track_a_path": summary.get("track_a_path"),
            "track_b_path": summary.get("track_b_path"),
            "candidate_setting": str(setting_name),
            "seed_or_selection": (
                None
                if best_seed is None
                else f"best_seed:{int(best_seed)}"
            ),
            "search_space_size": result.get("candidate_space_size"),
            "total_score": total_score,
            "total_penalty": total_penalty,
            "delta_vs_full": (
                None
                if total_score is None or full_best_score is None
                else float(total_score) - float(full_best_score)
            ),
            "runtime_sec": result.get("runtime_sec"),
        }
        for component in COMPONENT_FIELDS:
            row[component] = component_scores.get(component)
        rows.append(row)
    return rows


def _extract_best_component_scores(result: Mapping[str, object]) -> dict[str, float | None]:
    summary_block = result.get("summary", {})
    best_seed = summary_block.get("best_seed") if isinstance(summary_block, Mapping) else None
    seed_results = result.get("seed_results", [])
    if isinstance(seed_results, Iterable):
        for seed_result in seed_results:
            if not isinstance(seed_result, Mapping):
                continue
            if best_seed is not None and seed_result.get("seed") == best_seed:
                component_scores = seed_result.get("component_scores", {})
                if isinstance(component_scores, Mapping):
                    return {
                        str(key): float(value)
                        for key, value in component_scores.items()
                    }
    return {}


def _extract_best_score(result: Mapping[str, object] | None) -> float | None:
    if not isinstance(result, Mapping):
        return None
    summary_block = result.get("summary", {})
    if not isinstance(summary_block, Mapping):
        return None
    value = summary_block.get("best_seed_total_score")
    return None if value is None else float(value)


def _extract_best_penalty(result: Mapping[str, object] | None) -> float | None:
    if not isinstance(result, Mapping):
        return None
    summary_block = result.get("summary", {})
    if not isinstance(summary_block, Mapping):
        return None
    value = summary_block.get("best_seed_total_penalty")
    return None if value is None else float(value)


def _mean_std_from_rows(
    rows: Sequence[Mapping[str, object]],
    field_name: str,
) -> tuple[float | None, float | None]:
    values = [
        float(row[field_name])
        for row in rows
        if row.get(field_name) is not None
    ]
    return mean_std(values)

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

BASELINE_VARIANT_NAME = "full"
VARIANT_COLUMN_CANDIDATES = ("candidate_setting", "condition", "condition_name", "name")
SCORE_COLUMN_CANDIDATES = ("total_score", "best_seed_total_score", "total_score_mean")
SEARCH_SCORE_COLUMN_CANDIDATES = ("search_total_score", "best_seed_search_total_score")
FULL_RESCORED_SCORE_COLUMN_CANDIDATES = ("full_rescored_total_score", "best_seed_full_rescored_total_score")
RUNTIME_COLUMN_CANDIDATES = ("runtime_sec",)
SPACE_COLUMN_CANDIDATES = ("search_space_size", "candidate_space_size")
HEATMAP_MAX_PAIRS_PER_PAGE = 150
EXPLICIT_VARIANT_COLORS: dict[str, str] = {
    "full": "#1f77b4",
    "basic_swap_only": "#ff7f0e",
    "fixed_window": "#2ca02c",
}


def save_batch_result_visualizations(
    *,
    batch_summary: Mapping[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    plot_data = _build_plot_data_from_batch_summary(batch_summary)
    resolved_output_dir = Path(output_dir) if output_dir is not None else plot_data["output_dir"]
    return _save_batch_result_visualizations(
        records=plot_data["records"],
        output_dir=resolved_output_dir,
        output_prefix=plot_data["output_prefix"],
    )


def save_batch_result_visualizations_from_file(
    *,
    input_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    input_file = Path(input_path)
    if input_file.suffix.lower() == ".json":
        with input_file.open("r", encoding="utf-8") as handle:
            batch_summary = json.load(handle)
        return save_batch_result_visualizations(
            batch_summary=batch_summary,
            output_dir=output_dir,
        )

    if input_file.suffix.lower() == ".csv":
        plot_data = _build_plot_data_from_csv(input_file)
        resolved_output_dir = Path(output_dir) if output_dir is not None else plot_data["output_dir"]
        return _save_batch_result_visualizations(
            records=plot_data["records"],
            output_dir=resolved_output_dir,
            output_prefix=plot_data["output_prefix"],
        )

    raise ValueError(f"Unsupported input file type: {input_file}")


def _build_plot_data_from_batch_summary(batch_summary: Mapping[str, Any]) -> dict[str, Any]:
    pair_results = batch_summary.get("pair_results", [])
    if not isinstance(pair_results, Sequence):
        raise TypeError("batch_summary['pair_results'] must be a sequence")

    output_dir = Path(str(batch_summary.get("run_dir", "."))).resolve()
    output_prefix = str(batch_summary.get("experiment_name", "batch_results"))
    records: list[dict[str, Any]] = []

    for pair_result in pair_results:
        if not isinstance(pair_result, Mapping):
            continue
        summary_json = pair_result.get("summary_json")
        if summary_json is None:
            continue
        pair_id = str(pair_result.get("pair_id", "unknown_pair"))
        tags = _normalize_tags(pair_result.get("tags"))
        notes = str(pair_result.get("notes", ""))
        with Path(str(summary_json)).open("r", encoding="utf-8") as handle:
            pair_summary = json.load(handle)
        records.extend(
            _extract_records_from_pair_summary(
                pair_summary=pair_summary,
                pair_id=pair_id,
                tags=tags,
                notes=notes,
            )
        )

    _populate_missing_delta(records, score_key="total_score", delta_key="delta_vs_full")
    _populate_missing_delta(records, score_key="search_total_score", delta_key="search_delta_vs_full")
    return {
        "records": records,
        "output_dir": output_dir,
        "output_prefix": output_prefix,
    }


def _build_plot_data_from_csv(input_file: Path) -> dict[str, Any]:
    with input_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or ())
        if not fieldnames:
            raise ValueError(f"CSV file has no header: {input_file}")

        variant_key = _first_matching_key(fieldnames, VARIANT_COLUMN_CANDIDATES)
        if variant_key is None:
            raise ValueError(
                f"CSV file does not contain a supported variant column ({VARIANT_COLUMN_CANDIDATES}): {input_file}"
            )
        if "pair_id" not in fieldnames:
            raise ValueError(f"CSV file must contain 'pair_id': {input_file}")

        score_key = _first_matching_key(fieldnames, SCORE_COLUMN_CANDIDATES)
        search_score_key = _first_matching_key(fieldnames, SEARCH_SCORE_COLUMN_CANDIDATES)
        full_rescored_score_key = _first_matching_key(fieldnames, FULL_RESCORED_SCORE_COLUMN_CANDIDATES)
        runtime_key = _first_matching_key(fieldnames, RUNTIME_COLUMN_CANDIDATES)
        space_key = _first_matching_key(fieldnames, SPACE_COLUMN_CANDIDATES)
        delta_key = "delta_vs_full" if "delta_vs_full" in fieldnames else None
        search_delta_key = "search_delta_vs_full" if "search_delta_vs_full" in fieldnames else None

        records: list[dict[str, Any]] = []
        for row in reader:
            full_rescored_total_score = _parse_optional_float(row.get(full_rescored_score_key))
            search_total_score = _parse_optional_float(row.get(search_score_key))
            total_score = _parse_optional_float(row.get(score_key))
            if total_score is None and full_rescored_total_score is not None:
                total_score = full_rescored_total_score
            records.append(
                {
                    "pair_id": str(row.get("pair_id", "")),
                    "variant_name": str(row.get(variant_key, "")),
                    "total_score": total_score,
                    "search_total_score": search_total_score,
                    "full_rescored_total_score": full_rescored_total_score,
                    "runtime_sec": _parse_optional_float(row.get(runtime_key)),
                    "candidate_space_size": _parse_optional_float(row.get(space_key)),
                    "delta_vs_full": _parse_optional_float(row.get(delta_key)),
                    "search_delta_vs_full": _parse_optional_float(row.get(search_delta_key)),
                    "tags": _normalize_tags(row.get("tags")),
                    "notes": str(row.get("notes", "")),
                }
            )

    _populate_missing_delta(records, score_key="total_score", delta_key="delta_vs_full")
    _populate_missing_delta(records, score_key="search_total_score", delta_key="search_delta_vs_full")
    return {
        "records": records,
        "output_dir": input_file.parent.resolve(),
        "output_prefix": _derive_output_prefix_from_csv_name(input_file.stem),
    }


def _extract_records_from_pair_summary(
    *,
    pair_summary: Mapping[str, Any],
    pair_id: str,
    tags: Sequence[str],
    notes: str,
) -> list[dict[str, Any]]:
    results_by_name = pair_summary.get("results_by_name", {})
    if not isinstance(results_by_name, Mapping):
        return []

    full_score = _extract_best_total_score(results_by_name.get(BASELINE_VARIANT_NAME))
    full_search_score = _extract_best_total_score(
        results_by_name.get(BASELINE_VARIANT_NAME),
        field_name="best_seed_search_total_score",
    )
    records: list[dict[str, Any]] = []
    for variant_name, result in results_by_name.items():
        if not isinstance(result, Mapping):
            continue
        total_score = _extract_best_total_score(result)
        search_total_score = _extract_best_total_score(
            result,
            field_name="best_seed_search_total_score",
        )
        full_rescored_total_score = _extract_best_total_score(
            result,
            field_name="best_seed_full_rescored_total_score",
        )
        records.append(
            {
                "pair_id": pair_id,
                "variant_name": str(variant_name),
                "total_score": total_score,
                "search_total_score": search_total_score,
                "full_rescored_total_score": full_rescored_total_score,
                "runtime_sec": _parse_optional_float(result.get("runtime_sec")),
                "candidate_space_size": _parse_optional_float(result.get("candidate_space_size")),
                "delta_vs_full": (
                    None
                    if total_score is None or full_score is None
                    else float(total_score) - float(full_score)
                ),
                "search_delta_vs_full": (
                    None
                    if search_total_score is None or full_search_score is None
                    else float(search_total_score) - float(full_search_score)
                ),
                "tags": tuple(str(tag) for tag in tags),
                "notes": notes,
            }
        )
    return records


def _save_batch_result_visualizations(
    *,
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    output_prefix: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    official_win_rate_score_key = (
        "full_rescored_total_score"
        if _has_any_score(records, "full_rescored_total_score")
        else "total_score"
    )
    heatmap_dir = output_dir / f"{output_prefix}_delta_vs_full_heatmaps"

    output_paths = {
        "delta_vs_full_heatmaps_dir": str(heatmap_dir),
        "total_score_distribution": str(output_dir / f"{output_prefix}_total_score_distribution.png"),
        "runtime_vs_score_scatter": str(output_dir / f"{output_prefix}_runtime_vs_score_scatter.png"),
        "win_rate": str(output_dir / f"{output_prefix}_win_rate.png"),
    }
    if official_win_rate_score_key == "full_rescored_total_score":
        output_paths["win_rate"] = str(output_dir / f"{output_prefix}_win_rate_full_rescored_total_score.png")
        output_paths["win_rate_full_rescored_total_score"] = output_paths["win_rate"]
    if _has_any_score(records, "search_total_score"):
        output_paths["win_rate_search_total_score"] = str(output_dir / f"{output_prefix}_win_rate_search_total_score.png")

    heatmap_paths = _save_delta_vs_full_heatmaps(
        output_dir=heatmap_dir,
        output_prefix=output_prefix,
        records=records,
    )
    output_paths["delta_vs_full_heatmap_parts"] = heatmap_paths
    output_paths["delta_vs_full_heatmap"] = heatmap_paths[0] if heatmap_paths else None
    _save_total_score_distribution(
        output_path=output_paths["total_score_distribution"],
        records=records,
    )
    _save_runtime_vs_score_scatter(
        output_path=output_paths["runtime_vs_score_scatter"],
        records=records,
    )
    _save_win_rate_plot(
        output_path=output_paths["win_rate"],
        records=records,
        score_key=official_win_rate_score_key,
        title=f"Batch Results: Win Rate by Pair ({official_win_rate_score_key})",
    )
    if "win_rate_search_total_score" in output_paths:
        _save_win_rate_plot(
            output_path=output_paths["win_rate_search_total_score"],
            records=records,
            score_key="search_total_score",
            title="Batch Results: Win Rate by Pair (search_total_score)",
        )
    return output_paths


def _save_delta_vs_full_heatmaps(
    *,
    output_dir: Path,
    output_prefix: str,
    records: Sequence[Mapping[str, Any]],
) -> list[str]:
    pair_order = _ordered_unique(str(record["pair_id"]) for record in records if record.get("pair_id"))
    variant_order = [
        variant_name
        for variant_name in _ordered_unique(
            str(record["variant_name"]) for record in records if record.get("variant_name")
        )
        if variant_name != BASELINE_VARIANT_NAME
    ]
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pair_order or not variant_order:
        output_path = output_dir / f"{output_prefix}_delta_vs_full_heatmap_part01.png"
        _save_message_figure(
            output_path=str(output_path),
            title="Delta vs Full",
            message="No non-baseline variants available.",
        )
        return [str(output_path)]

    delta_by_key: dict[tuple[str, str], float] = {}
    for record in records:
        pair_id = str(record.get("pair_id", ""))
        variant_name = str(record.get("variant_name", ""))
        delta_value = record.get("delta_vs_full")
        if not pair_id or variant_name not in variant_order or delta_value is None:
            continue
        delta_by_key[(pair_id, variant_name)] = float(delta_value)

    if not delta_by_key:
        output_path = output_dir / f"{output_prefix}_delta_vs_full_heatmap_part01.png"
        _save_message_figure(
            output_path=str(output_path),
            title="Delta vs Full",
            message="No delta_vs_full values available.",
        )
        return [str(output_path)]

    full_matrix = np.full((len(pair_order), len(variant_order)), np.nan, dtype=np.float32)
    for pair_index, pair_id in enumerate(pair_order):
        for variant_index, variant_name in enumerate(variant_order):
            value = delta_by_key.get((pair_id, variant_name))
            if value is not None:
                full_matrix[pair_index, variant_index] = float(value)

    finite_values = full_matrix[np.isfinite(full_matrix)]
    if finite_values.size == 0:
        output_path = output_dir / f"{output_prefix}_delta_vs_full_heatmap_part01.png"
        _save_message_figure(
            output_path=str(output_path),
            title="Delta vs Full",
            message="No delta_vs_full values available.",
        )
        return [str(output_path)]

    color_limit = max(abs(float(np.nanmin(finite_values))), abs(float(np.nanmax(finite_values))), 1e-6)
    part_paths: list[str] = []
    total_pages = max(1, int(np.ceil(len(pair_order) / HEATMAP_MAX_PAIRS_PER_PAGE)))
    for page_index in range(total_pages):
        start = page_index * HEATMAP_MAX_PAIRS_PER_PAGE
        end = min(len(pair_order), start + HEATMAP_MAX_PAIRS_PER_PAGE)
        pair_slice = pair_order[start:end]
        matrix = full_matrix[start:end, :]

        fig_width = max(7.0, 1.4 * len(variant_order) + 3.0)
        fig_height = max(5.0, 0.42 * len(pair_slice) + 2.4)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-color_limit, vmax=color_limit)

        ax.set_xticks(np.arange(len(variant_order), dtype=np.int32))
        ax.set_xticklabels(variant_order, rotation=20, ha="right")
        ax.set_yticks(np.arange(len(pair_slice), dtype=np.int32))
        ax.set_yticklabels(pair_slice)
        ax.set_xlabel("Variant")
        ax.set_ylabel("Pair ID")
        ax.set_title(f"Batch Results: Delta vs Full ({page_index + 1}/{total_pages})")
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("delta_vs_full")

        if len(pair_slice) <= 30 and len(variant_order) <= 8:
            for pair_index in range(len(pair_slice)):
                for variant_index in range(len(variant_order)):
                    value = matrix[pair_index, variant_index]
                    if np.isnan(value):
                        continue
                    ax.text(
                        variant_index,
                        pair_index,
                        f"{float(value):.3f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black",
                    )

        fig.tight_layout()
        output_path = output_dir / f"{output_prefix}_delta_vs_full_heatmap_part{page_index + 1:02d}.png"
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        part_paths.append(str(output_path))
    return part_paths


def _save_total_score_distribution(
    *,
    output_path: str,
    records: Sequence[Mapping[str, Any]],
) -> None:
    variant_order = _ordered_unique(str(record["variant_name"]) for record in records if record.get("variant_name"))
    score_groups = [
        [
            float(record["total_score"])
            for record in records
            if str(record.get("variant_name", "")) == variant_name and record.get("total_score") is not None
        ]
        for variant_name in variant_order
    ]

    if not variant_order or not any(score_groups):
        _save_message_figure(
            output_path=output_path,
            title="Total Score Distribution",
            message="No total_score values available.",
        )
        return

    fig_width = max(8.0, 1.2 * len(variant_order) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))
    boxplot_kwargs = {
        "patch_artist": True,
        "showmeans": True,
        "meanprops": {"marker": "o", "markerfacecolor": "#111111", "markeredgecolor": "#111111"},
    }
    try:
        box = ax.boxplot(
            score_groups,
            tick_labels=variant_order,
            **boxplot_kwargs,
        )
    except TypeError:
        box = ax.boxplot(
            score_groups,
            labels=variant_order,
            **boxplot_kwargs,
        )
    variant_color_map = _build_variant_color_map(variant_order)
    for patch, variant_name in zip(box["boxes"], variant_order):
        patch.set_facecolor(variant_color_map[variant_name])
        patch.set_alpha(0.7)

    rng = np.random.default_rng(0)
    for index, scores in enumerate(score_groups, start=1):
        if not scores:
            continue
        jitter = rng.uniform(-0.09, 0.09, len(scores))
        ax.scatter(
            np.full(len(scores), index, dtype=np.float32) + jitter,
            np.asarray(scores, dtype=np.float32),
            s=28,
            color=variant_color_map[variant_order[index - 1]],
            alpha=0.45,
            edgecolors="black",
            linewidths=0.2,
        )

    ax.set_ylabel("Total Score")
    ax.set_title("Batch Results: Total Score Distribution")
    ax.grid(True, axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _save_runtime_vs_score_scatter(
    *,
    output_path: str,
    records: Sequence[Mapping[str, Any]],
) -> None:
    variant_order = _ordered_unique(str(record["variant_name"]) for record in records if record.get("variant_name"))
    use_delta = any(
        record.get("variant_name") != BASELINE_VARIANT_NAME and record.get("delta_vs_full") is not None
        for record in records
    )
    y_key = "delta_vs_full" if use_delta else "total_score"
    y_label = "Delta vs Full" if use_delta else "Total Score"

    points = [
        record
        for record in records
        if record.get("runtime_sec") is not None and record.get(y_key) is not None
    ]
    if not points:
        _save_message_figure(
            output_path=output_path,
            title="Runtime vs Score",
            message=f"No runtime/y-value pairs available for {y_key}.",
        )
        return

    space_values = [
        float(record["candidate_space_size"])
        for record in points
        if record.get("candidate_space_size") is not None and float(record["candidate_space_size"]) > 0.0
    ]
    size_scale = None
    if space_values:
        logged = np.log10(np.asarray(space_values, dtype=np.float64))
        size_scale = (float(np.min(logged)), float(np.max(logged)))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    variant_color_map = _build_variant_color_map(variant_order)

    for variant_name in variant_order:
        variant_points = [
            record
            for record in points
            if str(record.get("variant_name", "")) == variant_name
        ]
        if not variant_points:
            continue
        x_values = np.asarray([float(record["runtime_sec"]) for record in variant_points], dtype=np.float32)
        y_values = np.asarray([float(record[y_key]) for record in variant_points], dtype=np.float32)
        sizes = np.asarray(
            [_point_size_from_candidate_space(record.get("candidate_space_size"), size_scale) for record in variant_points],
            dtype=np.float32,
        )
        ax.scatter(
            x_values,
            y_values,
            s=sizes,
            color=variant_color_map[variant_name],
            alpha=0.75,
            label=variant_name,
            edgecolors="black",
            linewidths=0.4,
        )

    ax.set_xlabel("Runtime (sec)")
    ax.set_ylabel(y_label)
    ax.set_title(f"Batch Results: Runtime vs {y_label}")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _save_win_rate_plot(
    *,
    output_path: str,
    records: Sequence[Mapping[str, Any]],
    score_key: str = "total_score",
    title: str = "Batch Results: Win Rate by Pair",
) -> None:
    variant_order = _ordered_unique(str(record["variant_name"]) for record in records if record.get("variant_name"))
    pair_ids = _ordered_unique(str(record["pair_id"]) for record in records if record.get("pair_id"))

    if not variant_order or not pair_ids:
        _save_message_figure(
            output_path=output_path,
            title=title,
            message="No pair-level scores available.",
        )
        return

    wins = {variant_name: 0.0 for variant_name in variant_order}
    decided_pairs = 0
    for pair_id in pair_ids:
        pair_scores = {
            str(record["variant_name"]): float(record[score_key])
            for record in records
            if str(record.get("pair_id", "")) == pair_id and record.get(score_key) is not None
        }
        if not pair_scores:
            continue
        best_score = max(pair_scores.values())
        winners = [
            variant_name
            for variant_name, score in pair_scores.items()
            if abs(score - best_score) <= 1e-12
        ]
        if not winners:
            continue
        decided_pairs += 1
        split_credit = 1.0 / float(len(winners))
        for variant_name in winners:
            wins[variant_name] += split_credit

    if decided_pairs == 0:
        _save_message_figure(
            output_path=output_path,
            title=title,
            message=f"No valid {score_key} values available.",
        )
        return

    x = np.arange(len(variant_order), dtype=np.int32)
    values = np.asarray([wins[variant_name] for variant_name in variant_order], dtype=np.float32)
    variant_color_map = _build_variant_color_map(variant_order)

    fig_width = max(7.0, 1.1 * len(variant_order) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    bars = ax.bar(
        x,
        values,
        color=[variant_color_map[variant_name] for variant_name in variant_order],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(variant_order, rotation=20, ha="right")
    ax.set_ylabel("Win Count (ties split)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)

    max_value = float(np.max(values)) if values.size else 0.0
    ax.set_ylim(0.0, max_value * 1.18 + 0.08)

    for bar, value in zip(bars, values):
        percentage = 100.0 * float(value) / float(decided_pairs)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(value) + max(0.02, max_value * 0.02),
            f"{float(value):.2f}\n{percentage:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _save_message_figure(
    *,
    output_path: str,
    title: str,
    message: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12)
    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _build_variant_color_map(variant_order: Sequence[str]) -> dict[str, str]:
    normalized_variant_order = [str(variant_name) for variant_name in variant_order]
    fallback_palette = list(plt.rcParams["axes.prop_cycle"].by_key().get("color", ()))
    if not fallback_palette:
        fallback_palette = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]

    used_colors = {
        color.lower()
        for variant_name, color in EXPLICIT_VARIANT_COLORS.items()
        if variant_name in normalized_variant_order
    }
    fallback_cycle = [color for color in fallback_palette if color.lower() not in used_colors]
    if not fallback_cycle:
        fallback_cycle = fallback_palette

    color_map: dict[str, str] = {}
    fallback_index = 0
    for variant_name in normalized_variant_order:
        explicit_color = EXPLICIT_VARIANT_COLORS.get(variant_name)
        if explicit_color is not None:
            color_map[variant_name] = explicit_color
            continue
        color_map[variant_name] = fallback_cycle[fallback_index % len(fallback_cycle)]
        fallback_index += 1
    return color_map


def _populate_missing_delta(
    records: Sequence[dict[str, Any]],
    *,
    score_key: str,
    delta_key: str,
) -> None:
    full_scores: dict[str, float] = {}
    for record in records:
        if str(record.get("variant_name", "")) != BASELINE_VARIANT_NAME:
            continue
        total_score = record.get(score_key)
        if total_score is None:
            continue
        full_scores[str(record.get("pair_id", ""))] = float(total_score)

    for record in records:
        if record.get(delta_key) is not None:
            continue
        total_score = record.get(score_key)
        pair_id = str(record.get("pair_id", ""))
        if total_score is None or pair_id not in full_scores:
            continue
        record[delta_key] = float(total_score) - float(full_scores[pair_id])


def _extract_best_total_score(
    result: Any,
    *,
    field_name: str = "best_seed_total_score",
) -> float | None:
    if not isinstance(result, Mapping):
        return None
    summary_block = result.get("summary", {})
    if isinstance(summary_block, Mapping):
        best_score = summary_block.get(field_name)
        if best_score is not None:
            return float(best_score)
    value = result.get(field_name)
    return None if value is None else float(value)


def _normalize_tags(raw_tags: Any) -> tuple[str, ...]:
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, str):
        stripped = raw_tags.strip()
        if not stripped:
            return ()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                return (stripped,)
            if isinstance(decoded, list):
                return tuple(str(item) for item in decoded)
        return (stripped,)
    if isinstance(raw_tags, Sequence):
        return tuple(str(tag) for tag in raw_tags)
    return (str(raw_tags),)


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        value = stripped
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_matching_key(fieldnames: Sequence[str], candidates: Sequence[str]) -> str | None:
    fieldname_set = set(fieldnames)
    for candidate in candidates:
        if candidate in fieldname_set:
            return candidate
    return None


def _derive_output_prefix_from_csv_name(stem: str) -> str:
    for suffix in ("_pair_setting_details", "_pair_condition_details", "_seed_aggregated_analysis"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)] + "_batch"
    return stem


def _ordered_unique(values: Sequence[str] | Any) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _point_size_from_candidate_space(
    candidate_space_size: Any,
    size_scale: tuple[float, float] | None,
) -> float:
    if size_scale is None:
        return 90.0
    parsed_value = _parse_optional_float(candidate_space_size)
    if parsed_value is None or parsed_value <= 0.0:
        return 90.0
    min_log, max_log = size_scale
    value_log = float(np.log10(parsed_value))
    if abs(max_log - min_log) <= 1e-12:
        normalized = 0.5
    else:
        normalized = (value_log - min_log) / (max_log - min_log)
    return 50.0 + 170.0 * float(normalized)


def _has_any_score(
    records: Sequence[Mapping[str, Any]],
    score_key: str,
) -> bool:
    return any(record.get(score_key) is not None for record in records)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Generate batch-level ablation visualizations from a batch JSON or pair-level CSV."
    )
    parser.add_argument("input_path", help="Path to a batch results JSON or pair-level CSV file.")
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Optional override for the directory where images are written.",
    )
    args = parser.parse_args(argv)
    exports = save_batch_result_visualizations_from_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
    )
    print(json.dumps(exports, ensure_ascii=False, indent=2))
    return exports


if __name__ == "__main__":
    main(sys.argv[1:])

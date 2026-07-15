from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from experiments.candidate_ablation.models import AblationResult
from experiments.common import mean_std


def save_fitness_ablation_visualizations(
    *,
    run_dir: Path,
    results: Sequence[AblationResult],
) -> dict[str, str]:
    output_paths = {
        "total_score": str(run_dir / "fitness_ablation_total_score.png"),
        "component_scores": str(run_dir / "fitness_ablation_component_scores.png"),
    }
    _save_total_score_plot(output_path=output_paths["total_score"], results=results)
    _save_component_scores_plot(output_path=output_paths["component_scores"], results=results)
    return output_paths


def _save_total_score_plot(
    *,
    output_path: str,
    results: Sequence[AblationResult],
) -> None:
    labels = [result.name for result in results]
    score_stats = [_full_rescored_total_score_stats(result) for result in results]
    means = [
        np.nan if stats[0] is None else float(stats[0])
        for stats in score_stats
    ]
    stds = [
        0.0 if stats[1] is None else float(stats[1])
        for stats in score_stats
    ]
    x = np.arange(len(labels), dtype=np.int32)

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=5,
        color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b", "#17becf", "#bcbd22", "#9467bd"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Total Score")
    ax.set_title("Fitness Ablation: Total Score (mean +/- std)")
    ax.grid(True, axis="y", alpha=0.25)

    for bar, mean_value, std_value in zip(bars, means, stds):
        label = "N/A" if np.isnan(mean_value) else f"{mean_value:.3f} +/- {std_value:.3f}"
        y = 0.0 if np.isnan(mean_value) else float(mean_value)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _save_component_scores_plot(
    *,
    output_path: str,
    results: Sequence[AblationResult],
) -> None:
    component_names = sorted(
        {
            component_name
            for result in results
            for component_name in _full_rescored_component_stats(result)[0].keys()
        }
    )

    fig, ax = plt.subplots(figsize=(13, 6))
    if not component_names:
        ax.text(0.5, 0.5, "No component scores available", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    else:
        x = np.arange(len(component_names), dtype=np.float32)
        width = 0.12
        offsets = np.linspace(
            -0.5 * width * (len(results) - 1),
            0.5 * width * (len(results) - 1),
            len(results),
            dtype=np.float32,
        )
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b", "#17becf", "#bcbd22", "#9467bd"]

        for idx, result in enumerate(results):
            component_means_by_name, component_stds_by_name = _full_rescored_component_stats(result)
            means = [
                (
                    np.nan
                    if component_name not in component_means_by_name
                    else -float(component_means_by_name[component_name])
                )
                for component_name in component_names
            ]
            stds = [
                float(component_stds_by_name.get(component_name, 0.0))
                for component_name in component_names
            ]
            bars = ax.bar(
                x + offsets[idx],
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=result.name,
                color=colors[idx % len(colors)],
            )
            for bar, mean_value in zip(bars, means):
                label = "N/A" if np.isnan(mean_value) else f"{mean_value:.3f}"
                y = 0.0 if np.isnan(mean_value) else float(mean_value)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(component_names, rotation=20, ha="right")
        ax.set_ylabel("Component Score (-penalty)")
        ax.set_title("Fitness Ablation: Component Scores (mean +/- std, larger is better)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _full_rescored_total_score_stats(result: AblationResult) -> tuple[float | None, float | None]:
    values = [
        float(seed_result.extra["full_rescored_total_score"])
        for seed_result in result.seed_results
        if seed_result.extra.get("full_rescored_total_score") is not None
    ]
    if values:
        return mean_std(values)
    return result.total_score_mean, result.total_score_std


def _full_rescored_component_stats(result: AblationResult) -> tuple[dict[str, float], dict[str, float]]:
    component_names = sorted(
        {
            str(component_name)
            for seed_result in result.seed_results
            for component_name in _seed_full_rescored_component_scores(seed_result).keys()
        }
    )
    if not component_names:
        return dict(result.component_scores_mean), dict(result.component_scores_std)

    component_means: dict[str, float] = {}
    component_stds: dict[str, float] = {}
    for component_name in component_names:
        mean_value, std_value = mean_std(
            [
                float(component_scores[component_name])
                for seed_result in result.seed_results
                for component_scores in [_seed_full_rescored_component_scores(seed_result)]
                if component_name in component_scores
            ]
        )
        if mean_value is not None and std_value is not None:
            component_means[component_name] = mean_value
            component_stds[component_name] = std_value
    return component_means, component_stds


def _seed_full_rescored_component_scores(seed_result) -> dict[str, float]:
    component_scores = seed_result.extra.get("full_rescored_component_scores", {})
    if not isinstance(component_scores, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in component_scores.items()
    }

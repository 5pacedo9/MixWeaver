from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .models import AblationResult


def save_candidate_ablation_visualizations(
    *,
    run_dir: Path,
    results: Sequence[AblationResult],
) -> dict[str, str]:
    output_paths = {
        "total_score": str(run_dir / "candidate_ablation_total_score.png"),
        "component_scores": str(run_dir / "candidate_ablation_component_scores.png"),
        "candidate_space": str(run_dir / "candidate_ablation_search_space.png"),
    }
    _save_total_score_plot(output_path=output_paths["total_score"], results=results)
    _save_component_scores_plot(output_path=output_paths["component_scores"], results=results)
    _save_search_space_plot(output_path=output_paths["candidate_space"], results=results)
    return output_paths


def _save_total_score_plot(
    *,
    output_path: str,
    results: Sequence[AblationResult],
) -> None:
    labels = [result.name for result in results]
    means = [
        np.nan if result.total_score_mean is None else float(result.total_score_mean)
        for result in results
    ]
    stds = [
        0.0 if result.total_score_std is None else float(result.total_score_std)
        for result in results
    ]
    x = np.arange(len(labels), dtype=np.int32)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=5,
        color=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(results)],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Total Score")
    ax.set_title("Candidate Ablation: Total Score (mean +/- std)")
    ax.grid(True, axis="y", alpha=0.25)

    for bar, mean_value, std_value in zip(bars, means, stds):
        label = "N/A" if np.isnan(mean_value) else f"{mean_value:.3f} +/- {std_value:.3f}"
        y = 0.0 if np.isnan(mean_value) else float(mean_value)
        ax.text(bar.get_x() + bar.get_width() / 2.0, y, label, ha="center", va="bottom", fontsize=9)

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
            for component_name in result.component_scores_mean.keys()
        }
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    if not component_names:
        ax.text(0.5, 0.5, "No component scores available", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    else:
        x = np.arange(len(component_names), dtype=np.float32)
        width = 0.18
        offsets = np.linspace(-1.5 * width, 1.5 * width, len(results), dtype=np.float32)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

        for idx, result in enumerate(results):
            means = [
                (
                    np.nan
                    if component_name not in result.component_scores_mean
                    else -float(result.component_scores_mean[component_name])
                )
                for component_name in component_names
            ]
            stds = [
                float(result.component_scores_std.get(component_name, 0.0))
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
            for bar, mean_value, std_value in zip(bars, means, stds):
                if np.isnan(mean_value):
                    label = "N/A"
                    y = 0.0
                else:
                    label = f"{mean_value:.3f}\n±{std_value:.3f}"
                    y = float(mean_value)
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
        ax.set_xticklabels(component_names, rotation=20)
        ax.set_ylabel("Component Score (-penalty)")
        ax.set_title("Candidate Ablation: Component Scores (mean +/- std, larger is better)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _save_search_space_plot(
    *,
    output_path: str,
    results: Sequence[AblationResult],
) -> None:
    labels = [result.name for result in results]
    values = [max(1.0, float(result.candidate_space_size)) for result in results]
    x = np.arange(len(labels), dtype=np.int32)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        x,
        values,
        color=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(results)],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Candidate Space Size")
    ax.set_title("Candidate Ablation: Search Space")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.25, which="both")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            float(value),
            f"{value:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

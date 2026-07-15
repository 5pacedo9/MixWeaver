from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

from experiments.batch_visualization import (
    _build_plot_data_from_batch_summary,
    _build_variant_color_map,
)


SUPPORTED_BATCH_EXPERIMENTS: tuple[str, ...] = (
    "candidate_ablation_batch",
    "fitness_ablation_batch",
)
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
EMPTY_MESSAGE_FONT_SIZE = 14
X_TICK_ROTATION = 20
SAVEFIG_PAD_INCHES = 0.22


def _ordered_unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _save_boxplot_without_points(
    *,
    output_path: str,
    records: list[dict],
    plot_title: str | None = None,
) -> None:
    resolved_plot_title = str(plot_title) if plot_title else "Batch Results: Total Score Distribution"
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
        fig, ax = plt.subplots(figsize=(7.0, 3.0))
        ax.text(
            0.5,
            0.5,
            "No total_score values available.",
            ha="center",
            va="center",
            fontsize=EMPTY_MESSAGE_FONT_SIZE,
        )
        ax.set_title(resolved_plot_title, fontsize=TITLE_FONT_SIZE, pad=12)
        ax.set_axis_off()
        fig.tight_layout(pad=1.4)
        fig.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=SAVEFIG_PAD_INCHES)
        plt.close(fig)
        return

    fig_width = max(8.0, 1.2 * len(variant_order) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))
    boxplot_kwargs = {
        "patch_artist": True,
        "showmeans": False,
        "showfliers": False,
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

    ax.set_ylabel("Total Score", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=10)
    ax.set_title(resolved_plot_title, fontsize=TITLE_FONT_SIZE, pad=12)
    ax.grid(True, axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=X_TICK_ROTATION, ha="right", fontsize=TICK_LABEL_FONT_SIZE)
    plt.setp(ax.get_yticklabels(), fontsize=TICK_LABEL_FONT_SIZE)

    fig.tight_layout(pad=1.4)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=SAVEFIG_PAD_INCHES)
    plt.close(fig)


def find_single_batch_json_file(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    if root.is_file():
        return root

    candidates = sorted(root.rglob("*_batch_results.json"))
    if not candidates:
        raise FileNotFoundError(f"No batch results JSON files found under: {root}")
    if len(candidates) > 1:
        raise ValueError(
            f"Expected a single batch results JSON under {root}, found {len(candidates)}. "
            "Pass a specific batch JSON file or a single batch directory."
        )
    return candidates[0]


def iter_supported_batch_summaries(json_paths: Iterable[Path]):
    for json_path in json_paths:
        with json_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        experiment_name = str(summary.get("experiment_name", ""))
        if experiment_name not in SUPPORTED_BATCH_EXPERIMENTS:
            print(f"skip_unsupported: {json_path} ({experiment_name or 'unknown'})")
            continue
        yield json_path, summary


def redraw_boxplot_from_batch_summary(
    *,
    batch_summary: dict,
    output_target: str | Path | None = None,
    plot_title: str | None = None,
) -> str:
    plot_data = _build_plot_data_from_batch_summary(batch_summary)
    output_prefix = str(plot_data["output_prefix"])
    if output_target is None:
        resolved_output_dir = plot_data["output_dir"]
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
        output_path = resolved_output_dir / f"{output_prefix}_total_score_distribution.png"
    else:
        resolved_target = Path(output_target).expanduser().resolve()
        if resolved_target.suffix.lower() == ".png":
            resolved_target.parent.mkdir(parents=True, exist_ok=True)
            output_path = resolved_target
        else:
            resolved_target.mkdir(parents=True, exist_ok=True)
            output_path = resolved_target / f"{output_prefix}_total_score_distribution.png"
    _save_boxplot_without_points(
        output_path=str(output_path),
        records=plot_data["records"],
        plot_title=plot_title,
    )
    return str(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Redraw batch total-score boxplots from batch results JSON files under output/."
    )
    parser.add_argument(
        "input_path",
        help="A single batch results JSON path or a single batch directory.",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_target",
        default=None,
        help="Optional output target. Accepts either a directory or a full .png path.",
    )
    parser.add_argument(
        "--title",
        dest="plot_title",
        default=None,
        help="Optional plot title override.",
    )
    args = parser.parse_args()

    json_path = find_single_batch_json_file(args.input_path)
    processed = False
    for resolved_json_path, batch_summary in iter_supported_batch_summaries([json_path]):
        output_path = redraw_boxplot_from_batch_summary(
            batch_summary=batch_summary,
            output_target=args.output_target,
            plot_title=args.plot_title,
        )
        print(f"redrawn: {resolved_json_path} -> {output_path}")
        processed = True
        break

    if not processed:
        raise RuntimeError(f"Unsupported batch results JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

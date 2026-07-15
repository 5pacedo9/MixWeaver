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
    _has_any_score,
    _save_win_rate_plot,
)


SUPPORTED_BATCH_EXPERIMENTS: tuple[str, ...] = (
    "candidate_ablation_batch",
    "fitness_ablation_batch",
)
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 12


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


def redraw_winrate_from_batch_summary(
    *,
    batch_summary: dict,
    output_target: str | Path | None = None,
    plot_title: str | None = None,
) -> str:
    plot_data = _build_plot_data_from_batch_summary(batch_summary)
    output_prefix = str(plot_data["output_prefix"])
    records = plot_data["records"]
    official_win_rate_score_key = (
        "full_rescored_total_score"
        if _has_any_score(records, "full_rescored_total_score")
        else "total_score"
    )
    resolved_plot_title = (
        str(plot_title)
        if plot_title
        else f"Batch Results: Win Rate by Pair ({official_win_rate_score_key})"
    )

    default_filename = (
        f"{output_prefix}_win_rate_full_rescored_total_score.png"
        if official_win_rate_score_key == "full_rescored_total_score"
        else f"{output_prefix}_win_rate.png"
    )
    if output_target is None:
        resolved_output_dir = plot_data["output_dir"]
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
        output_path = resolved_output_dir / default_filename
    else:
        resolved_target = Path(output_target).expanduser().resolve()
        if resolved_target.suffix.lower() == ".png":
            resolved_target.parent.mkdir(parents=True, exist_ok=True)
            output_path = resolved_target
        else:
            resolved_target.mkdir(parents=True, exist_ok=True)
            output_path = resolved_target / default_filename

    with plt.rc_context(
        {
            "axes.titlesize": TITLE_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "xtick.labelsize": TICK_LABEL_FONT_SIZE,
            "ytick.labelsize": TICK_LABEL_FONT_SIZE,
            "legend.fontsize": LEGEND_FONT_SIZE,
        }
    ):
        _save_win_rate_plot(
            output_path=str(output_path),
            records=records,
            score_key=official_win_rate_score_key,
            title=resolved_plot_title,
        )
    return str(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Redraw batch win-rate plots from batch results JSON files under output/."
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
        output_path = redraw_winrate_from_batch_summary(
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

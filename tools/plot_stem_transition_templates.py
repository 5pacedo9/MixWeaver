from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

from searching.candidate import bass, drums, other, vocals
from searching.candidate.candidate_generator import TransitionContext, TransitionWindow


STEM_MODULES: tuple[tuple[str, object], ...] = (
    ("drums", drums),
    ("vocals", vocals),
    ("bass", bass),
    ("other", other),
)


def _build_full_window_template_curves(
    *,
    stem: str,
    module,
    mix_beats: int,
    hop: int,
) -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
    context = TransitionContext(
        mix_beats=int(mix_beats),
        hop=int(hop),
        stems=(stem,),
    )
    window = TransitionWindow(start_beat=0, length_beats=int(mix_beats))
    config = module.DEFAULT_CONFIG

    templates: list[tuple[str, np.ndarray, np.ndarray, float, float]] = []
    for variant_name in config.variants:
        builder = module.WINDOWED_VARIANT_BUILDERS[variant_name]
        candidate = builder(
            context=context,
            stem=stem,
            config=config,
            window=window,
        )
        templates.append(
            (
                str(variant_name),
                np.asarray(candidate.a_gain_db, dtype=np.float32),
                np.asarray(candidate.b_gain_db, dtype=np.float32),
                float(config.min_gain_db),
                float(config.max_gain_db),
            )
        )
    return templates


def plot_stem_transition_templates(
    *,
    output_path: str | Path,
    mix_beats: int = 32,
    hop: int = 4,
    plot_title: str = "Stem Transition Templates (Full-Span Window)",
) -> Path:
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = len(STEM_MODULES)
    cols = max(len(module.DEFAULT_CONFIG.variants) for _, module in STEM_MODULES)
    fig, axes = plt.subplots(
        nrows=rows,
        ncols=cols,
        figsize=(4.4 * cols, 2.9 * rows + 0.8),
        sharex=True,
    )
    axes_array = np.atleast_2d(axes)

    for row_index, (stem, module) in enumerate(STEM_MODULES):
        templates = _build_full_window_template_curves(
            stem=stem,
            module=module,
            mix_beats=mix_beats,
            hop=hop,
        )
        for col_index in range(cols):
            ax = axes_array[row_index, col_index]
            if col_index >= len(templates):
                ax.axis("off")
                continue

            variant_name, a_gain_db, b_gain_db, min_gain_db, max_gain_db = templates[col_index]
            x_axis = np.linspace(0.0, 1.0, len(a_gain_db), dtype=np.float32)

            ax.plot(x_axis, a_gain_db, color="#1f77b4", linewidth=2.0, label="Track A")
            ax.plot(x_axis, b_gain_db, color="#ff7f0e", linewidth=2.0, label="Track B")
            ax.fill_between(x_axis, a_gain_db, min_gain_db, color="#1f77b4", alpha=0.08)
            ax.fill_between(x_axis, b_gain_db, min_gain_db, color="#ff7f0e", alpha=0.08)
            ax.set_title(f"{stem}: {variant_name}", fontsize=10)
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(min_gain_db - 1.0, max_gain_db + 1.0)
            ax.grid(True, alpha=0.25)

            if col_index == 0:
                ax.set_ylabel("Gain (dB)")
            if row_index == rows - 1:
                ax.set_xlabel("Transition progress")

    handles, labels = axes_array[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(plot_title, fontsize=15, y=0.995)
    fig.text(
        0.5,
        0.012,
        f"Templates use each stem's default gain range and a full-span {mix_beats}-beat window for comparison.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot the default transition templates for each stem."
    )
    parser.add_argument(
        "--output",
        default="output/reference_figures/stem_transition_templates.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--mix-beats",
        type=int,
        default=32,
        help="Transition length in beats used for the visualization.",
    )
    parser.add_argument(
        "--hop",
        type=int,
        default=4,
        help="Hop-per-beat used to convert beat windows into step-domain curves.",
    )
    parser.add_argument(
        "--title",
        default="Stem Transition Templates (Full-Span Window)",
        help="Optional plot title override.",
    )
    args = parser.parse_args()

    output_path = plot_stem_transition_templates(
        output_path=args.output,
        mix_beats=args.mix_beats,
        hop=args.hop,
        plot_title=args.title,
    )
    print(f"saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

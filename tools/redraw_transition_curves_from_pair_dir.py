from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

from tools.pipeline_tools import _pick_time_tick_indices


DEFAULT_PLOT_TITLE = "Transition stem curves by beat and time"
TITLE_FONT_SIZE = 17
SUBPLOT_TITLE_FONT_SIZE = 14
AXIS_LABEL_FONT_SIZE = 13
TICK_LABEL_FONT_SIZE = 11
LEGEND_FONT_SIZE = 11
SAVEFIG_PAD_INCHES = 0.24


def _iter_result_json_files(pair_dir: Path) -> list[Path]:
    top_level = sorted(path for path in pair_dir.glob("*.json") if path.is_file())
    if top_level:
        return top_level
    return sorted(path for path in pair_dir.rglob("*.json") if path.is_file())


def _load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_visualization_payload(value: object) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("stems"), dict)
        and isinstance(value.get("hop"), int)
        and isinstance(value.get("beat_axis"), list)
    )


def _collect_transition_payloads(
    node: object,
    *,
    path_parts: tuple[str, ...] = (),
) -> list[tuple[tuple[str, ...], dict]]:
    payloads: list[tuple[tuple[str, ...], dict]] = []

    if isinstance(node, dict):
        for key, value in node.items():
            next_path = path_parts + (str(key),)
            if key == "transition_visualization_data" and _is_visualization_payload(value):
                payloads.append((next_path, value))
            payloads.extend(_collect_transition_payloads(value, path_parts=next_path))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            payloads.extend(_collect_transition_payloads(value, path_parts=path_parts + (str(index),)))

    return payloads


def _payload_priority(payload_path: tuple[str, ...]) -> tuple[int, int]:
    path_str = ".".join(payload_path)
    if "rendered_full_result.transition_visualization_data" in path_str:
        return (0, len(payload_path))
    if "search_result.rendered_result.transition_visualization_data" in path_str:
        return (1, len(payload_path))
    if "rendered_result.transition_visualization_data" in path_str:
        return (2, len(payload_path))
    return (9, len(payload_path))


def find_transition_payload(pair_dir: str | Path) -> tuple[Path, tuple[str, ...], dict, dict | list]:
    pair_dir = Path(pair_dir).expanduser().resolve()
    if not pair_dir.exists():
        raise FileNotFoundError(f"Pair directory does not exist: {pair_dir}")
    if not pair_dir.is_dir():
        raise NotADirectoryError(f"Expected a pair directory, got: {pair_dir}")

    json_files = _iter_result_json_files(pair_dir)
    if not json_files:
        raise FileNotFoundError(f"No JSON files found under pair directory: {pair_dir}")

    best_match: tuple[tuple[int, int], Path, tuple[str, ...], dict, dict | list] | None = None
    for json_path in json_files:
        payload_root = _load_json(json_path)
        payloads = _collect_transition_payloads(payload_root)
        for payload_path, payload in payloads:
            priority = _payload_priority(payload_path)
            candidate = (priority, json_path, payload_path, payload, payload_root)
            if best_match is None or candidate[0] < best_match[0]:
                best_match = candidate

    if best_match is None:
        raise ValueError(
            "No transition_visualization_data payload was found in the pair directory. "
            "Expected a rendered search result JSON."
        )

    _, json_path, payload_path, payload, payload_root = best_match
    return json_path, payload_path, payload, payload_root


def _resolve_default_filename(
    *,
    payload_root: dict | list,
    requested_filename: str | None,
) -> str:
    if requested_filename:
        return str(requested_filename)

    if isinstance(payload_root, dict):
        rendered_full_result = payload_root.get("rendered_full_result")
        if isinstance(rendered_full_result, dict):
            transition_visualization = rendered_full_result.get("transition_visualization")
            if transition_visualization:
                return Path(str(transition_visualization)).name

        search_result = payload_root.get("search_result")
        if isinstance(search_result, dict):
            rendered_result = search_result.get("rendered_result")
            if isinstance(rendered_result, dict):
                transition_visualization = rendered_result.get("transition_visualization")
                if transition_visualization:
                    return Path(str(transition_visualization)).name

    return "transition_curves.png"


def _default_title_from_root(payload_root: dict | list) -> str:
    return DEFAULT_PLOT_TITLE


def _format_ticklabels(
    *,
    tick_indices: np.ndarray,
    beat_axis: np.ndarray,
    source_time_sec: np.ndarray,
    source_label: str,
    mix_time_sec: np.ndarray | None = None,
    mix_prefix_once: bool = False,
) -> list[str]:
    labels: list[str] = []
    for position, idx in enumerate(tick_indices):
        beat_value = float(beat_axis[idx])
        source_value = float(source_time_sec[idx])
        lines = [f"{beat_value:.2f}", f"{source_label} {source_value:.2f}s"]
        if mix_time_sec is not None:
            mix_value = float(mix_time_sec[idx])
            mix_line = f"Mix {mix_value:.2f}s" if (not mix_prefix_once or position == 0) else f"{mix_value:.2f}s"
            lines.append(mix_line)
        labels.append("\n".join(lines))
    return labels


def save_transition_curves_from_payload(
    *,
    payload: dict,
    output_path: str | Path,
    plot_title: str = DEFAULT_PLOT_TITLE,
) -> Path:
    stems = tuple(str(stem) for stem in payload.get("stems", {}).keys())
    if not stems:
        raise ValueError("transition_visualization_data does not contain any stems")

    hop = int(payload["hop"])
    beat_axis = np.asarray(payload["beat_axis"], dtype=np.float32)
    a_time_sec = np.asarray(payload["a_time_sec"], dtype=np.float32)
    b_time_sec = np.asarray(payload["b_time_sec"], dtype=np.float32)
    mix_time_sec = np.asarray(payload["mix_time_sec"], dtype=np.float32)
    num_steps = int(payload.get("num_steps", len(beat_axis)))

    if len(beat_axis) != num_steps:
        raise ValueError(f"beat_axis length does not match num_steps: {len(beat_axis)} != {num_steps}")
    if len(a_time_sec) != num_steps or len(b_time_sec) != num_steps or len(mix_time_sec) != num_steps:
        raise ValueError("time axes do not match num_steps in transition_visualization_data")

    fig, axes = plt.subplots(
        nrows=len(stems),
        ncols=2,
        figsize=(16, 14),
        sharex="col",
    )

    axes_array = np.asarray(axes, dtype=object)
    if axes_array.ndim == 1:
        axes_array = axes_array.reshape(1, -1)

    for row, stem in enumerate(stems):
        a_ax = axes_array[row, 0]
        b_ax = axes_array[row, 1]
        stem_payload = payload["stems"][stem]

        a_rms = np.asarray(stem_payload["a_rms_db"], dtype=np.float32)
        b_rms = np.asarray(stem_payload["b_rms_db"], dtype=np.float32)
        a_gain = np.asarray(stem_payload["a_gain_db"], dtype=np.float32)
        b_gain = np.asarray(stem_payload["b_gain_db"], dtype=np.float32)
        a_effective = np.asarray(stem_payload["a_effective_db"], dtype=np.float32)
        b_effective = np.asarray(stem_payload["b_effective_db"], dtype=np.float32)

        if any(len(arr) != num_steps for arr in (a_rms, b_rms, a_gain, b_gain, a_effective, b_effective)):
            raise ValueError(f"Stem payload for {stem} does not match num_steps={num_steps}")

        a_ax.plot(beat_axis, a_rms, label="rms", linewidth=1.8, color="#555555")
        a_ax.plot(beat_axis, a_gain, label="gain", linewidth=1.8, color="#1f77b4")
        a_ax.plot(beat_axis, a_effective, label="rms+gain", linewidth=2.0, color="#d62728")
        a_ax.set_title(f"A {stem}", fontsize=SUBPLOT_TITLE_FONT_SIZE, pad=8)
        a_ax.set_ylabel("dB", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=8)
        a_ax.grid(True, alpha=0.25)

        b_ax.plot(beat_axis, b_rms, label="rms", linewidth=1.8, color="#555555")
        b_ax.plot(beat_axis, b_gain, label="gain", linewidth=1.8, color="#1f77b4")
        b_ax.plot(beat_axis, b_effective, label="rms+gain", linewidth=2.0, color="#d62728")
        b_ax.set_title(f"B {stem}", fontsize=SUBPLOT_TITLE_FONT_SIZE, pad=8)
        b_ax.grid(True, alpha=0.25)

        if row == 0:
            a_ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
            b_ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)

    tick_indices = _pick_time_tick_indices(num_steps=num_steps, hop=hop)
    xticks = beat_axis[tick_indices]
    a_tick_labels = _format_ticklabels(
        tick_indices=tick_indices,
        beat_axis=beat_axis,
        source_time_sec=a_time_sec,
        mix_time_sec=mix_time_sec,
        source_label="A",
        mix_prefix_once=True,
    )
    b_tick_labels = _format_ticklabels(
        tick_indices=tick_indices,
        beat_axis=beat_axis,
        source_time_sec=b_time_sec,
        mix_time_sec=mix_time_sec,
        source_label="B",
        mix_prefix_once=True,
    )
    axes_array[-1, 0].set_xlabel("Beat / A Time / Mix Time", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=10)
    axes_array[-1, 0].set_xticks(xticks)
    axes_array[-1, 0].set_xticklabels(a_tick_labels, fontsize=TICK_LABEL_FONT_SIZE)
    axes_array[-1, 1].set_xlabel("Beat / B Time / Mix Time", fontsize=AXIS_LABEL_FONT_SIZE, labelpad=10)
    axes_array[-1, 1].set_xticks(xticks)
    axes_array[-1, 1].set_xticklabels(b_tick_labels, fontsize=TICK_LABEL_FONT_SIZE)

    if beat_axis.size:
        x_max = float(beat_axis[-1])
        for ax in axes_array.flat:
            ax.set_xlim(0.0, x_max)
            ax.tick_params(axis="x", labelrotation=0, labelsize=TICK_LABEL_FONT_SIZE, pad=6)
            ax.tick_params(axis="y", labelsize=TICK_LABEL_FONT_SIZE)

    fig.suptitle(str(plot_title), fontsize=TITLE_FONT_SIZE, y=0.979)
    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.976), pad=1.35)

    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=160, bbox_inches="tight", pad_inches=SAVEFIG_PAD_INCHES)
    plt.close(fig)
    return output_file


def redraw_transition_curves_from_pair_dir(
    *,
    pair_dir: str | Path,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    plot_title: str | None = None,
) -> Path:
    pair_dir = Path(pair_dir).expanduser().resolve()
    json_path, payload_path, payload, payload_root = find_transition_payload(pair_dir)

    resolved_output_dir = pair_dir if output_dir is None else Path(output_dir).expanduser().resolve()
    resolved_filename = _resolve_default_filename(
        payload_root=payload_root,
        requested_filename=filename,
    )
    resolved_title = str(plot_title) if plot_title else _default_title_from_root(payload_root)
    output_path = resolved_output_dir / resolved_filename

    saved_path = save_transition_curves_from_payload(
        payload=payload,
        output_path=output_path,
        plot_title=resolved_title,
    )
    print(
        f"redrawn: json={json_path} payload={'.'.join(payload_path)} output={saved_path}"
    )
    return saved_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Redraw transition-curve figures from a single pair output directory."
    )
    parser.add_argument(
        "pair_dir",
        help="A single pair result directory containing a rendered result JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. Defaults to the input pair directory.",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Optional output filename. Defaults to the original transition-curve filename when available.",
    )
    parser.add_argument(
        "--title",
        dest="plot_title",
        default=None,
        help="Optional plot title override.",
    )
    args = parser.parse_args()

    redraw_transition_curves_from_pair_dir(
        pair_dir=args.pair_dir,
        output_dir=args.output_dir,
        filename=args.filename,
        plot_title=args.plot_title,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

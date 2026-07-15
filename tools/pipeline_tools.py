from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_ROOT_DIR = Path("./output")


def shift_points_db(points_db, offset_sec: float):
    return [(float(t_sec) + float(offset_sec), float(db)) for t_sec, db in points_db]


def _pick_time_tick_indices(num_steps: int, hop: int) -> np.ndarray:
    if num_steps <= 0:
        return np.zeros((0,), dtype=np.int32)

    if hop <= 0:
        raise ValueError(f"hop must be positive, got {hop}")

    if num_steps <= hop * 8:
        beat_stride = 1
    elif num_steps <= hop * 16:
        beat_stride = 2
    elif num_steps <= hop * 32:
        beat_stride = 4
    else:
        beat_stride = 8

    tick_indices = list(range(0, num_steps, hop * beat_stride))
    if tick_indices[-1] != num_steps - 1:
        tick_indices.append(num_steps - 1)
    return np.asarray(tick_indices, dtype=np.int32)


def _format_multi_time_ticklabels(
    *,
    tick_indices: np.ndarray,
    beat_axis: np.ndarray,
    source_time_sec: np.ndarray,
    mix_time_sec: np.ndarray,
    source_label: str,
) -> list[str]:
    labels: list[str] = []
    for idx in tick_indices:
        beat_value = float(beat_axis[idx])
        source_value = float(source_time_sec[idx])
        mix_value = float(mix_time_sec[idx])
        labels.append(
            f"{beat_value:.2f}\n{source_label} {source_value:.2f}s\nMix {mix_value:.2f}s"
        )
    return labels


def _sanitize_output_dir_name(name: str) -> str:
    sanitized = "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
        for ch in str(name).strip()
    )
    sanitized = sanitized.strip("._")
    return sanitized or "unnamed"


def resolve_named_output_dir_path(
    *,
    output_root_dir: Path = OUTPUT_ROOT_DIR,
    run_name: str,
) -> Path:
    return output_root_dir / _sanitize_output_dir_name(run_name)


def create_run_output_dir(
    *,
    output_root_dir: Path = OUTPUT_ROOT_DIR,
    experiment_name: str | None = None,
    run_name: str | None = None,
    exist_ok: bool = False,
) -> Path:
    if run_name is not None:
        run_dir = resolve_named_output_dir_path(
            output_root_dir=output_root_dir,
            run_name=run_name,
        )
    else:
        dir_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if experiment_name:
            dir_name = f"{dir_name}_{_sanitize_output_dir_name(experiment_name)}"
        run_dir = output_root_dir / dir_name
    run_dir.mkdir(parents=True, exist_ok=bool(exist_ok))
    return run_dir


def copy_source_tracks_to_run_dir(
    *,
    run_dir: Path,
    copy_sources: bool,
    track_paths: tuple[str, ...],
) -> None:
    if not copy_sources:
        return

    source_dir = run_dir / "source_tracks"
    source_dir.mkdir(parents=True, exist_ok=True)
    for track_path in track_paths:
        src = Path(track_path)
        shutil.copy2(src, source_dir / src.name)


def save_transition_visualization(
    *,
    output_path: str,
    hop: int,
    mix_beats: int,
    a_stem_features: dict,
    b_stem_features: dict,
    best_candidate,
    mix_time_sec: np.ndarray | None = None,
) -> str:
    stems = ("drums", "vocals", "bass", "other")
    num_steps = len(best_candidate.a_gain_db_by_stem[stems[0]])
    beat_axis = np.arange(num_steps, dtype=np.float32) / float(hop)
    a_time_sec = np.asarray(a_stem_features[stems[0]]["time_sec"], dtype=np.float32)
    b_time_sec = np.asarray(b_stem_features[stems[0]]["time_sec"], dtype=np.float32)
    mix_time_sec_array = (
        np.asarray(mix_time_sec, dtype=np.float32)
        if mix_time_sec is not None
        else a_time_sec
    )

    if len(a_time_sec) != num_steps or len(b_time_sec) != num_steps or len(mix_time_sec_array) != num_steps:
        raise ValueError(
            "Visualization time axes must match candidate step count: "
            f"num_steps={num_steps}, A={len(a_time_sec)}, B={len(b_time_sec)}, Mix={len(mix_time_sec_array)}"
        )

    fig, axes = plt.subplots(
        nrows=len(stems),
        ncols=2,
        figsize=(16, 14),
        sharex="col",
    )

    for row, stem in enumerate(stems):
        a_ax = axes[row, 0]
        b_ax = axes[row, 1]

        a_rms = np.asarray(a_stem_features[stem][f"{stem}_rms_db"], dtype=np.float32)
        b_rms = np.asarray(b_stem_features[stem][f"{stem}_rms_db"], dtype=np.float32)
        a_gain = np.asarray(best_candidate.a_gain_db_by_stem[stem], dtype=np.float32)
        b_gain = np.asarray(best_candidate.b_gain_db_by_stem[stem], dtype=np.float32)

        a_effective = a_rms + a_gain
        b_effective = b_rms + b_gain

        a_ax.plot(beat_axis, a_rms, label="rms", linewidth=1.8, color="#555555")
        a_ax.plot(beat_axis, a_gain, label="gain", linewidth=1.8, color="#1f77b4")
        a_ax.plot(beat_axis, a_effective, label="rms+gain", linewidth=2.0, color="#d62728")
        a_ax.set_title(f"A {stem}")
        a_ax.set_ylabel("dB")
        a_ax.grid(True, alpha=0.25)

        b_ax.plot(beat_axis, b_rms, label="rms", linewidth=1.8, color="#555555")
        b_ax.plot(beat_axis, b_gain, label="gain", linewidth=1.8, color="#1f77b4")
        b_ax.plot(beat_axis, b_effective, label="rms+gain", linewidth=2.0, color="#d62728")
        b_ax.set_title(f"B {stem}")
        b_ax.grid(True, alpha=0.25)

        if row == 0:
            a_ax.legend(loc="best")
            b_ax.legend(loc="best")

    tick_indices = _pick_time_tick_indices(num_steps=num_steps, hop=hop)
    xticks = beat_axis[tick_indices]
    a_tick_labels = _format_multi_time_ticklabels(
        tick_indices=tick_indices,
        beat_axis=beat_axis,
        source_time_sec=a_time_sec,
        mix_time_sec=mix_time_sec_array,
        source_label="A",
    )
    b_tick_labels = _format_multi_time_ticklabels(
        tick_indices=tick_indices,
        beat_axis=beat_axis,
        source_time_sec=b_time_sec,
        mix_time_sec=mix_time_sec_array,
        source_label="B",
    )
    axes[-1, 0].set_xlabel("Beat / A Time / Mix Time")
    axes[-1, 0].set_xticks(xticks)
    axes[-1, 0].set_xticklabels(a_tick_labels)
    axes[-1, 1].set_xlabel("Beat / B Time / Mix Time")
    axes[-1, 1].set_xticks(xticks)
    axes[-1, 1].set_xticklabels(b_tick_labels)

    if beat_axis.size:
        x_max = float(beat_axis[-1])
        for ax in axes.flat:
            ax.set_xlim(0.0, x_max)
            ax.tick_params(axis="x", labelrotation=0, labelsize=8)

    fig.suptitle("Transition stem curves by beat and time", fontsize=16)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.98))

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=160)
    plt.close(fig)
    return str(output_file)


def save_ga_convergence_visualization(
    *,
    output_path: str,
    convergence_history,
    title: str = "GA Convergence",
) -> str:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    if not convergence_history:
        ax.text(0.5, 0.5, "No GA history available", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    else:
        generations = np.asarray([int(point.generation) for point in convergence_history], dtype=np.int32)
        generation_best = np.asarray(
            [
                float(point.generation_best_fitness)
                if np.isfinite(point.generation_best_fitness)
                else np.nan
                for point in convergence_history
            ],
            dtype=np.float32,
        )
        best_so_far = np.asarray(
            [
                float(point.best_so_far_fitness)
                if np.isfinite(point.best_so_far_fitness)
                else np.nan
                for point in convergence_history
            ],
            dtype=np.float32,
        )

        ax.plot(generations, generation_best, linewidth=1.8, color="#1f77b4", label="Generation Best")
        ax.plot(generations, best_so_far, linewidth=2.2, color="#d62728", label="Best So Far")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness / Score")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        ax.set_title(str(title))

    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)
    return str(output_file)

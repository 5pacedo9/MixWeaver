from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from analysis.cache_paths import resolve_cache_root  # noqa: E402


OUTPUT_ROOT_DIR = PROJECT_ROOT_DIR / "output"
DEFAULT_HOP = 4
DEFAULT_STEMS = ("drums", "vocals", "bass", "other")
DEFAULT_MIX_CROP_PADDING_SEC = 30.0
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEVICE_CHOICES = ("auto", "cuda", "cpu")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MixWeaver's single-pair intro/outro GA search pipeline."
    )
    parser.add_argument("--track-a", required=True, help="Outgoing source track.")
    parser.add_argument("--track-b", required=True, help="Incoming source track.")
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_root",
        default=str(OUTPUT_ROOT_DIR),
        help="Root directory for timestamped run folders (default: %(default)s).",
    )
    parser.add_argument("--run-name", default=None, help="Optional deterministic run directory name.")
    parser.add_argument(
        "--dj-root",
        default=None,
        help="Audio-library root used to map tracks into Analysis/Stems caches.",
    )
    parser.add_argument(
        "--analysis-root",
        default=None,
        help="Precomputed Analysis root. Requires --dj-root.",
    )
    parser.add_argument(
        "--stems-root",
        default=None,
        help="Precomputed Stems root. Requires --dj-root.",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="Demucs device; auto selects CUDA when available, otherwise CPU.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--hop", type=int, default=DEFAULT_HOP)
    parser.add_argument(
        "--mix-crop-padding-sec",
        type=float,
        default=DEFAULT_MIX_CROP_PADDING_SEC,
    )
    parser.add_argument(
        "--copy-source-tracks",
        action="store_true",
        help="Copy source audio into the run directory. Do not use for public artifacts without permission.",
    )
    return parser


def _validated_input_path(value: str, *, label: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {path}")
    return path


def _validated_optional_directory(value: str | None, *, label: str) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {path}")
    return path


def _validate_cache_layout(
    *,
    track_paths: Sequence[Path],
    dj_root: Path | None,
    analysis_root: str | Path | None,
    stems_root: str | Path | None,
) -> None:
    if (analysis_root is not None or stems_root is not None) and dj_root is None:
        raise ValueError("--dj-root is required with --analysis-root or --stems-root.")
    if dj_root is None:
        return
    for track_path in track_paths:
        try:
            track_path.relative_to(dj_root)
        except ValueError as exc:
            raise ValueError(f"Track '{track_path}' is not inside --dj-root '{dj_root}'.") from exc


def run_search_pipeline(
    *,
    track_a_path: str | Path,
    track_b_path: str | Path,
    output_root_dir: str | Path = OUTPUT_ROOT_DIR,
    run_name: str | None = None,
    copy_sources: bool = False,
    hop: int = DEFAULT_HOP,
    stems: Sequence[str] = DEFAULT_STEMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    mix_crop_padding_sec: float = DEFAULT_MIX_CROP_PADDING_SEC,
    dj_root: str | Path | None = None,
    analysis_root: str | Path | None = None,
    stems_root: str | Path | None = None,
    device: str = "auto",
) -> dict[str, object]:
    track_a_file = _validated_input_path(str(track_a_path), label="track-a")
    track_b_file = _validated_input_path(str(track_b_path), label="track-b")
    dj_root_path = _validated_optional_directory(
        None if dj_root is None else str(dj_root),
        label="dj-root",
    )
    _validate_cache_layout(
        track_paths=(track_a_file, track_b_file),
        dj_root=dj_root_path,
        analysis_root=analysis_root,
        stems_root=stems_root,
    )
    if hop <= 0:
        raise ValueError(f"hop must be positive, got {hop}")
    normalized_seeds = tuple(int(seed) for seed in seeds)
    if not normalized_seeds:
        raise ValueError("At least one seed is required.")

    resolved_analysis_root = None
    resolved_stems_root = None
    if dj_root_path is not None:
        resolved_analysis_root = resolve_cache_root(
            dj_root_path,
            analysis_root,
            default_name="Analysis",
        )
        resolved_stems_root = resolve_cache_root(
            dj_root_path,
            stems_root,
            default_name="Stems",
        )

    # Heavy audio dependencies are imported lazily so `--help` and input
    # validation work before the scientific/audio environment is installed.
    from experiments.analysis_exports import build_search_pipeline_analysis_rows, write_csv_rows
    from experiments.common import serialize_search_window, serialize_track_summary
    from experiments.search_pipeline_utils import (
        build_intro_outro_search_window,
        build_search_config_snapshot,
        prepare_tracks_for_search,
        render_search_result,
        run_ga_search_for_window,
        save_search_ga_convergence,
        serialize_search_result_summary,
    )
    from tools import create_run_output_dir

    run_dir = create_run_output_dir(
        output_root_dir=Path(output_root_dir).expanduser().resolve(),
        experiment_name="searching_pipeline",
        run_name=run_name,
    )
    print("run_output_dir:", run_dir)
    print("step 1/4: preparing tracks and shared analysis...")
    track_a, track_b = prepare_tracks_for_search(
        track_a_path=str(track_a_file),
        track_b_path=str(track_b_file),
        run_dir=run_dir,
        copy_sources=copy_sources,
        stems=stems,
        dj_root=dj_root_path,
        analysis_root=resolved_analysis_root,
        stems_root=resolved_stems_root,
        device=device,
    )
    search_window = build_intro_outro_search_window(track_a=track_a, track_b=track_b)

    print(f"step 2/4: running GA search for {len(normalized_seeds)} seeds...")
    seed_results: list[dict[str, object]] = []
    best_seed: int | None = None
    best_score = float("-inf")
    best_artifacts = None
    for seed in normalized_seeds:
        print(f"  - seed={seed}")
        artifacts = run_ga_search_for_window(
            track_a=track_a,
            track_b=track_b,
            search_window=search_window,
            hop=hop,
            stems=stems,
            random_seed_override=seed,
        )
        seed_result = serialize_search_result_summary(
            artifacts=artifacts,
            config_snapshot=build_search_config_snapshot(
                hop=hop,
                stems=stems,
                group_banks=artifacts.group_banks,
                total_search_space=artifacts.total_search_space,
                random_seed_override=seed,
                extra_search_params={
                    "mode": "intro_outro",
                    "mix_beats": int(search_window.mix_beats),
                    "mix_crop_padding_sec": float(mix_crop_padding_sec),
                },
            ),
            extra={"seed": seed},
        )
        seed_result["seed"] = seed
        seed_results.append(seed_result)
        if seed_result["status"] == "ok" and float(seed_result["total_score"]) > best_score:
            best_score = float(seed_result["total_score"])
            best_seed = seed
            best_artifacts = artifacts

    if best_artifacts is None or best_seed is None:
        print("No feasible candidate found.")
        result_summary: dict[str, object] = {
            "status": "no_feasible_candidate",
            "seed_results": seed_results,
        }
    else:
        ga_convergence_visualization = save_search_ga_convergence(
            artifacts=best_artifacts,
            output_dir=run_dir,
            output_prefix="intro_outro",
        )
        rendered_result = render_search_result(
            track_a=track_a,
            track_b=track_b,
            search_window=search_window,
            artifacts=best_artifacts,
            output_dir=run_dir,
            output_prefix="intro_outro",
            mix_crop_padding_sec=mix_crop_padding_sec,
        )
        result_summary = serialize_search_result_summary(
            artifacts=best_artifacts,
            config_snapshot=build_search_config_snapshot(
                hop=hop,
                stems=stems,
                group_banks=best_artifacts.group_banks,
                total_search_space=best_artifacts.total_search_space,
                random_seed_override=best_seed,
                extra_search_params={
                    "mode": "intro_outro",
                    "mix_beats": int(search_window.mix_beats),
                    "mix_crop_padding_sec": float(mix_crop_padding_sec),
                    "selection": "best_of_k",
                },
            ),
            ga_convergence_visualization=ga_convergence_visualization,
            rendered_result=rendered_result,
            extra={"best_seed": best_seed},
        )
        result_summary["best_seed"] = best_seed
        result_summary["seed_results"] = seed_results
        print("best_seed:", best_seed)
        print("best_candidate_id:", result_summary["best_candidate_id"])
        print("best_total_score:", result_summary["best_total_score"])
        print("best_total_penalty:", result_summary["best_total_penalty"])

    print("step 3/4: writing summary json...")
    summary: dict[str, object] = {
        "pipeline_name": "searching_pipeline",
        "mode": "intro_outro",
        "run_dir": str(run_dir),
        "track_a_path": str(track_a.file_path),
        "track_b_path": str(track_b.file_path),
        "track_a": serialize_track_summary(track_a),
        "track_b": serialize_track_summary(track_b),
        "seeds": list(normalized_seeds),
        "search_window": serialize_search_window(search_window),
        "search_result": result_summary,
        "runtime_config": {
            "device": str(device),
            "dj_root": None if dj_root_path is None else str(dj_root_path),
            "analysis_root": None if resolved_analysis_root is None else str(resolved_analysis_root),
            "stems_root": None if resolved_stems_root is None else str(resolved_stems_root),
            "copy_sources": bool(copy_sources),
        },
    }
    analysis_csv_path = write_csv_rows(
        output_path=run_dir / "searching_pipeline_analysis.csv",
        rows=build_search_pipeline_analysis_rows(summary),
        metadata={
            "source_run_dir": str(run_dir),
            "score_scope": "search_result",
            "seed_aggregation": "best_of_k",
        },
    )
    summary["analysis_exports"] = {"analysis_csv": analysis_csv_path}
    output_path = run_dir / "searching_pipeline_result.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print("searching_pipeline_result:", output_path)
    print("step 4/4: done")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    run_search_pipeline(
        track_a_path=args.track_a,
        track_b_path=args.track_b,
        output_root_dir=args.output_root,
        run_name=args.run_name,
        copy_sources=args.copy_source_tracks,
        hop=args.hop,
        seeds=args.seeds,
        mix_crop_padding_sec=args.mix_crop_padding_sec,
        dj_root=args.dj_root,
        analysis_root=args.analysis_root,
        stems_root=args.stems_root,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

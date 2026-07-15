from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import traceback
from typing import Callable, Mapping, Sequence


def normalize_index_value(value: object) -> int | None:
    if value is None:
        return None
    int_value = int(value)
    return None if int_value < 0 else int_value


def serialize_track_summary(track) -> dict[str, object]:
    file_path = Path(str(track.file_path))
    intro_start_idx = normalize_index_value(getattr(track, "intro_startIdx", None))
    intro_end_idx = normalize_index_value(getattr(track, "intro_endIdx", None))
    outro_start_idx = normalize_index_value(getattr(track, "outro_startIdx", None))
    outro_end_idx = normalize_index_value(getattr(track, "outro_endIdx", None))
    return {
        "file_path": str(track.file_path),
        "file_name": file_path.name,
        "track_id": file_path.stem,
        "bpm": None if track.bpm is None else float(track.bpm),
        "key": None if track.key is None else str(track.key),
        "length_sec": None if track.length is None else float(track.length),
        "modified": bool(track.modified),
        "modified_path": None if track.modified_path is None else str(track.modified_path),
        "target_bpm": None if track.target_bpm is None else float(track.target_bpm),
        "target_key": None if track.target_key is None else str(track.target_key),
        "stretched_length_sec": None if track.stretched_length is None else float(track.stretched_length),
        "intro": {
            "start_idx": intro_start_idx,
            "end_idx": intro_end_idx,
            "length_beats": (
                None
                if intro_start_idx is None or intro_end_idx is None
                else int(intro_end_idx - intro_start_idx + 1)
            ),
        },
        "outro": {
            "start_idx": outro_start_idx,
            "end_idx": outro_end_idx,
            "length_beats": (
                None
                if outro_start_idx is None or outro_end_idx is None
                else int(outro_end_idx - outro_start_idx + 1)
            ),
        },
        "num_segments": int(len(getattr(track, "segments_idx", []))),
        "segments_idx": list(getattr(track, "segments_idx", [])),
    }


def serialize_search_window(search_window) -> dict[str, object]:
    return {
        "mix_beats": int(search_window.mix_beats),
        "a_mix_start_idx": int(search_window.a_mix_start_idx),
        "a_mix_end_idx": int(search_window.a_mix_end_idx),
        "b_mix_start_idx": int(search_window.b_mix_start_idx),
        "b_mix_end_idx": int(search_window.b_mix_end_idx),
        "a_start_sec": float(search_window.a_start_sec),
        "a_end_sec": float(search_window.a_end_sec),
        "b_start_sec": float(search_window.b_start_sec),
        "b_end_sec": float(search_window.b_end_sec),
        "mix_duration_sec": float(search_window.mix_duration),
        "total_length_sec": float(search_window.total_length),
    }


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_value = float(sum(float(value) for value in values) / len(values))
    variance = sum((float(value) - mean_value) ** 2 for value in values) / len(values)
    return mean_value, float(variance ** 0.5)


def serialize_ga_convergence_history(convergence_history: Sequence[object] | None) -> list[dict[str, object]]:
    if not convergence_history:
        return []
    return [
        {
            "generation": int(point.generation),
            "generation_best_fitness": float(point.generation_best_fitness),
            "best_so_far_fitness": float(point.best_so_far_fitness),
            "feasible_population": int(point.feasible_population),
            "evaluated_unique": int(point.evaluated_unique),
        }
        for point in convergence_history
    ]


def find_best_seed_result(seed_results: Sequence[object]) -> object | None:
    feasible_seed_results = [
        seed_result
        for seed_result in seed_results
        if getattr(seed_result, "total_score", None) is not None
    ]
    if not feasible_seed_results:
        return None
    return max(feasible_seed_results, key=lambda seed_result: float(seed_result.total_score))


def seed_or_default_config_snapshot(seed_results: Sequence[object]) -> dict[str, object]:
    for seed_result in seed_results:
        config_snapshot = getattr(seed_result, "config_snapshot", None)
        if config_snapshot:
            return dict(config_snapshot)
    return {}


def is_better_seed_result(
    seed_result,
    best_artifacts,
) -> bool:
    if getattr(seed_result, "total_score", None) is None:
        return False
    if best_artifacts is None or best_artifacts.result.best_soft_result is None:
        return True
    return float(seed_result.total_score) > float(best_artifacts.result.best_soft_result.total_score)


def serialize_ablation_result(result) -> dict[str, object]:
    result_dict = asdict(result)
    best_seed_result = find_best_seed_result(result.seed_results)
    result_dict["summary"] = {
        "num_seeds": int(len(result.seed_results)),
        "num_successful_seeds": int(
            sum(1 for seed_result in result.seed_results if seed_result.total_score is not None)
        ),
        "success_rate": (
            float(
                sum(1 for seed_result in result.seed_results if seed_result.total_score is not None)
                / len(result.seed_results)
            )
            if result.seed_results
            else 0.0
        ),
        "best_seed": None if best_seed_result is None else int(best_seed_result.seed),
        "best_seed_total_score": None if best_seed_result is None else float(best_seed_result.total_score),
        "best_seed_total_penalty": None if best_seed_result is None else float(best_seed_result.total_penalty),
        "runtime_sec": result.runtime_sec,
        "ga_convergence_visualization": result.ga_convergence_visualization,
        "component_names": sorted(result.component_scores_mean.keys()),
    }
    return result_dict


def prune_pair_dependent_search_snapshot(config_snapshot: Mapping[str, object]) -> dict[str, object]:
    pruned = {
        str(key): value
        for key, value in dict(config_snapshot).items()
    }
    search_snapshot = pruned.get("search")
    if isinstance(search_snapshot, Mapping):
        search_copy = {
            str(key): value
            for key, value in dict(search_snapshot).items()
            if key not in {"group_bank_sizes", "total_search_space", "mix_beats"}
        }
        pruned["search"] = search_copy
    return pruned


def normalize_config_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): normalize_config_value(nested_value)
            for key, nested_value in sorted(dict(value).items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [normalize_config_value(item) for item in value]
    return value


def config_values_match(expected: object, actual: object) -> bool:
    return normalize_config_value(expected) == normalize_config_value(actual)


def resolve_batch_run_dir(
    *,
    output_root_dir: Path,
    experiment_name: str,
    create_run_dir: Callable[..., Path],
    resume_run_dir: str | Path | None,
    allowed_experiment_names: Sequence[str] = (),
) -> Path:
    if resume_run_dir is None:
        return create_run_dir(
            output_root_dir=output_root_dir,
            experiment_name=experiment_name,
        )

    run_dir = Path(resume_run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"resume_run_dir does not exist: {run_dir}")
    if not run_dir.is_dir():
        raise NotADirectoryError(f"resume_run_dir is not a directory: {run_dir}")
    detected_names = _detect_experiment_names_in_run_dir(run_dir)
    allowed_names = {str(name) for name in allowed_experiment_names if str(name).strip()}
    if detected_names and allowed_names and not detected_names.issubset(allowed_names):
        raise ValueError(
            "resume_run_dir contains results from a different experiment type. "
            f"allowed={sorted(allowed_names)} detected={sorted(detected_names)} path={run_dir}"
        )
    return run_dir


def scan_resumable_pairs(
    *,
    selected_pairs: Sequence[object],
    result_path_getter: Callable[[object], Path],
    load_result: Callable[[Path], dict[str, object]],
    build_expected_config: Callable[[object], Mapping[str, object]],
    is_resumable: Callable[[Mapping[str, object], Mapping[str, object]], bool],
    invalid_result_label: str,
    pair_run_dir_getter: Callable[[object], Path] | None = None,
) -> tuple[dict[str, dict[str, object]], list[object]]:
    resumed: dict[str, dict[str, object]] = {}
    pending: list[object] = []
    for pair in selected_pairs:
        pair_id = str(getattr(pair, "pair_id"))
        result_json_path = result_path_getter(pair)
        if not result_json_path.exists():
            _reset_pair_run_dir(
                None if pair_run_dir_getter is None else pair_run_dir_getter(pair)
            )
            pending.append(pair)
            continue
        try:
            result_payload = load_result(result_json_path)
        except Exception as exc:
            print(
                f"  - resume ignored for {pair_id}: failed to read {invalid_result_label} "
                f"({type(exc).__name__}: {exc})"
            )
            _reset_pair_run_dir(
                None if pair_run_dir_getter is None else pair_run_dir_getter(pair)
            )
            pending.append(pair)
            continue
        expected_config = build_expected_config(pair)
        if is_resumable(result_payload, expected_config):
            resumed[pair_id] = result_payload
            continue
        print(
            f"  - resume ignored for {pair_id}: "
            f"{invalid_result_label} missing completion marker or config mismatch"
        )
        _reset_pair_run_dir(
            None if pair_run_dir_getter is None else pair_run_dir_getter(pair)
        )
        pending.append(pair)
    return resumed, pending


def load_pair_result_from_resume_or_jobs(
    *,
    pair,
    resumed_results_by_pair_id: Mapping[str, dict[str, object]],
    pending_results_by_pair_id: Mapping[str, dict[str, object]],
    load_result_from_job: Callable[[dict[str, object]], dict[str, object]],
) -> tuple[dict[str, object] | None, str | None, dict[str, object] | None]:
    pair_id = str(getattr(pair, "pair_id"))
    pair_result = resumed_results_by_pair_id.get(pair_id)
    result_origin = "resumed" if pair_result is not None else "fresh"
    if pair_result is None:
        job_result = pending_results_by_pair_id.get(pair_id)
        if job_result is None:
            return None, None, {
                "pair_id": pair_id,
                "track_a_path": getattr(pair, "track_a_path"),
                "track_b_path": getattr(pair, "track_b_path"),
                "notes": getattr(pair, "notes"),
                "tags": list(getattr(pair, "tags")),
                "error_type": "MissingJobResult",
                "error_message": "Pair was not resumed and no pending job result was found.",
                "traceback": None,
            }
        if not bool(job_result.get("ok")):
            return None, None, {
                "pair_id": pair_id,
                "track_a_path": getattr(pair, "track_a_path"),
                "track_b_path": getattr(pair, "track_b_path"),
                "notes": getattr(pair, "notes"),
                "tags": list(getattr(pair, "tags")),
                "error_type": job_result.get("error_type"),
                "error_message": job_result.get("error_message"),
                "traceback": job_result.get("traceback"),
            }
        pair_result = load_result_from_job(job_result)
    if not isinstance(pair_result, dict):
        return None, None, {
            "pair_id": pair_id,
            "track_a_path": getattr(pair, "track_a_path"),
            "track_b_path": getattr(pair, "track_b_path"),
            "notes": getattr(pair, "notes"),
            "tags": list(getattr(pair, "tags")),
            "error_type": "InvalidSummary",
            "error_message": "Loaded pair result is not a JSON object.",
            "traceback": None,
        }
    return pair_result, result_origin, None


def _detect_experiment_names_in_run_dir(run_dir: Path) -> set[str]:
    experiment_names: set[str] = set()
    candidate_paths: list[Path] = []
    candidate_paths.extend(path for path in run_dir.glob("*.json") if path.is_file())
    candidate_paths.extend(path for path in run_dir.glob("*/*.json") if path.is_file())
    for json_path in candidate_paths:
        try:
            with json_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            continue
        if isinstance(payload, Mapping):
            experiment_name = payload.get("experiment_name")
            if isinstance(experiment_name, str) and experiment_name.strip():
                experiment_names.add(experiment_name.strip())
    return experiment_names


def _reset_pair_run_dir(run_dir: Path | None) -> None:
    if run_dir is None or not run_dir.exists():
        return
    shutil.rmtree(run_dir, ignore_errors=False)


def run_parallel_batch_jobs(
    *,
    jobs: Sequence[object],
    worker: Callable[[object], object],
    max_workers: int,
    progress_label: str,
    job_name_getter: Callable[[object], str],
    continue_on_error: bool = False,
) -> list[dict[str, object]]:
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
    if int(max_workers) <= 1:
        results: list[dict[str, object]] = []
        for index, job in enumerate(jobs, start=1):
            job_name = job_name_getter(job)
            print(f"  - [{index}/{len(jobs)}] started: {job_name}")
            try:
                results.append(
                    {
                        "ok": True,
                        "job_name": job_name,
                        "result": worker(job),
                    }
                )
            except Exception as exc:
                print(f"  - [{index}/{len(jobs)}] failed: {job_name}")
                if not continue_on_error:
                    raise
                results.append(
                    {
                        "ok": False,
                        "job_name": job_name,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                    }
                )
                continue
            print(f"  - [{index}/{len(jobs)}] finished: {job_name}")
        return results

    total_jobs = len(jobs)
    print(f"using process pool: max_workers={int(max_workers)}")
    results: list[dict[str, object] | None] = [None] * total_jobs
    completed = 0
    with ProcessPoolExecutor(max_workers=int(max_workers)) as executor:
        future_to_index = {
            executor.submit(worker, job): index
            for index, job in enumerate(jobs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            completed += 1
            job_name = job_name_getter(jobs[index])
            try:
                results[index] = {
                    "ok": True,
                    "job_name": job_name,
                    "result": future.result(),
                }
            except Exception as exc:
                print(f"  - [{completed}/{total_jobs}] failed: {job_name}")
                if not continue_on_error:
                    raise
                results[index] = {
                    "ok": False,
                    "job_name": job_name,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                }
                continue
            print(f"  - [{completed}/{total_jobs}] {progress_label}: {job_name}")
    return [result for result in results if result is not None]

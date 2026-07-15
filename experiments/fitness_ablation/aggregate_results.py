from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

if __package__ in {None, ""}:
    experiments_dir = Path(__file__).resolve().parents[1]
    experiments_dir_str = str(experiments_dir)
    if experiments_dir_str not in sys.path:
        sys.path.insert(0, experiments_dir_str)
    reporting_path = Path(__file__).resolve().with_name("reporting.py")
    spec = importlib.util.spec_from_file_location("fitness_ablation_reporting", reporting_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load reporting module from: {reporting_path}")
    reporting = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reporting)
    collect_fitness_result_json_paths = reporting.collect_fitness_result_json_paths
    export_fitness_ablation_report_tables_from_results = reporting.export_fitness_ablation_report_tables_from_results
else:
    from .reporting import (
        collect_fitness_result_json_paths,
        export_fitness_ablation_report_tables_from_results,
    )


RESULTS_ROOT_DIR = Path("output/run_20260406_034758_fitness_ablation_batch")


def main() -> dict[str, str]:
    result_json_paths = collect_fitness_result_json_paths(RESULTS_ROOT_DIR)
    if not result_json_paths:
        raise FileNotFoundError(f"No fitness_ablation_results.json found under: {RESULTS_ROOT_DIR}")
    exports = export_fitness_ablation_report_tables_from_results(
        result_json_paths=result_json_paths,
        output_dir=RESULTS_ROOT_DIR,
    )
    print(json.dumps(exports, ensure_ascii=False, indent=2))
    return exports


if __name__ == "__main__":
    main()

from __future__ import annotations

from importlib import import_module

__all__ = [
    "run_candidate_ablation",
    "run_candidate_ablation_from_manifest",
    "collect_candidate_result_json_paths",
    "export_candidate_ablation_report_tables",
    "export_candidate_ablation_report_tables_from_results",
]

_LAZY_IMPORTS = {
    "run_candidate_ablation": (".run", "run_candidate_ablation"),
    "run_candidate_ablation_from_manifest": (".run", "run_candidate_ablation_from_manifest"),
    "collect_candidate_result_json_paths": (".reporting", "collect_candidate_result_json_paths"),
    "export_candidate_ablation_report_tables": (".reporting", "export_candidate_ablation_report_tables"),
    "export_candidate_ablation_report_tables_from_results": (
        ".reporting",
        "export_candidate_ablation_report_tables_from_results",
    ),
}


def __getattr__(name: str):
    try:
        module_name, attr_name = _LAZY_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))

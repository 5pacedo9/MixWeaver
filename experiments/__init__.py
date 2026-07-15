from __future__ import annotations

from importlib import import_module

__all__ = [
    "DEFAULT_HOP",
    "DEFAULT_STEMS",
    "DEFAULT_SONG_PAIR_MANIFEST",
    "SearchWindow",
    "SearchArtifacts",
    "SongPairSpec",
    "SongPairManifest",
    "prepare_tracks_for_search",
    "build_intro_outro_search_window",
    "build_search_window_from_indices",
    "extract_stem_features_for_window",
    "run_ga_search_for_window",
    "write_csv_rows",
    "build_ablation_analysis_rows",
    "build_subjective_analysis_rows",
    "load_song_pair_manifest",
    "load_song_pairs",
    "iter_song_pairs",
    "run_candidate_ablation",
    "run_candidate_ablation_from_manifest",
    "collect_candidate_result_json_paths",
    "export_candidate_ablation_report_tables",
    "export_candidate_ablation_report_tables_from_results",
    "run_fitness_ablation",
    "run_fitness_ablation_from_manifest",
    "collect_fitness_result_json_paths",
    "export_fitness_ablation_report_tables",
    "export_fitness_ablation_report_tables_from_results",
]

_LAZY_IMPORTS = {
    "DEFAULT_HOP": (".search_pipeline_utils", "DEFAULT_HOP"),
    "DEFAULT_STEMS": (".search_pipeline_utils", "DEFAULT_STEMS"),
    "SearchWindow": (".search_pipeline_utils", "SearchWindow"),
    "SearchArtifacts": (".search_pipeline_utils", "SearchArtifacts"),
    "prepare_tracks_for_search": (".search_pipeline_utils", "prepare_tracks_for_search"),
    "build_intro_outro_search_window": (".search_pipeline_utils", "build_intro_outro_search_window"),
    "build_search_window_from_indices": (".search_pipeline_utils", "build_search_window_from_indices"),
    "extract_stem_features_for_window": (".search_pipeline_utils", "extract_stem_features_for_window"),
    "run_ga_search_for_window": (".search_pipeline_utils", "run_ga_search_for_window"),
    "write_csv_rows": (".analysis_exports", "write_csv_rows"),
    "build_ablation_analysis_rows": (".analysis_exports", "build_ablation_analysis_rows"),
    "build_subjective_analysis_rows": (".analysis_exports", "build_subjective_analysis_rows"),
    "DEFAULT_SONG_PAIR_MANIFEST": (".data.exp_data", "DEFAULT_SONG_PAIR_MANIFEST"),
    "SongPairSpec": (".data.exp_data", "SongPairSpec"),
    "SongPairManifest": (".data.exp_data", "SongPairManifest"),
    "load_song_pair_manifest": (".data.exp_data", "load_song_pair_manifest"),
    "load_song_pairs": (".data.exp_data", "load_song_pairs"),
    "iter_song_pairs": (".data.exp_data", "iter_song_pairs"),
    "run_candidate_ablation": (".candidate_ablation", "run_candidate_ablation"),
    "run_candidate_ablation_from_manifest": (".candidate_ablation", "run_candidate_ablation_from_manifest"),
    "collect_candidate_result_json_paths": (".candidate_ablation", "collect_candidate_result_json_paths"),
    "export_candidate_ablation_report_tables": (".candidate_ablation", "export_candidate_ablation_report_tables"),
    "export_candidate_ablation_report_tables_from_results": (
        ".candidate_ablation",
        "export_candidate_ablation_report_tables_from_results",
    ),
    "run_fitness_ablation": (".fitness_ablation", "run_fitness_ablation"),
    "run_fitness_ablation_from_manifest": (".fitness_ablation", "run_fitness_ablation_from_manifest"),
    "collect_fitness_result_json_paths": (".fitness_ablation", "collect_fitness_result_json_paths"),
    "export_fitness_ablation_report_tables": (".fitness_ablation", "export_fitness_ablation_report_tables"),
    "export_fitness_ablation_report_tables_from_results": (
        ".fitness_ablation",
        "export_fitness_ablation_report_tables_from_results",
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

from __future__ import annotations

from pathlib import Path


def resolve_cache_root(
    dj_root: str | Path,
    override: str | Path | None,
    *,
    default_name: str,
) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    return Path(dj_root).expanduser().resolve().parent / default_name


def split_genre_and_subpath(
    audio_path: str | Path,
    dj_root: str | Path,
) -> tuple[str, Path]:
    audio_file = Path(audio_path).expanduser().resolve()
    library_root = Path(dj_root).expanduser().resolve()
    try:
        relative_path = audio_file.relative_to(library_root)
    except ValueError as exc:
        raise ValueError(
            f"Audio file '{audio_file}' is not inside dj-root '{library_root}'."
        ) from exc

    if len(relative_path.parts) == 1:
        return library_root.name, Path()
    genre = relative_path.parts[0]
    subdir = Path(*relative_path.parts[1:-1]) if len(relative_path.parts) > 2 else Path()
    return genre, subdir


def analysis_json_path_for_audio(
    audio_path: str | Path,
    *,
    analysis_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> Path:
    audio_file = Path(audio_path).expanduser().resolve()
    output_name = f"{audio_file.stem}_{audio_file.suffix.lstrip('.').lower()}.json"

    if analysis_root is not None or dj_root is not None:
        if dj_root is None:
            raise ValueError("dj_root is required when analysis_root is provided.")
        genre, subdir = split_genre_and_subpath(audio_file, dj_root)
        cache_root = resolve_cache_root(dj_root, analysis_root, default_name="Analysis")
        return cache_root / genre / subdir / output_name

    # Backward-compatible discovery for callers that do not provide a cache layout.
    parts_lower = [part.lower() for part in audio_file.parts]
    if "dj" in parts_lower:
        dj_index = parts_lower.index("dj")
        inferred_root = Path(*audio_file.parts[:dj_index], "Analysis")
        relative_parent = Path(*audio_file.parts[dj_index + 1:-1])
        return inferred_root / relative_parent / output_name

    return audio_file.parent.parent / "Analysis" / output_name


def msaf_output_dir_for_audio(
    audio_path: str | Path,
    *,
    analysis_root: str | Path,
    dj_root: str | Path,
) -> Path:
    genre, subdir = split_genre_and_subpath(audio_path, dj_root)
    return Path(analysis_root).expanduser().resolve() / "_msaf_segments" / genre / subdir


def precomputed_stem_dir_for_audio(
    audio_path: str | Path,
    *,
    stems_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> Path:
    audio_file = Path(audio_path).expanduser().resolve()
    stem_dir_name = f"{audio_file.stem}_{audio_file.suffix.lstrip('.').lower()}"

    if stems_root is not None or dj_root is not None:
        if dj_root is None:
            raise ValueError("dj_root is required when stems_root is provided.")
        genre, subdir = split_genre_and_subpath(audio_file, dj_root)
        cache_root = resolve_cache_root(dj_root, stems_root, default_name="Stems")
        return cache_root / genre / subdir / stem_dir_name

    # Backward-compatible discovery for callers that do not provide a cache layout.
    parts_lower = [part.lower() for part in audio_file.parts]
    if "dj" in parts_lower:
        dj_index = parts_lower.index("dj")
        genre = (
            audio_file.parts[dj_index + 1]
            if dj_index + 1 < len(audio_file.parts) - 1
            else audio_file.parent.name
        )
        return Path(*audio_file.parts[:dj_index], "Stems", genre, stem_dir_name)

    return audio_file.parent.parent / "Stems" / audio_file.parent.name / stem_dir_name

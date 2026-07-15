from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SONG_PAIR_MANIFEST = Path(__file__).resolve().parent / "song_pairs.template.json"


@dataclass(frozen=True)
class SongPairSpec:
    pair_id: str
    track_a_path: str
    track_b_path: str
    enabled: bool = True
    notes: str = ""
    tags: tuple[str, ...] = ()
    subjective_selected: bool = False


@dataclass(frozen=True)
class SongPairManifest:
    manifest_path: str
    dataset_name: str
    description: str
    pairs: list[SongPairSpec]


def load_song_pair_manifest(
    manifest_path: str | Path = DEFAULT_SONG_PAIR_MANIFEST,
    *,
    resolve_paths: bool = True,
) -> SongPairManifest:
    manifest_file = Path(manifest_path).expanduser().resolve()
    with manifest_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"Song pair manifest must be a JSON object, got {type(payload).__name__}")

    dataset_name = str(payload.get("dataset_name", manifest_file.stem))
    description = str(payload.get("description", ""))
    raw_pairs = payload.get("pairs")
    if not isinstance(raw_pairs, list):
        raise ValueError("Song pair manifest must contain a 'pairs' list")

    pairs = [
        _parse_song_pair_entry(
            entry=entry,
            index=index,
            manifest_dir=manifest_file.parent,
            resolve_paths=resolve_paths,
        )
        for index, entry in enumerate(raw_pairs, start=1)
    ]
    return SongPairManifest(
        manifest_path=str(manifest_file),
        dataset_name=dataset_name,
        description=description,
        pairs=pairs,
    )


def load_song_pairs(
    manifest_path: str | Path = DEFAULT_SONG_PAIR_MANIFEST,
    *,
    include_disabled: bool = False,
    resolve_paths: bool = True,
) -> list[SongPairSpec]:
    manifest = load_song_pair_manifest(manifest_path, resolve_paths=resolve_paths)
    if include_disabled:
        return list(manifest.pairs)
    return [pair for pair in manifest.pairs if pair.enabled]


def iter_song_pairs(
    manifest_path: str | Path = DEFAULT_SONG_PAIR_MANIFEST,
    *,
    include_disabled: bool = False,
    resolve_paths: bool = True,
) -> Iterable[SongPairSpec]:
    return iter(
        load_song_pairs(
            manifest_path,
            include_disabled=include_disabled,
            resolve_paths=resolve_paths,
        )
    )


def _parse_song_pair_entry(
    *,
    entry: Any,
    index: int,
    manifest_dir: Path,
    resolve_paths: bool,
) -> SongPairSpec:
    if not isinstance(entry, dict):
        raise ValueError(f"Pair entry #{index} must be an object, got {type(entry).__name__}")

    pair_id = str(entry.get("pair_id") or f"pair_{index:03d}")
    track_a_path = _require_str(entry, "track_a_path", index=index)
    track_b_path = _require_str(entry, "track_b_path", index=index)
    notes = str(entry.get("notes", ""))
    enabled = bool(entry.get("enabled", True))
    tags = tuple(str(tag) for tag in entry.get("tags", []))
    subjective_selected = bool(entry.get("subjective_selected", False))

    if resolve_paths:
        track_a_path = _resolve_pair_path(track_a_path, manifest_dir)
        track_b_path = _resolve_pair_path(track_b_path, manifest_dir)

    return SongPairSpec(
        pair_id=pair_id,
        track_a_path=track_a_path,
        track_b_path=track_b_path,
        enabled=enabled,
        notes=notes,
        tags=tags,
        subjective_selected=subjective_selected,
    )


def _require_str(entry: dict[str, Any], field_name: str, *, index: int) -> str:
    value = entry.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Pair entry #{index} requires non-empty string field '{field_name}'")
    return value.strip()


def _resolve_pair_path(raw_path: str, manifest_dir: Path) -> str:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (manifest_dir / path).resolve()
    else:
        path = path.resolve()
    return str(path)

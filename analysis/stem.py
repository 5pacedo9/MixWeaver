import hashlib
import os
from pathlib import Path

import demucs.separate
import torch

from analysis.cache_paths import precomputed_stem_dir_for_audio

DEFAULT_STEMS = ("vocals", "drums", "bass", "other")
DEMUCS_MODEL = "htdemucs"
DEMUCS_DEVICE_CHOICES = ("auto", "cuda", "cpu")


def _normalize_stem_dir(stem_dir: Path) -> str:
    return f"{stem_dir.as_posix()}/"


def _build_precomputed_stem_dir(
    song_path: str,
    *,
    stems_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> Path:
    return precomputed_stem_dir_for_audio(
        song_path,
        stems_root=stems_root,
        dj_root=dj_root,
    )


def stem_dir_is_complete(stem_dir: str | Path) -> bool:
    stem_root = Path(stem_dir)
    return all((stem_root / f"{stem}.wav").exists() for stem in DEFAULT_STEMS)


def find_precomputed_stem_dir(
    song_path: str,
    *,
    stems_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> str | None:
    stem_dir = _build_precomputed_stem_dir(
        song_path,
        stems_root=stems_root,
        dj_root=dj_root,
    )
    if stem_dir_is_complete(stem_dir):
        return _normalize_stem_dir(stem_dir)
    return None


def resolve_demucs_device(device: str = "auto") -> str:
    normalized_device = str(device).strip().lower()
    if normalized_device not in DEMUCS_DEVICE_CHOICES:
        raise ValueError(
            f"Unsupported Demucs device '{device}'. "
            f"Expected one of: {DEMUCS_DEVICE_CHOICES}."
        )
    if normalized_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return normalized_device


def separate(
    song_path: str,
    stem_path: str = "./output/runs/_adhoc/stems/",
    *,
    device: str = "auto",
):
    audio_path = Path(song_path).expanduser().resolve()
    name, ext = os.path.splitext(audio_path.name)
    source_id = hashlib.sha256(str(audio_path).encode("utf-8")).hexdigest()[:10]
    output_dir_name = f"{name}_{ext.lstrip('.').lower()}_{source_id}"
    filename = output_dir_name + "/{stem}.{ext}"
    stem_root = Path(stem_path)
    stem_root.mkdir(parents=True, exist_ok=True)
    resolved_device = resolve_demucs_device(device)
    demucs.separate.main(
        [
            "-n",
            DEMUCS_MODEL,
            "-d",
            resolved_device,
            "-o",
            str(stem_root),
            "--filename",
            filename,
            song_path,
        ]
    )
    return _normalize_stem_dir(stem_root / DEMUCS_MODEL / output_dir_name)


def load_precomputed_or_separate(
    song_path: str,
    stem_path: str = "./output/runs/_adhoc/stems/",
    *,
    device: str = "auto",
    stems_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> str:
    cached_stem_dir = find_precomputed_stem_dir(
        song_path,
        stems_root=stems_root,
        dj_root=dj_root,
    )
    if cached_stem_dir is not None:
        print(f"[stem] using precomputed stems: {cached_stem_dir}")
        return cached_stem_dir

    print(f"[stem] precomputed stems not found, separating to: {stem_path}")
    return separate(song_path, stem_path=stem_path, device=device)

if __name__ == "__main__":
    print("Use load_precomputed_or_separate(song_path, stem_path=...) to reuse cached stems when available.")

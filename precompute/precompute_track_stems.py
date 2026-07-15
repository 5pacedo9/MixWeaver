import argparse
import shutil
import sys
import traceback
from pathlib import Path

import demucs.separate
import torch


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))

from analysis.cache_paths import (  # noqa: E402
    precomputed_stem_dir_for_audio,
    resolve_cache_root,
    split_genre_and_subpath as split_cache_genre_and_subpath,
)


DEFAULT_AUDIO_EXTS = (
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".aiff",
    ".aif",
    ".wma",
    ".opus",
    ".mp4",
    ".oga",
)
DEFAULT_STEMS = ("vocals", "drums", "bass", "other")
DEMUCS_MODEL = "htdemucs"
DEMUCS_DEVICE_CHOICES = ("auto", "cuda", "cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline precompute script for Demucs stem separation. "
            "Results are stored under Stems/{genre}/{name}_{ext}/."
        )
    )
    parser.add_argument(
        "--dj-root",
        required=True,
        help="Root DJ directory, e.g. <DJ_ROOT> or a single genre directory under <DJ_ROOT>.",
    )
    parser.add_argument(
        "--stems-root",
        default=None,
        help="Output root for stem folders. Defaults to the sibling directory named Stems next to dj-root.",
    )
    parser.add_argument(
        "--genre",
        action="append",
        default=[],
        help="Optional genre filter. Repeat this flag to process multiple genres.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite existing stem folders.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when a file fails.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on how many audio files to process.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=DEMUCS_DEVICE_CHOICES,
        help="Demucs device. 'auto' uses CUDA when available, otherwise CPU.",
    )
    return parser.parse_args()


def configure_console_output() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            continue


def resolve_stems_root(dj_root: Path, stems_root: str | None) -> Path:
    return resolve_cache_root(dj_root, stems_root, default_name="Stems")


def iter_audio_files(dj_root: Path, audio_exts: tuple[str, ...]) -> list[Path]:
    files = [p for p in dj_root.rglob("*") if p.is_file() and p.suffix.lower() in audio_exts]
    files.sort(key=lambda p: str(p).lower())
    return files


def split_genre_and_subpath(audio_path: Path, dj_root: Path) -> tuple[str, Path]:
    return split_cache_genre_and_subpath(audio_path, dj_root)


def should_keep_file(audio_path: Path, dj_root: Path, allowed_genres: set[str]) -> bool:
    if not allowed_genres:
        return True
    genre, _ = split_genre_and_subpath(audio_path, dj_root)
    return genre in allowed_genres


def build_output_stem_dir(audio_path: Path, dj_root: Path, stems_root: Path) -> Path:
    return precomputed_stem_dir_for_audio(
        audio_path,
        stems_root=stems_root,
        dj_root=dj_root,
    )


def stem_dir_is_complete(stem_dir: Path) -> bool:
    return all((stem_dir / f"{stem}.wav").exists() for stem in DEFAULT_STEMS)


def remove_path_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def cleanup_empty_parents(start_dir: Path, stop_dir: Path) -> None:
    current = start_dir
    stop_dir = stop_dir.resolve()
    while current.exists() and current.resolve() != stop_dir:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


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


def separate_to_target_dir(
    audio_path: Path,
    target_dir: Path,
    *,
    device: str = "auto",
) -> None:
    resolved_device = resolve_demucs_device(device)
    genre_dir = target_dir.parent
    stage_root = genre_dir / "_demucs_tmp"
    stage_root.mkdir(parents=True, exist_ok=True)

    target_dir_name = target_dir.name
    staged_dir = stage_root / DEMUCS_MODEL / target_dir_name
    if staged_dir.exists():
        shutil.rmtree(staged_dir)

    demucs.separate.main(
        [
            "-n",
            DEMUCS_MODEL,
            "-d",
            resolved_device,
            "-o",
            str(stage_root),
            "--filename",
            target_dir_name + "/{stem}.{ext}",
            str(audio_path),
        ]
    )

    if not staged_dir.exists():
        raise RuntimeError(f"Demucs output directory not found: {staged_dir}")

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staged_dir), str(target_dir))
    cleanup_empty_parents(stage_root / DEMUCS_MODEL, stage_root)


def format_summary(processed: int, skipped: int, failed: int) -> str:
    return f"processed={processed}, skipped={skipped}, failed={failed}"


def main() -> int:
    configure_console_output()
    args = parse_args()

    dj_root = Path(args.dj_root).resolve()
    if not dj_root.exists():
        raise FileNotFoundError(f"dj-root does not exist: {dj_root}")
    if not dj_root.is_dir():
        raise NotADirectoryError(f"dj-root is not a directory: {dj_root}")

    stems_root = resolve_stems_root(dj_root, args.stems_root)
    demucs_device = resolve_demucs_device(args.device)
    allowed_genres = {genre.strip() for genre in args.genre if genre.strip()}

    audio_files = [
        audio_path
        for audio_path in iter_audio_files(dj_root, DEFAULT_AUDIO_EXTS)
        if should_keep_file(audio_path, dj_root, allowed_genres)
    ]
    if args.limit is not None:
        audio_files = audio_files[: args.limit]

    if not audio_files:
        print(f"No audio files found under {dj_root} for supported formats={DEFAULT_AUDIO_EXTS}")
        return 0

    print(f"DJ root: {dj_root}")
    print(f"Stems root: {stems_root}")
    print(f"Demucs device: {demucs_device}")
    print(f"Audio files to process: {len(audio_files)}")

    processed = 0
    skipped = 0
    failed = 0

    for index, audio_path in enumerate(audio_files, start=1):
        target_dir = build_output_stem_dir(audio_path, dj_root, stems_root)
        if stem_dir_is_complete(target_dir) and not args.force:
            skipped += 1
            print(f"[{index}/{len(audio_files)}] skip existing: {target_dir}")
            continue

        print(f"[{index}/{len(audio_files)}] separating: {audio_path}")
        try:
            if args.force and target_dir.exists():
                remove_path_if_exists(target_dir)

            separate_to_target_dir(audio_path, target_dir, device=demucs_device)
            processed += 1
            print(f"[{index}/{len(audio_files)}] wrote: {target_dir}")
        except Exception:
            failed += 1
            print(f"[{index}/{len(audio_files)}] failed: {audio_path}")
            print(traceback.format_exc())
            if args.fail_fast:
                print(format_summary(processed, skipped, failed))
                return 1

    print(format_summary(processed, skipped, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

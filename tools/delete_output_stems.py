from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable


STEM_FILENAMES: tuple[str, ...] = ("vocals.wav", "drums.wav", "bass.wav", "other.wav")


def find_stem_files(root_dir: str | Path) -> list[Path]:
    root_path = Path(root_dir).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Output directory does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {root_path}")

    stem_name_set = set(STEM_FILENAMES)
    return sorted(
        path
        for path in root_path.rglob("*.wav")
        if path.name in stem_name_set
    )


def delete_files(paths: Iterable[Path]) -> int:
    deleted = 0
    for path in paths:
        path.unlink(missing_ok=True)
        deleted += 1
    return deleted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Delete canonical stem wav files under a specified output directory."
    )
    parser.add_argument(
        "output_dir",
        help="Target output directory to scan recursively.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files. Without this flag, the script only prints matches.",
    )
    args = parser.parse_args()

    stem_files = find_stem_files(args.output_dir)
    print(f"target_dir: {Path(args.output_dir).expanduser().resolve()}")
    print(f"matched_stem_files: {len(stem_files)}")
    for path in stem_files:
        print(path)

    if not args.apply:
        print("dry_run: no files were deleted. Re-run with --apply to delete them.")
        return 0

    deleted = delete_files(stem_files)
    print(f"deleted_stem_files: {deleted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="backslashreplace")

from analysis.cache_paths import (  # noqa: E402
    analysis_json_path_for_audio,
    msaf_output_dir_for_audio,
    resolve_cache_root,
    split_genre_and_subpath as split_cache_genre_and_subpath,
)


DEFAULT_AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".aiff", ".aif", ".wma", ".opus", ".mp4", ".oga",)


def ensure_scipy_hann_compat() -> None:
    # Older librosa/MSAF code may still reference scipy.signal.hann, while
    # newer SciPy exposes the window under scipy.signal.windows.hann.
    import scipy.signal

    if not hasattr(scipy.signal, "hann"):
        scipy.signal.hann = scipy.signal.windows.hann


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline precompute script for BPM, beat grid, and MSAF-based intro/outro "
            "analysis. Results are stored as JSON under Analysis/{genre}/."
        )
    )
    parser.add_argument(
        "--dj-root",
        required=True,
        help="Root DJ directory, e.g. <DJ_ROOT> or a single genre directory under <DJ_ROOT>.",
    )
    parser.add_argument(
        "--analysis-root",
        default=None,
        help="Output root for analysis JSON. Defaults to the sibling directory named Analysis next to dj-root.",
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
        help="Recompute and overwrite existing JSON files.",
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
    return parser.parse_args()


def resolve_analysis_root(dj_root: Path, analysis_root: str | None) -> Path:
    return resolve_cache_root(dj_root, analysis_root, default_name="Analysis")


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


def build_output_json_path(audio_path: Path, dj_root: Path, analysis_root: Path) -> Path:
    return analysis_json_path_for_audio(
        audio_path,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )


def build_msaf_output_dir(audio_path: Path, dj_root: Path, analysis_root: Path) -> Path:
    return msaf_output_dir_for_audio(
        audio_path,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )


def to_jsonable(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def load_existing_payload(output_path: Path) -> dict | None:
    if not output_path.exists():
        return None
    with output_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None


def has_cached_beat_grid(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    return payload.get("beat_grid") is not None and payload.get("bpm") is not None


def has_cached_key(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    key = payload.get("key")
    return isinstance(key, str) and key.strip() != ""


def has_cached_inoutro_and_segments(payload: dict | None) -> bool:
    if not isinstance(payload, dict):
        return False
    required_fields = (
        "intro_start_idx",
        "intro_end_idx",
        "outro_start_idx",
        "outro_end_idx",
        "intro_start_time_sec",
        "intro_end_time_sec",
        "outro_start_time_sec",
        "outro_end_time_sec",
        "segments_idx",
    )
    return all(payload.get(field) is not None for field in required_fields)


def analyze_audio_file(
    audio_path: Path,
    dj_root: Path,
    analysis_root: Path,
    existing_payload: dict | None = None,
) -> dict:
    import soundfile as sf

    ensure_scipy_hann_compat()
    from analysis.boundary import calculate_track_inoutro_and_segments
    from analysis.beats import _determine_beats_and_tempo_from_audio
    from analysis.key import predictKey
    from trackInfo import Track

    info = sf.info(str(audio_path))
    if info.samplerate <= 0:
        raise RuntimeError(f"Invalid samplerate for {audio_path}")

    # Reuse the analysis logic already implemented in the load path
    track = Track()
    track.file_path = str(audio_path)
    track.sample_rate = int(info.samplerate)
    track.length = float(info.frames / info.samplerate)

    if has_cached_beat_grid(existing_payload):
        track.beats = np.asarray(existing_payload["beat_grid"], dtype=np.float32)
        track.bpm = float(existing_payload["bpm"])
    else:
        track.beats, track.bpm = _determine_beats_and_tempo_from_audio(str(audio_path), track.length)

    if has_cached_key(existing_payload):
        track.key = str(existing_payload["key"])
    else:
        track.key = predictKey(str(audio_path))

    relative_path = audio_path.relative_to(dj_root)
    genre, _ = split_genre_and_subpath(audio_path, dj_root)
    msaf_output_dir = build_msaf_output_dir(audio_path, dj_root, analysis_root)
    msaf_segments_path = msaf_output_dir / f"{audio_path.stem}_segments.txt"
    payload = dict(existing_payload or {})
    payload.update({
        "status": "ok",
        "audio_path": str(audio_path),
        "relative_path": str(relative_path),
        "genre": genre,
        "file_name": audio_path.name,
        "file_stem": audio_path.stem,
        "file_extension": audio_path.suffix.lower(),
        "sample_rate": int(track.sample_rate),
        "frames": int(info.frames),
        "channels": int(info.channels),
        "length_sec": float(track.length),
        "bpm": float(track.bpm),
        "key": track.key,
        "beat_grid": to_jsonable(track.beats),
        "beat_grid_columns": ["time_sec", "beat_type"],
        "intro_start_idx": None,
        "intro_end_idx": None,
        "outro_start_idx": None,
        "outro_end_idx": None,
        "intro_start_time_sec": None,
        "intro_end_time_sec": None,
        "outro_start_time_sec": None,
        "outro_end_time_sec": None,
        "segments_idx": to_jsonable(existing_payload.get("segments_idx", [])) if isinstance(existing_payload, dict) else [],
        "short_silence_sec": None,
        "msaf_segments_path": str(msaf_segments_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    payload.pop("msaf_error", None)

    if has_cached_inoutro_and_segments(existing_payload):
        payload["intro_start_idx"] = int(existing_payload["intro_start_idx"])
        payload["intro_end_idx"] = int(existing_payload["intro_end_idx"])
        payload["outro_start_idx"] = int(existing_payload["outro_start_idx"])
        payload["outro_end_idx"] = int(existing_payload["outro_end_idx"])
        payload["intro_start_time_sec"] = float(existing_payload["intro_start_time_sec"])
        payload["intro_end_time_sec"] = float(existing_payload["intro_end_time_sec"])
        payload["outro_start_time_sec"] = float(existing_payload["outro_start_time_sec"])
        payload["outro_end_time_sec"] = float(existing_payload["outro_end_time_sec"])
        payload["short_silence_sec"] = float(existing_payload.get("short_silence_sec", 3.0))
    else:
        try:
            msaf_output_dir.mkdir(parents=True, exist_ok=True)
            calculate_track_inoutro_and_segments(track, msaf_output_dir=msaf_output_dir)
            payload["segments_idx"] = to_jsonable(track.segments_idx)
            payload["short_silence_sec"] = 3.0

            if track.intro_startIdx >= 0:
                payload["intro_start_idx"] = int(track.intro_startIdx)
                payload["intro_start_time_sec"] = float(track.beats[track.intro_startIdx, 0])
            if track.intro_endIdx >= 0:
                payload["intro_end_idx"] = int(track.intro_endIdx)
                payload["intro_end_time_sec"] = float(track.beats[track.intro_endIdx, 0])
            if track.outro_startIdx >= 0:
                payload["outro_start_idx"] = int(track.outro_startIdx)
                payload["outro_start_time_sec"] = float(track.beats[track.outro_startIdx, 0])
            if track.outro_endIdx >= 0:
                payload["outro_end_idx"] = int(track.outro_endIdx)
                payload["outro_end_time_sec"] = float(track.beats[track.outro_endIdx, 0])

            if (
                track.intro_startIdx < 0
                or track.intro_endIdx < 0
                or track.outro_startIdx < 0
                or track.outro_endIdx < 0
            ):
                payload["status"] = "partial"
                print(
                    "[intro_outro:null] "
                    f"{audio_path} reason=boundary analysis completed but one or more intro/outro indices remained unset"
                )
        except Exception as exc:
            payload["status"] = "partial"
            payload["msaf_error"] = f"{type(exc).__name__}: {exc}"
            print(f"[intro_outro:null] {audio_path} reason={payload['msaf_error']}")

    return payload


def write_json_atomic(output_path: Path, payload: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    tmp_path.replace(output_path)


def format_summary(processed: int, skipped: int, failed: int, partial: int) -> str:
    return (
        f"processed={processed}, skipped={skipped}, failed={failed}, partial={partial}"
    )


def main() -> int:
    args = parse_args()

    dj_root = Path(args.dj_root).resolve()
    if not dj_root.exists():
        raise FileNotFoundError(f"dj-root does not exist: {dj_root}")
    if not dj_root.is_dir():
        raise NotADirectoryError(f"dj-root is not a directory: {dj_root}")

    analysis_root = resolve_analysis_root(dj_root, args.analysis_root)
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
    print(f"Analysis root: {analysis_root}")
    print(f"Audio files to process: {len(audio_files)}")

    processed = 0
    skipped = 0
    failed = 0
    partial = 0

    for index, audio_path in enumerate(audio_files, start=1):
        output_path = build_output_json_path(audio_path, dj_root, analysis_root)
        existing_payload = None if args.force else load_existing_payload(output_path)
        if existing_payload is not None and existing_payload.get("status") == "ok":
            skipped += 1
            print(f"[{index}/{len(audio_files)}] skip existing ok: {output_path}")
            continue

        print(f"[{index}/{len(audio_files)}] analyzing: {audio_path}")
        try:
            payload = analyze_audio_file(
                audio_path,
                dj_root,
                analysis_root,
                existing_payload=existing_payload,
            )
            write_json_atomic(output_path, payload)
            processed += 1
            if payload["status"] != "ok":
                partial += 1
            print(f"[{index}/{len(audio_files)}] wrote: {output_path} status={payload['status']}")
        except Exception:
            failed += 1
            print(f"[{index}/{len(audio_files)}] failed: {audio_path}")
            print(traceback.format_exc())
            if args.fail_fast:
                print(format_summary(processed, skipped, failed, partial))
                return 1

    print(format_summary(processed, skipped, failed, partial))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

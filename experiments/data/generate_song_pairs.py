from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


DATASET_NAME = "selected_pairs_v1"
DESCRIPTION = "Randomly sampled A->B pairs grouped by genre."

OUTPUT_MANIFEST_PATH = Path(__file__).resolve().parent / "song_pairs.generated.json.bak"
RANDOM_SEED = 42
DEFAULT_PAIRING_MODE = "within_genre_cover_all"
SUPPORTED_PAIRING_MODES = ("within_genre", "cross_genre", "within_genre_cover_all")

# genre -> number of A/B pairs to sample from that genre
GENRE_PAIR_COUNTS: dict[str, int] = {
    "Bass House Bassline": 1,
    "Bounce": 1,
    "Brazilian Bass Slap House": 1,
    "Breaks": 1,
    "Deep House": 1,
    "Deep&Progressive": 1,
    "Drum&Bass": 1,
    "Dubstep": 1,
    "EDM Progressive House": 1,
    "Electro&BigRoom": 1,
    "Future Bass": 1,
    "Future House.Bounce": 1,
    "Future Rave": 1,
    "Hard": 1,
    "Hip Hop": 1,
    "Melodic Bass.Dubstep": 1,
    "Melodic Techno": 1,
    "Progressive Trance": 1,
    "Tech House": 1,
    "Techno": 1,
    "Traditional Progressive House": 1,
    "Trance": 1,
    "Trap": 1,
}

SUPPORTED_AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}


def main() -> int:
    args = _parse_args()
    rng = random.Random(RANDOM_SEED)
    pairing_mode = str(args.pairing_mode)
    dj_root_dir = Path(args.dj_root).expanduser().resolve()
    manifest = {
        "dataset_name": DATASET_NAME,
        "description": _build_description(pairing_mode=pairing_mode),
        "pairing_mode": pairing_mode,
        "pairs": build_pairs(rng=rng, dj_root_dir=dj_root_dir, pairing_mode=pairing_mode),
    }

    OUTPUT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"wrote: {OUTPUT_MANIFEST_PATH}")
    print(f"num_pairs: {len(manifest['pairs'])}")
    return 0


def build_pairs(
    *,
    rng: random.Random,
    dj_root_dir: Path,
    pairing_mode: str = DEFAULT_PAIRING_MODE,
) -> list[dict[str, object]]:
    normalized_pairing_mode = str(pairing_mode)
    if normalized_pairing_mode not in SUPPORTED_PAIRING_MODES:
        raise ValueError(
            f"Unsupported pairing_mode '{pairing_mode}'. "
            f"Supported values: {SUPPORTED_PAIRING_MODES}"
        )

    genre_to_audio_files = _load_genre_audio_files(dj_root_dir=dj_root_dir)
    if normalized_pairing_mode == "within_genre":
        return _build_within_genre_pairs(rng=rng, genre_to_audio_files=genre_to_audio_files)
    if normalized_pairing_mode == "within_genre_cover_all":
        return _build_within_genre_cover_all_pairs(rng=rng, genre_to_audio_files=genre_to_audio_files)
    return _build_cross_genre_pairs(rng=rng, genre_to_audio_files=genre_to_audio_files)


def _build_within_genre_pairs(
    *,
    rng: random.Random,
    genre_to_audio_files: dict[str, list[Path]],
) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for genre, pair_count in GENRE_PAIR_COUNTS.items():
        if pair_count <= 0:
            raise ValueError(f"pair_count must be > 0 for genre '{genre}', got {pair_count}")
        audio_files = genre_to_audio_files[genre]
        required_tracks = pair_count * 2
        if len(audio_files) < required_tracks:
            raise ValueError(
                f"Genre '{genre}' requires at least {required_tracks} tracks to sample "
                f"{pair_count} non-overlapping A/B pairs, found {len(audio_files)}"
            )

        selected_tracks = rng.sample(audio_files, required_tracks)
        rng.shuffle(selected_tracks)

        genre_slug = _slugify(genre)
        for index in range(pair_count):
            track_a = selected_tracks[index * 2]
            track_b = selected_tracks[index * 2 + 1]
            pairs.append(
                {
                    "pair_id": f"{genre_slug}_{index + 1:03d}",
                    "track_a_path": str(track_a.resolve()),
                    "track_b_path": str(track_b.resolve()),
                    "enabled": True,
                    "subjective_selected": False,
                    "tags": [genre],
                    "pairing_mode": "within_genre",
                    "notes": "",
                }
            )

    return pairs


def _build_cross_genre_pairs(
    *,
    rng: random.Random,
    genre_to_audio_files: dict[str, list[Path]],
) -> list[dict[str, object]]:
    genres = list(GENRE_PAIR_COUNTS.keys())
    if len(genres) < 2:
        raise ValueError("cross_genre pairing requires at least two genres")

    total_pairs = sum(int(pair_count) for pair_count in GENRE_PAIR_COUNTS.values())
    total_tracks = sum(len(genre_to_audio_files[genre]) for genre in genres)
    if total_tracks < total_pairs * 2:
        raise ValueError(
            f"cross_genre pairing requires at least {total_pairs * 2} tracks across selected genres, "
            f"found {total_tracks}"
        )

    for genre, pair_count in GENRE_PAIR_COUNTS.items():
        if pair_count <= 0:
            raise ValueError(f"pair_count must be > 0 for genre '{genre}', got {pair_count}")
        if len(genre_to_audio_files[genre]) < pair_count:
            raise ValueError(
                f"Genre '{genre}' requires at least {pair_count} tracks to act as A-side sources, "
                f"found {len(genre_to_audio_files[genre])}"
            )

    for _ in range(256):
        available_by_genre = {
            genre: list(audio_files)
            for genre, audio_files in genre_to_audio_files.items()
        }
        for audio_files in available_by_genre.values():
            rng.shuffle(audio_files)

        pairs: list[dict[str, object]] = []
        success = True
        for source_genre, pair_count in GENRE_PAIR_COUNTS.items():
            source_slug = _slugify(source_genre)
            for source_index in range(int(pair_count)):
                if not available_by_genre[source_genre]:
                    success = False
                    break

                track_a = available_by_genre[source_genre].pop()
                target_genres = [
                    genre
                    for genre in genres
                    if genre != source_genre and available_by_genre[genre]
                ]
                if not target_genres:
                    success = False
                    break

                target_genre = rng.choice(target_genres)
                target_slug = _slugify(target_genre)
                track_b = available_by_genre[target_genre].pop()
                pairs.append(
                    {
                        "pair_id": f"{source_slug}_x_{target_slug}_{source_index + 1:03d}",
                        "track_a_path": str(track_a.resolve()),
                        "track_b_path": str(track_b.resolve()),
                        "enabled": True,
                        "subjective_selected": False,
                        "tags": [source_genre, target_genre, "cross_genre"],
                        "pairing_mode": "cross_genre",
                        "notes": f"A:{source_genre} -> B:{target_genre}",
                    }
                )
            if not success:
                break

        if success and len(pairs) == total_pairs:
            return pairs

    raise RuntimeError(
        "Unable to construct non-overlapping cross-genre pairs with the current GENRE_PAIR_COUNTS. "
        "Reduce per-genre counts or increase available tracks."
    )


def _build_within_genre_cover_all_pairs(
    *,
    rng: random.Random,
    genre_to_audio_files: dict[str, list[Path]],
) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for genre, audio_files in genre_to_audio_files.items():
        if not audio_files:
            raise ValueError(f"Genre '{genre}' does not contain any supported audio files")

        selected_tracks = list(audio_files)
        rng.shuffle(selected_tracks)
        if len(selected_tracks) % 2 == 1:
            selected_tracks.append(rng.choice(selected_tracks))

        genre_slug = _slugify(genre)
        for index in range(0, len(selected_tracks), 2):
            track_a = selected_tracks[index]
            track_b = selected_tracks[index + 1]
            pair_number = (index // 2) + 1
            pairs.append(
                {
                    "pair_id": f"{genre_slug}_{pair_number:03d}",
                    "track_a_path": str(track_a.resolve()),
                    "track_b_path": str(track_b.resolve()),
                    "enabled": True,
                    "subjective_selected": False,
                    "tags": [genre, "within_genre_cover_all"],
                    "pairing_mode": "within_genre_cover_all",
                    "notes": "",
                }
            )

    return pairs


def _load_genre_audio_files(*, dj_root_dir: Path) -> dict[str, list[Path]]:
    genre_to_audio_files: dict[str, list[Path]] = {}
    for genre in GENRE_PAIR_COUNTS.keys():
        genre_dir = dj_root_dir / genre
        if not genre_dir.is_dir():
            raise FileNotFoundError(f"Genre directory not found: {genre_dir}")

        genre_to_audio_files[genre] = sorted(
            path
            for path in genre_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES
        )
    return genre_to_audio_files


def _build_description(*, pairing_mode: str) -> str:
    if pairing_mode == "within_genre":
        return DESCRIPTION
    if pairing_mode == "within_genre_cover_all":
        return (
            "Random A->B pairs inside each selected genre using all available tracks. "
            "Tracks are non-overlapping within each genre, except one repeated track when a genre has an odd count."
        )
    return "Randomly sampled A->B pairs with cross-genre pairing across the selected genre set."


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a song-pair manifest for experiments.")
    parser.add_argument(
        "--dj-root",
        required=True,
        help="Root DJ directory, e.g. <DJ_ROOT>.",
    )
    parser.add_argument(
        "--pairing-mode",
        default=DEFAULT_PAIRING_MODE,
        choices=SUPPORTED_PAIRING_MODES,
        help=(
            "Pairing strategy. "
            "'within_genre' samples A/B pairs inside each genre. "
            "'within_genre_cover_all' pairs all tracks inside each genre with no reuse, "
            "except one repeated track when the genre count is odd. "
            "'cross_genre' samples A from each listed genre and B from other listed genres."
        ),
    )
    return parser.parse_args()


def _slugify(text: str) -> str:
    chars: list[str] = []
    for ch in text.strip().lower():
        if ch.isalnum():
            chars.append(ch)
        else:
            chars.append("_")

    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    slug = slug.strip("_")
    return slug or "genre"


if __name__ == "__main__":
    raise SystemExit(main())

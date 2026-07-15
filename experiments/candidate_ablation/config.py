from __future__ import annotations

from experiments.base_config import (
    COPY_SOURCE_TRACKS_TO_RUN_DIR,
    DEFAULT_SEEDS,
    HOP,
    MIX_CROP_PADDING_SEC,
    OUTPUT_ROOT_DIR,
    STEMS,
)

__all__ = (
    "COPY_SOURCE_TRACKS_TO_RUN_DIR",
    "DEFAULT_SEEDS",
    "HOP",
    "MIX_CROP_PADDING_SEC",
    "OUTPUT_ROOT_DIR",
    "STEMS",
)

# Default ablation setting for "fixed window":
# keep only candidates whose window spans the whole mix and starts at beat 0.
FIXED_WINDOW_LENGTH_BEATS: int | None = None
FIXED_WINDOW_START_BEAT = 0
ENABLED_SETTINGS: tuple[str, ...] = ("full", "basic_swap_only", "fixed_window")

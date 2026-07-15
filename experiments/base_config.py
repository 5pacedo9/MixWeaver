from __future__ import annotations

from pathlib import Path

from experiments.search_pipeline_utils import DEFAULT_HOP, DEFAULT_MIX_CROP_PADDING_SEC, DEFAULT_STEMS


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT_DIR = PROJECT_ROOT_DIR / "output"
COPY_SOURCE_TRACKS_TO_RUN_DIR = False
STEMS = DEFAULT_STEMS
HOP = DEFAULT_HOP
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
MIX_CROP_PADDING_SEC = DEFAULT_MIX_CROP_PADDING_SEC

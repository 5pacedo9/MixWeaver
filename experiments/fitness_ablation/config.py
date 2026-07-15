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

STEM_SCORING_RULES: tuple[str, ...] = (
    "vocals_overlap",
    "bass_overlap",
    "drums_overlap",
    "other_overlap",
)

DEFAULT_CONDITIONS: tuple[dict[str, object], ...] = (
    {
        "name": "full",
        "disabled_rules": (),
    },
    {
        "name": "remove_vocals_overlap",
        "disabled_rules": ("vocals_overlap",),
    },
    {
        "name": "remove_bass_overlap",
        "disabled_rules": ("bass_overlap",),
    },
    {
        "name": "remove_drums_overlap",
        "disabled_rules": ("drums_overlap",),
    },
    {
        "name": "remove_other_overlap",
        "disabled_rules": ("other_overlap",),
    },
    {
        "name": "remove_gain_smoothness",
        "disabled_rules": ("gain_smoothness",),
    },
    {
        "name": "remove_total_energy_stability",
        "disabled_rules": ("total_energy_stability",),
    },
    {
        "name": "remove_all_stem_overlap",
        "disabled_rules": STEM_SCORING_RULES,
    },
)

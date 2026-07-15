from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Support direct execution from IDEs, e.g. clicking Run on this file in PyCharm.
if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

from searching.common import infer_num_steps


DEFAULT_STEM_GROUPS: tuple[str, ...] = ("drums", "bass", "vocals", "other")
WINDOW_GRID_BEATS = 8


@dataclass(frozen=True)
class TransitionContext:
    """
    Minimal grid-domain context for candidate generation.

    This layer only decides gain curves on the aligned transition grid.
    It does not care about feature values or real-world time alignment.
    """

    mix_beats: int
    hop: int
    stems: tuple[str, ...] = DEFAULT_STEM_GROUPS
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionWindow:
    """
    Beat-domain window where a template is allowed to change.

    Outside [start_beat, end_beat) the curve stays stable.
    """

    start_beat: int
    length_beats: int

    @property
    def end_beat(self) -> int:
        return self.start_beat + self.length_beats


@dataclass(frozen=True)
class StemGroupConfig:
    """
    Search-space config for one paired stem group.

    Variants describe how A/B gain curves evolve for one paired group.
    Some variants are full-length, others only change within a window.
    """

    min_gain_db: float
    max_gain_db: float
    variants: tuple[str, ...] = ("basic_swap",)


@dataclass(frozen=True)
class PairedStemGroupCandidate:
    """
    One paired candidate for one stem group.
    """

    stem: str
    variant_name: str
    a_gain_db: np.ndarray
    b_gain_db: np.ndarray
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionCandidate:
    """
    One full transition candidate assembled from all paired stem groups.
    """

    candidate_id: str
    group_candidates: Mapping[str, PairedStemGroupCandidate]
    a_gain_db_by_stem: Mapping[str, np.ndarray]
    b_gain_db_by_stem: Mapping[str, np.ndarray]
    extras: Mapping[str, Any] = field(default_factory=dict)


def validate_transition_context(context: TransitionContext) -> None:
    infer_num_steps(context.mix_beats, context.hop)

    stems = tuple(context.stems)
    if len(stems) == 0:
        raise ValueError("stems must not be empty")
    if len(set(stems)) != len(stems):
        raise ValueError(f"stems must be unique, got {stems}")


def get_num_steps(context: TransitionContext) -> int:
    validate_transition_context(context)
    return infer_num_steps(context.mix_beats, context.hop)


def enumerate_window_lengths(
    mix_beats: int,
    *,
    base_window_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    """
    Enumerate candidate window lengths in beats.
    """

    if mix_beats < 2:
        raise ValueError(f"mix_beats must be >= 2, got {mix_beats}")
    if base_window_beats <= 0:
        raise ValueError(f"base_window_beats must be > 0, got {base_window_beats}")

    lengths: list[int] = []
    current = base_window_beats
    while current <= mix_beats:
        lengths.append(current)
        current *= 2

    if mix_beats not in lengths:
        lengths.append(mix_beats)
    return tuple(lengths)


def enumerate_window_start_beats(
    mix_beats: int,
    *,
    window_length_beats: int,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    """
    Enumerate valid window starts in beats.
    """

    if mix_beats < 2:
        raise ValueError(f"mix_beats must be >= 2, got {mix_beats}")
    if window_length_beats <= 0:
        raise ValueError(
            f"window_length_beats must be > 0, got {window_length_beats}"
        )
    if window_length_beats > mix_beats:
        raise ValueError(
            f"window_length_beats must be <= mix_beats, got {window_length_beats} > {mix_beats}"
        )
    if grid_step_beats <= 0:
        raise ValueError(f"grid_step_beats must be > 0, got {grid_step_beats}")

    if window_length_beats == mix_beats:
        return (0,)

    last_start = mix_beats - window_length_beats
    starts = list(range(0, last_start + 1, grid_step_beats))
    if starts[-1] != last_start:
        starts.append(last_start)
    return tuple(starts)


def enumerate_transition_windows(
    mix_beats: int,
    *,
    base_window_beats: int = WINDOW_GRID_BEATS,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[TransitionWindow, ...]:
    windows: list[TransitionWindow] = []
    for window_length_beats in enumerate_window_lengths(
        mix_beats,
        base_window_beats=base_window_beats,
    ):
        for start_beat in enumerate_window_start_beats(
            mix_beats,
            window_length_beats=window_length_beats,
            grid_step_beats=grid_step_beats,
        ):
            windows.append(
                TransitionWindow(
                    start_beat=start_beat,
                    length_beats=window_length_beats,
                )
            )
    return tuple(windows)


def _clip_gain_db(
    gain_db: np.ndarray,
    *,
    min_gain_db: float,
    max_gain_db: float,
) -> np.ndarray:
    if max_gain_db < min_gain_db:
        raise ValueError(
            f"max_gain_db must be >= min_gain_db, got {max_gain_db} and {min_gain_db}"
        )
    # Keep this guard even though the current basic_swap path already stays in-range.
    # Future candidate variants may generate curves procedurally and benefit from a
    # single, explicit clipping point before candidates enter the search space.
    return np.clip(
        gain_db.astype(np.float32),
        float(min_gain_db),
        float(max_gain_db),
    )


def _window_to_step_range(
    *,
    context: TransitionContext,
    window: TransitionWindow,
    total_num_steps: int,
) -> tuple[int, int]:
    if window.start_beat < 0:
        raise ValueError(f"window.start_beat must be >= 0, got {window.start_beat}")
    if window.length_beats < 2:
        raise ValueError(f"window.length_beats must be >= 2, got {window.length_beats}")
    if window.end_beat > context.mix_beats:
        raise ValueError(
            f"window end beat must be <= mix_beats, got {window.end_beat} > {context.mix_beats}"
        )

    start_step = window.start_beat * context.hop
    window_num_steps = infer_num_steps(window.length_beats, context.hop)
    end_step = start_step + window_num_steps
    if end_step > total_num_steps:
        raise ValueError(
            f"window step range exceeds transition steps, got end_step={end_step}, "
            f"total_num_steps={total_num_steps}"
        )
    return start_step, end_step


def _build_windowed_piecewise_curve(
    *,
    num_steps: int,
    window_start_step: int,
    window_end_step: int,
    anchors: Sequence[tuple[float, float]],
) -> np.ndarray:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    if (
        window_start_step < 0
        or window_end_step > num_steps
        or window_start_step >= window_end_step
    ):
        raise ValueError(
            f"invalid window step range [{window_start_step}, {window_end_step}) for num_steps={num_steps}"
        )
    if len(anchors) < 2:
        raise ValueError("anchors must contain at least two points")

    fractions = np.asarray([float(fraction) for fraction, _ in anchors], dtype=np.float32)
    values = np.asarray([float(value) for _, value in anchors], dtype=np.float32)
    if fractions[0] != 0.0 or fractions[-1] != 1.0:
        raise ValueError("anchors must start at fraction 0.0 and end at fraction 1.0")
    if np.any(np.diff(fractions) < 0.0):
        raise ValueError("anchor fractions must be non-decreasing")

    curve = np.empty(num_steps, dtype=np.float32)
    curve[:window_start_step] = values[0]
    curve[window_end_step:] = values[-1]

    window_positions = np.linspace(
        0.0,
        1.0,
        window_end_step - window_start_step,
        dtype=np.float32,
    )
    curve[window_start_step:window_end_step] = np.interp(
        window_positions,
        fractions,
        values,
    ).astype(np.float32)
    return curve


def build_windowed_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    variant_name: str,
    config: StemGroupConfig,
    window: TransitionWindow,
    a_anchors: Sequence[tuple[float, float]],
    b_anchors: Sequence[tuple[float, float]],
) -> PairedStemGroupCandidate:
    num_steps = get_num_steps(context)
    window_start_step, window_end_step = _window_to_step_range(
        context=context,
        window=window,
        total_num_steps=num_steps,
    )

    a_gain_db = _build_windowed_piecewise_curve(
        num_steps=num_steps,
        window_start_step=window_start_step,
        window_end_step=window_end_step,
        anchors=a_anchors,
    )
    b_gain_db = _build_windowed_piecewise_curve(
        num_steps=num_steps,
        window_start_step=window_start_step,
        window_end_step=window_end_step,
        anchors=b_anchors,
    )
    a_gain_db = _clip_gain_db(
        a_gain_db,
        min_gain_db=config.min_gain_db,
        max_gain_db=config.max_gain_db,
    )
    b_gain_db = _clip_gain_db(
        b_gain_db,
        min_gain_db=config.min_gain_db,
        max_gain_db=config.max_gain_db,
    )

    return PairedStemGroupCandidate(
        stem=stem,
        variant_name=variant_name,
        a_gain_db=a_gain_db,
        b_gain_db=b_gain_db,
        extras={
            "min_gain_db": float(config.min_gain_db),
            "max_gain_db": float(config.max_gain_db),
            "window_start_beat": int(window.start_beat),
            "window_end_beat": int(window.end_beat),
            "window_length_beats": int(window.length_beats),
            "window_start_step": int(window_start_step),
            "window_end_step": int(window_end_step),
        },
    )


def build_basic_swap_group_candidate(
    *,
    stem: str,
    num_steps: int,
    config: StemGroupConfig,
) -> PairedStemGroupCandidate:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")

    a_gain_db = np.linspace(config.max_gain_db, config.min_gain_db, num_steps, dtype=np.float32)
    b_gain_db = np.linspace(config.min_gain_db, config.max_gain_db, num_steps, dtype=np.float32)

    a_gain_db = _clip_gain_db(
        a_gain_db,
        min_gain_db=config.min_gain_db,
        max_gain_db=config.max_gain_db,
    )
    b_gain_db = _clip_gain_db(
        b_gain_db,
        min_gain_db=config.min_gain_db,
        max_gain_db=config.max_gain_db,
    )

    return PairedStemGroupCandidate(
        stem=stem,
        variant_name="basic_swap",
        a_gain_db=a_gain_db,
        b_gain_db=b_gain_db,
        extras={
            "min_gain_db": float(config.min_gain_db),
            "max_gain_db": float(config.max_gain_db),
        },
    )


if __package__ in {None, ""}:
    from searching.candidate import bass, drums, other, vocals
else:
    from . import bass, drums, other, vocals


BASS_WINDOWED_VARIANTS = bass.BASS_WINDOWED_VARIANTS
DRUMS_WINDOWED_VARIANTS = drums.DRUMS_WINDOWED_VARIANTS
OTHER_WINDOWED_VARIANTS = other.OTHER_WINDOWED_VARIANTS
VOCALS_WINDOWED_VARIANTS = vocals.VOCALS_WINDOWED_VARIANTS
enumerate_bass_window_lengths = bass.enumerate_bass_window_lengths
enumerate_bass_window_start_beats = bass.enumerate_bass_window_start_beats
enumerate_bass_windows = bass.enumerate_bass_windows
enumerate_drums_window_lengths = drums.enumerate_drums_window_lengths
enumerate_drums_window_start_beats = drums.enumerate_drums_window_start_beats
enumerate_drums_windows = drums.enumerate_drums_windows
enumerate_other_window_lengths = other.enumerate_other_window_lengths
enumerate_other_window_start_beats = other.enumerate_other_window_start_beats
enumerate_other_windows = other.enumerate_other_windows
enumerate_vocals_window_lengths = vocals.enumerate_vocals_window_lengths
enumerate_vocals_windows = vocals.enumerate_vocals_windows
build_windowed_hard_swap_group_candidate = bass.build_windowed_hard_swap_group_candidate
build_windowed_short_cross_group_candidate = bass.build_windowed_short_cross_group_candidate
build_windowed_smooth_swap_group_candidate = bass.build_windowed_smooth_swap_group_candidate
build_windowed_ducked_overlap_group_candidate = bass.build_windowed_ducked_overlap_group_candidate
build_windowed_symmetric_fill_group_candidate = other.build_windowed_symmetric_fill_group_candidate
build_windowed_b_rise_group_candidate = other.build_windowed_b_rise_group_candidate
build_windowed_a_drop_b_rise_group_candidate = other.build_windowed_a_drop_b_rise_group_candidate
build_windowed_hold_then_swap_group_candidate = other.build_windowed_hold_then_swap_group_candidate
build_windowed_no_overlap_group_candidate = vocals.build_windowed_no_overlap_group_candidate
build_windowed_a_lead_group_candidate = vocals.build_windowed_a_lead_group_candidate
build_windowed_b_lead_group_candidate = vocals.build_windowed_b_lead_group_candidate
build_windowed_vocals_ducked_overlap_group_candidate = (
    vocals.build_windowed_ducked_overlap_group_candidate
)
build_windowed_symmetric_cross_group_candidate = (
    drums.build_windowed_symmetric_cross_group_candidate
)
build_windowed_b_first_group_candidate = drums.build_windowed_b_first_group_candidate
build_windowed_a_hold_then_out_group_candidate = (
    drums.build_windowed_a_hold_then_out_group_candidate
)
build_windowed_quick_swap_group_candidate = drums.build_windowed_quick_swap_group_candidate

DEFAULT_STEM_GROUP_CONFIGS: dict[str, StemGroupConfig] = {
    "drums": drums.DEFAULT_CONFIG,
    "bass": bass.DEFAULT_CONFIG,
    "vocals": vocals.DEFAULT_CONFIG,
    "other": other.DEFAULT_CONFIG,
}

STEM_CANDIDATE_GENERATORS = {
    "drums": drums.generate_candidates,
    "bass": bass.generate_candidates,
    "vocals": vocals.generate_candidates,
    "other": other.generate_candidates,
}


def generate_group_candidates_for_stem(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig | None = None,
) -> list[PairedStemGroupCandidate]:
    validate_transition_context(context)
    if stem not in context.stems:
        raise KeyError(f"Unknown stem group: {stem}")

    cfg = config or DEFAULT_STEM_GROUP_CONFIGS[stem]
    stem_candidate_generator = STEM_CANDIDATE_GENERATORS.get(stem)
    if stem_candidate_generator is None:
        raise KeyError(f"Missing candidate generator for stem '{stem}'")
    return stem_candidate_generator(
        context=context,
        stem=stem,
        config=cfg,
    )


def generate_group_candidate_banks(
    context: TransitionContext,
    *,
    group_configs: Mapping[str, StemGroupConfig] | None = None,
) -> dict[str, list[PairedStemGroupCandidate]]:
    validate_transition_context(context)
    configs = group_configs or DEFAULT_STEM_GROUP_CONFIGS

    missing = [stem for stem in context.stems if stem not in configs]
    if missing:
        raise KeyError(f"Missing group configs for stems: {missing}")

    return {
        stem: generate_group_candidates_for_stem(
            context=context,
            stem=stem,
            config=configs[stem],
        )
        for stem in tuple(context.stems)
    }


def build_transition_candidate(
    *,
    candidate_id: str,
    stems: Sequence[str],
    selected_groups: Sequence[PairedStemGroupCandidate],
) -> TransitionCandidate:
    stems = tuple(stems)
    if len(selected_groups) != len(stems):
        raise ValueError(
            f"selected_groups length must match stems length, got {len(selected_groups)} and {len(stems)}"
        )

    group_map = {group_candidate.stem: group_candidate for group_candidate in selected_groups}
    missing = [stem for stem in stems if stem not in group_map]
    if missing:
        raise KeyError(f"selected_groups are missing stems: {missing}")

    return TransitionCandidate(
        candidate_id=candidate_id,
        group_candidates=group_map,
        a_gain_db_by_stem={stem: group_map[stem].a_gain_db for stem in stems},
        b_gain_db_by_stem={stem: group_map[stem].b_gain_db for stem in stems},
        extras={
            "group_variants": {stem: group_map[stem].variant_name for stem in stems},
            "group_windows": {
                stem: {
                    "window_start_beat": group_map[stem].extras.get("window_start_beat"),
                    "window_end_beat": group_map[stem].extras.get("window_end_beat"),
                    "window_length_beats": group_map[stem].extras.get("window_length_beats"),
                    "window_start_step": group_map[stem].extras.get("window_start_step"),
                    "window_end_step": group_map[stem].extras.get("window_end_step"),
                }
                for stem in stems
            },
        },
    )


def combine_group_candidate_banks(
    context: TransitionContext,
    *,
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
) -> list[TransitionCandidate]:
    validate_transition_context(context)
    stems = tuple(context.stems)

    missing = [stem for stem in stems if stem not in group_banks]
    if missing:
        raise KeyError(f"Missing group banks for stems: {missing}")

    ordered_banks = [tuple(group_banks[stem]) for stem in stems]
    if any(len(bank) == 0 for bank in ordered_banks):
        empty_stems = [stem for stem, bank in zip(stems, ordered_banks) if len(bank) == 0]
        raise ValueError(f"Empty group banks for stems: {empty_stems}")

    candidates: list[TransitionCandidate] = []
    for idx, selected_groups in enumerate(product(*ordered_banks), start=1):
        candidate_id = f"transition_candidate_{idx:04d}"
        candidates.append(
            build_transition_candidate(
                candidate_id=candidate_id,
                stems=stems,
                selected_groups=selected_groups,
            )
        )
    return candidates


def generate_transition_candidates(
    context: TransitionContext,
    *,
    group_configs: Mapping[str, StemGroupConfig] | None = None,
) -> list[TransitionCandidate]:
    group_banks = generate_group_candidate_banks(context, group_configs=group_configs)
    return combine_group_candidate_banks(context, group_banks=group_banks)


if __name__ == "__main__":
    context = TransitionContext(
        mix_beats=32,
        hop=2,
    )

    candidates = generate_transition_candidates(context)
    candidate = candidates[0]

    print(len(enumerate_transition_windows(context.mix_beats)))
    print(candidate.a_gain_db_by_stem["drums"].shape)  # (62,)
    print(candidate.b_gain_db_by_stem["drums"].shape)  # (62,)
    print(candidate.a_gain_db_by_stem["drums"][:5])
    print(candidate.b_gain_db_by_stem["drums"][:5])
    print(candidate.a_gain_db_by_stem["vocals"][-5:])
    print(candidate.b_gain_db_by_stem["vocals"][-5:])
    print(candidate)

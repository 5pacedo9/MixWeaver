from __future__ import annotations

from .candidate_generator import (
    PairedStemGroupCandidate,
    StemGroupConfig,
    TransitionContext,
    TransitionWindow,
    WINDOW_GRID_BEATS,
    build_windowed_group_candidate,
)


BASS_WINDOWED_VARIANTS: tuple[str, ...] = (
    "hard_swap",
    "short_cross",
    "smooth_swap",
    "ducked_overlap",
)

DEFAULT_CONFIG = StemGroupConfig(
    min_gain_db=-24.0,
    max_gain_db=0.0,
    variants=BASS_WINDOWED_VARIANTS,
)


def enumerate_bass_window_lengths(mix_beats: int) -> tuple[int, ...]:
    allowed_lengths = (8, 16, 32, mix_beats)
    return tuple(length for length in dict.fromkeys(allowed_lengths) if length <= mix_beats)


def enumerate_bass_window_start_beats(
    mix_beats: int,
    *,
    window_length_beats: int,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    """
    Bass windows only consider three placements:
    start, center, and end of the full transition span.

    The grid_step_beats argument is kept for API compatibility with the
    other stem helpers, but bass no longer enumerates the full 8-beat grid.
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
    centered_start = last_start // 2
    return tuple(dict.fromkeys((0, centered_start, last_start)))


def enumerate_bass_windows(
    mix_beats: int,
    *,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[TransitionWindow, ...]:
    windows: list[TransitionWindow] = []
    for window_length_beats in enumerate_bass_window_lengths(mix_beats):
        for start_beat in enumerate_bass_window_start_beats(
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


def _duck_gain_db(config: StemGroupConfig) -> float:
    return max(float(config.min_gain_db), float(config.max_gain_db) - 12.0)


def build_windowed_hard_swap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="hard_swap",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.48, config.max_gain_db),
            (0.52, config.min_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.48, config.min_gain_db),
            (0.52, config.max_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_short_cross_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="short_cross",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.35, config.max_gain_db),
            (0.65, config.min_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.35, config.min_gain_db),
            (0.65, config.max_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_smooth_swap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="smooth_swap",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_ducked_overlap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    duck_gain_db = _duck_gain_db(config)
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="ducked_overlap",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.25, config.max_gain_db),
            (0.5, duck_gain_db),
            (0.75, duck_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.25, config.min_gain_db),
            (0.6, config.max_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


WINDOWED_VARIANT_BUILDERS = {
    "hard_swap": build_windowed_hard_swap_group_candidate,
    "short_cross": build_windowed_short_cross_group_candidate,
    "smooth_swap": build_windowed_smooth_swap_group_candidate,
    "ducked_overlap": build_windowed_ducked_overlap_group_candidate,
}


def generate_candidates(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig | None = None,
) -> list[PairedStemGroupCandidate]:
    cfg = config or DEFAULT_CONFIG
    windows = enumerate_bass_windows(context.mix_beats)

    candidates: list[PairedStemGroupCandidate] = []
    for variant_name in cfg.variants:
        builder = WINDOWED_VARIANT_BUILDERS.get(variant_name)
        if builder is None:
            raise KeyError(f"Unsupported bass variant: {variant_name}")
        for window in windows:
            candidates.append(
                builder(
                    context=context,
                    stem=stem,
                    config=cfg,
                    window=window,
                )
            )
    return candidates

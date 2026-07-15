from __future__ import annotations

from .candidate_generator import (
    PairedStemGroupCandidate,
    StemGroupConfig,
    TransitionContext,
    TransitionWindow,
    WINDOW_GRID_BEATS,
    build_windowed_group_candidate,
)


OTHER_WINDOWED_VARIANTS: tuple[str, ...] = (
    "symmetric_fill",
    "b_rise",
    "a_drop_b_rise",
    "hold_then_swap",
)

DEFAULT_CONFIG = StemGroupConfig(
    min_gain_db=-24.0,
    max_gain_db=0.0,
    variants=OTHER_WINDOWED_VARIANTS,
)


def enumerate_other_window_lengths(mix_beats: int) -> tuple[int, ...]:
    allowed_lengths = (8, 16, 32, mix_beats)
    return tuple(length for length in dict.fromkeys(allowed_lengths) if length <= mix_beats)


def enumerate_other_window_start_beats(
    mix_beats: int,
    *,
    window_length_beats: int,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    """
    Other windows only consider three placements:
    start, center, and end of the full transition span.

    The grid_step_beats argument is kept for API compatibility with the
    other stem helpers, but other no longer enumerates the full 8-beat grid.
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


def enumerate_other_windows(
    mix_beats: int,
    *,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[TransitionWindow, ...]:
    windows: list[TransitionWindow] = []
    for window_length_beats in enumerate_other_window_lengths(mix_beats):
        for start_beat in enumerate_other_window_start_beats(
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


def build_windowed_symmetric_fill_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="symmetric_fill",
        config=config,
        window=window,
        a_anchors=((0.0, config.max_gain_db), (1.0, config.min_gain_db)),
        b_anchors=((0.0, config.min_gain_db), (1.0, config.max_gain_db)),
    )


def build_windowed_b_rise_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="b_rise",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.45, config.max_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_a_drop_b_rise_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="a_drop_b_rise",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.5, config.min_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.5, config.min_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_hold_then_swap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="hold_then_swap",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.5, config.max_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.5, config.min_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


WINDOWED_VARIANT_BUILDERS = {
    "symmetric_fill": build_windowed_symmetric_fill_group_candidate,
    "b_rise": build_windowed_b_rise_group_candidate,
    "a_drop_b_rise": build_windowed_a_drop_b_rise_group_candidate,
    "hold_then_swap": build_windowed_hold_then_swap_group_candidate,
}


def generate_candidates(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig | None = None,
) -> list[PairedStemGroupCandidate]:
    cfg = config or DEFAULT_CONFIG
    windows = enumerate_other_windows(context.mix_beats)

    candidates: list[PairedStemGroupCandidate] = []
    for variant_name in cfg.variants:
        builder = WINDOWED_VARIANT_BUILDERS.get(variant_name)
        if builder is None:
            raise KeyError(f"Unsupported other variant: {variant_name}")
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

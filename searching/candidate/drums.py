from __future__ import annotations

from .candidate_generator import (
    PairedStemGroupCandidate,
    StemGroupConfig,
    TransitionContext,
    TransitionWindow,
    WINDOW_GRID_BEATS,
    build_windowed_group_candidate,
    enumerate_window_lengths,
    enumerate_window_start_beats,
)


DRUMS_WINDOWED_VARIANTS: tuple[str, ...] = (
    "symmetric_cross",
    "b_first",
    "a_hold_then_out",
    "quick_swap",
)

DEFAULT_CONFIG = StemGroupConfig(
    min_gain_db=-24.0,
    max_gain_db=0.0,
    variants=DRUMS_WINDOWED_VARIANTS,
)


def enumerate_drums_window_lengths(
    mix_beats: int,
    *,
    base_window_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    return enumerate_window_lengths(
        mix_beats,
        base_window_beats=base_window_beats,
    )


def enumerate_drums_window_start_beats(
    mix_beats: int,
    *,
    window_length_beats: int,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[int, ...]:
    return enumerate_window_start_beats(
        mix_beats,
        window_length_beats=window_length_beats,
        grid_step_beats=grid_step_beats,
    )


def enumerate_drums_windows(
    mix_beats: int,
    *,
    base_window_beats: int = WINDOW_GRID_BEATS,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[TransitionWindow, ...]:
    windows: list[TransitionWindow] = []
    for window_length_beats in enumerate_drums_window_lengths(
        mix_beats,
        base_window_beats=base_window_beats,
    ):
        for start_beat in enumerate_drums_window_start_beats(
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


def build_windowed_symmetric_cross_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="symmetric_cross",
        config=config,
        window=window,
        a_anchors=((0.0, config.max_gain_db), (1.0, config.min_gain_db)),
        b_anchors=((0.0, config.min_gain_db), (1.0, config.max_gain_db)),
    )


def build_windowed_b_first_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="b_first",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.35, config.max_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.65, config.max_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_a_hold_then_out_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="a_hold_then_out",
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


def build_windowed_quick_swap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="quick_swap",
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


WINDOWED_VARIANT_BUILDERS = {
    "symmetric_cross": build_windowed_symmetric_cross_group_candidate,
    "b_first": build_windowed_b_first_group_candidate,
    "a_hold_then_out": build_windowed_a_hold_then_out_group_candidate,
    "quick_swap": build_windowed_quick_swap_group_candidate,
}


def generate_candidates(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig | None = None,
) -> list[PairedStemGroupCandidate]:
    cfg = config or DEFAULT_CONFIG
    windows = enumerate_drums_windows(context.mix_beats)

    candidates: list[PairedStemGroupCandidate] = []
    for variant_name in cfg.variants:
        builder = WINDOWED_VARIANT_BUILDERS.get(variant_name)
        if builder is None:
            raise KeyError(f"Unsupported drums variant: {variant_name}")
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

from __future__ import annotations

from .candidate_generator import (
    PairedStemGroupCandidate,
    StemGroupConfig,
    TransitionContext,
    TransitionWindow,
    WINDOW_GRID_BEATS,
    build_windowed_group_candidate,
    enumerate_window_start_beats,
)


VOCALS_WINDOWED_VARIANTS: tuple[str, ...] = (
    "no_overlap",
    "a_lead",
    "b_lead",
    "ducked_overlap",
)

DEFAULT_CONFIG = StemGroupConfig(
    min_gain_db=-30.0,
    max_gain_db=0.0,
    variants=VOCALS_WINDOWED_VARIANTS,
)


def enumerate_vocals_window_lengths(mix_beats: int) -> tuple[int, ...]:
    allowed_lengths = (8, 16, 32, mix_beats)
    return tuple(length for length in dict.fromkeys(allowed_lengths) if length <= mix_beats)


def enumerate_vocals_windows(
    mix_beats: int,
    *,
    grid_step_beats: int = WINDOW_GRID_BEATS,
) -> tuple[TransitionWindow, ...]:
    windows: list[TransitionWindow] = []
    for window_length_beats in enumerate_vocals_window_lengths(mix_beats):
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


def _duck_gain_db(config: StemGroupConfig) -> float:
    return max(float(config.min_gain_db), float(config.max_gain_db) - 14.0)


def build_windowed_no_overlap_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="no_overlap",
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


def build_windowed_a_lead_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="a_lead",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.7, config.max_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.65, config.min_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


def build_windowed_b_lead_group_candidate(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig,
    window: TransitionWindow,
) -> PairedStemGroupCandidate:
    return build_windowed_group_candidate(
        context=context,
        stem=stem,
        variant_name="b_lead",
        config=config,
        window=window,
        a_anchors=(
            (0.0, config.max_gain_db),
            (0.1, config.max_gain_db),
            (0.45, config.min_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.25, config.max_gain_db),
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
            (0.45, duck_gain_db),
            (0.75, duck_gain_db),
            (1.0, config.min_gain_db),
        ),
        b_anchors=(
            (0.0, config.min_gain_db),
            (0.25, config.min_gain_db),
            (0.55, config.max_gain_db),
            (1.0, config.max_gain_db),
        ),
    )


WINDOWED_VARIANT_BUILDERS = {
    "no_overlap": build_windowed_no_overlap_group_candidate,
    "a_lead": build_windowed_a_lead_group_candidate,
    "b_lead": build_windowed_b_lead_group_candidate,
    "ducked_overlap": build_windowed_ducked_overlap_group_candidate,
}


def generate_candidates(
    *,
    context: TransitionContext,
    stem: str,
    config: StemGroupConfig | None = None,
) -> list[PairedStemGroupCandidate]:
    cfg = config or DEFAULT_CONFIG
    windows = enumerate_vocals_windows(context.mix_beats)

    candidates: list[PairedStemGroupCandidate] = []
    for variant_name in cfg.variants:
        builder = WINDOWED_VARIANT_BUILDERS.get(variant_name)
        if builder is None:
            raise KeyError(f"Unsupported vocals variant: {variant_name}")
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

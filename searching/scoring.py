from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .common import (
    DEFAULT_STEMS,
    TransitionCurves,
    TransitionSpec,
    ensure_transition_curves,
    stack_all_effective_curves,
)


@dataclass(frozen=True)
class SoftScoringConfig:
    """
    Tunable thresholds and weights for soft scoring.

    Lower penalty is better.
    total_score is defined as -total_penalty for maximization-based search.
    """

    stems: tuple[str, ...] = DEFAULT_STEMS
    vocal_overlap_threshold_db: float = -45.0
    bass_overlap_threshold_db: float = -40.0
    drums_overlap_threshold_db: float = -40.0
    other_overlap_threshold_db: float = -35.0
    vocal_overlap_scale: float = 6.0
    bass_overlap_scale: float = 6.0
    drums_overlap_scale: float = 8.0
    other_overlap_scale: float = 8.0
    total_energy_max_step_change_db: float = 8
    total_energy_stability_scale: float = 8
    gain_smoothness_reference_step_db: float = 4
    gain_smoothness_scale: float = 16

    weight_vocal_overlap: float = 1.5
    weight_bass_overlap: float = 1.2
    weight_drums_overlap: float = 1.2
    weight_other_overlap: float = 1.0
    weight_gain_smoothness: float = 0.8
    weight_total_energy_stability: float = 0.8


@dataclass(frozen=True)
class SoftScoringResult:
    total_penalty: float
    total_score: float
    component_penalties: dict[str, float]
    weights: dict[str, float]
    details: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class SoftScoringRule:
    evaluate: Callable[..., tuple[float, dict[str, Any]]]
    kwargs_from_config: Callable[[SoftScoringConfig], dict[str, Any]]
    normalize_penalty: Callable[[float, SoftScoringConfig], float]


def _mean_or_zero(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else 0.0


def _normalize_positive_penalty(raw_penalty: float, *, scale: float) -> float:
    raw_penalty = max(float(raw_penalty), 0.0)
    scale = max(float(scale), 1e-6)
    return raw_penalty / (raw_penalty + scale)


def _second_order_change_penalty(
    values: np.ndarray,
    *,
    threshold: float,
) -> tuple[float, dict[str, Any]]:
    array = np.asarray(values, dtype=np.float32)
    if array.size <= 2:
        return 0.0, {
            "valid_steps": 0,
            "event_steps": [],
            "event_ratio": 0.0,
            "mean_excess": 0.0,
            "max_excess": 0.0,
        }

    delta = np.diff(array)
    jerk = np.diff(delta)
    excess = np.maximum(np.abs(jerk) - float(threshold), 0.0)
    event_steps = np.flatnonzero(excess > 0.0).astype(int).tolist()
    valid_steps = int(excess.size)
    event_ratio = float(len(event_steps) / valid_steps) if valid_steps else 0.0
    mean_excess = _mean_or_zero(excess)
    max_excess = float(excess.max()) if excess.size else 0.0
    penalty = (
        0.5 * mean_excess
        + 0.3 * max_excess
        + 0.2 * event_ratio
    )
    return penalty, {
        "valid_steps": valid_steps,
        "event_steps": event_steps,
        "event_ratio": event_ratio,
        "mean_excess": mean_excess,
        "max_excess": max_excess,
    }


def _first_order_change_penalty(
    values: np.ndarray,
    *,
    threshold: float,
) -> tuple[float, dict[str, Any]]:
    array = np.asarray(values, dtype=np.float32)
    if array.size <= 1:
        return 0.0, {
            "valid_steps": 0,
            "event_steps": [],
            "event_ratio": 0.0,
            "mean_excess_squared": 0.0,
            "max_excess": 0.0,
        }

    delta = np.diff(array)
    excess = np.maximum(np.abs(delta) - float(threshold), 0.0)
    event_steps = np.flatnonzero(excess > 0.0).astype(int).tolist()
    valid_steps = int(excess.size)
    event_ratio = float(len(event_steps) / valid_steps) if valid_steps else 0.0
    mean_excess_squared = _mean_or_zero(excess ** 2)
    max_excess = float(excess.max()) if excess.size else 0.0
    return mean_excess_squared, {
        "valid_steps": valid_steps,
        "event_steps": event_steps,
        "event_ratio": event_ratio,
        "mean_excess_squared": mean_excess_squared,
        "max_excess": max_excess,
    }


def simultaneous_high_penalty(
    curve_a: np.ndarray,
    curve_b: np.ndarray,
    *,
    threshold_db: float,
) -> tuple[float, dict[str, Any]]:
    """
    Penalize frames where both curves stay above the threshold.

    We use min(excess_a, excess_b) so the penalty reflects the overlapping loudness,
    not just the louder side alone.
    """

    excess_a = np.maximum(curve_a - threshold_db, 0.0)
    excess_b = np.maximum(curve_b - threshold_db, 0.0)
    overlap_excess = np.minimum(excess_a, excess_b)
    conflict_mask = overlap_excess > 0.0
    conflict_steps = np.flatnonzero(conflict_mask).astype(int).tolist()
    conflict_values = overlap_excess[conflict_mask]
    conflict_ratio = float(len(conflict_steps) / len(curve_a)) if len(curve_a) else 0.0
    mean_excess_on_conflict = _mean_or_zero(conflict_values)
    max_excess = float(conflict_values.max()) if conflict_values.size else 0.0
    penalty = (
        0.5 * mean_excess_on_conflict
        + 0.3 * max_excess
        + 0.2 * conflict_ratio
    )
    return penalty, {
        "threshold_db": float(threshold_db),
        "conflict_steps": conflict_steps,
        "conflict_ratio": conflict_ratio,
        "mean_excess_on_conflict": mean_excess_on_conflict,
        "max_excess": max_excess,
    }


def vocals_overlap_penalty(
    curves: TransitionCurves,
    *,
    threshold_db: float,
) -> tuple[float, dict[str, Any]]:
    return simultaneous_high_penalty(
        curves.a_effective_db["vocals"],
        curves.b_effective_db["vocals"],
        threshold_db=threshold_db,
    )


def bass_overlap_penalty(
    curves: TransitionCurves,
    *,
    threshold_db: float,
) -> tuple[float, dict[str, Any]]:
    return simultaneous_high_penalty(
        curves.a_effective_db["bass"],
        curves.b_effective_db["bass"],
        threshold_db=threshold_db,
    )


def drums_overlap_penalty(
    curves: TransitionCurves,
    *,
    threshold_db: float,
) -> tuple[float, dict[str, Any]]:
    return simultaneous_high_penalty(
        curves.a_effective_db["drums"],
        curves.b_effective_db["drums"],
        threshold_db=threshold_db,
    )


def other_overlap_penalty(
    curves: TransitionCurves,
    *,
    threshold_db: float,
) -> tuple[float, dict[str, Any]]:
    return simultaneous_high_penalty(
        curves.a_effective_db["other"],
        curves.b_effective_db["other"],
        threshold_db=threshold_db,
    )


def curve_smoothness_penalty(
    curve: np.ndarray,
    *,
    reference_step_db: float,
) -> tuple[float, dict[str, Any]]:
    penalty, detail = _first_order_change_penalty(
        curve,
        threshold=reference_step_db,
    )
    return penalty, {
        "reference_step_db": float(reference_step_db),
        "valid_delta_steps": int(detail["valid_steps"]),
        "delta_event_steps": list(detail["event_steps"]),
        "event_ratio": float(detail["event_ratio"]),
        "mean_excess_squared": float(detail["mean_excess_squared"]),
        "max_excess_step": float(detail["max_excess"]),
    }


def gain_smoothness_penalty(
    curves: TransitionCurves,
    *,
    reference_step_db: float,
) -> tuple[float, dict[str, Any]]:
    per_curve = {}
    per_curve_detail = {}
    for stem in curves.stems:
        a_penalty, a_detail = curve_smoothness_penalty(
            curves.a_gain_db[stem],
            reference_step_db=reference_step_db,
        )
        b_penalty, b_detail = curve_smoothness_penalty(
            curves.b_gain_db[stem],
            reference_step_db=reference_step_db,
        )
        per_curve[f"a_{stem}"] = a_penalty
        per_curve[f"b_{stem}"] = b_penalty
        per_curve_detail[f"a_{stem}"] = a_detail
        per_curve_detail[f"b_{stem}"] = b_detail
    penalty = float(np.mean(list(per_curve.values()))) if per_curve else 0.0
    return penalty, {
        "reference_step_db": float(reference_step_db),
        "per_curve_penalty": per_curve,
        "per_curve_detail": per_curve_detail,
    }


def total_energy_stability_penalty(
    curves: TransitionCurves,
    *,
    max_step_change_db: float,
) -> tuple[float, dict[str, Any]]:
    all_curves = stack_all_effective_curves(curves)
    total_linear = np.sum(np.power(10.0, all_curves / 20.0, dtype=np.float32), axis=0)
    total_db = 20.0 * np.log10(np.maximum(total_linear, 1e-12))

    if total_db.size <= 2:
        return 0.0, {
            "max_step_change_db": float(max_step_change_db),
            "valid_jerk_steps": 0,
            "energy_jerk_event_steps": [],
            "event_ratio": 0.0,
            "mean_excess_energy_jerk": 0.0,
            "max_excess_energy_jerk": 0.0,
        }

    penalty, detail = _second_order_change_penalty(
        total_db,
        threshold=max_step_change_db,
    )
    return penalty, {
        "max_step_change_db": float(max_step_change_db),
        "valid_jerk_steps": int(detail["valid_steps"]),
        "energy_jerk_event_steps": list(detail["event_steps"]),
        "event_ratio": float(detail["event_ratio"]),
        "mean_excess_energy_jerk": float(detail["mean_excess"]),
        "max_excess_energy_jerk": float(detail["max_excess"]),
    }


SOFT_RULES = {
    "vocals_overlap": SoftScoringRule(
        evaluate=vocals_overlap_penalty,
        kwargs_from_config=lambda config: {
            "threshold_db": config.vocal_overlap_threshold_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.vocal_overlap_scale,
        ),
    ),
    "bass_overlap": SoftScoringRule(
        evaluate=bass_overlap_penalty,
        kwargs_from_config=lambda config: {
            "threshold_db": config.bass_overlap_threshold_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.bass_overlap_scale,
        ),
    ),
    "drums_overlap": SoftScoringRule(
        evaluate=drums_overlap_penalty,
        kwargs_from_config=lambda config: {
            "threshold_db": config.drums_overlap_threshold_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.drums_overlap_scale,
        ),
    ),
    "other_overlap": SoftScoringRule(
        evaluate=other_overlap_penalty,
        kwargs_from_config=lambda config: {
            "threshold_db": config.other_overlap_threshold_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.other_overlap_scale,
        ),
    ),
    "gain_smoothness": SoftScoringRule(
        evaluate=gain_smoothness_penalty,
        kwargs_from_config=lambda config: {
            "reference_step_db": config.gain_smoothness_reference_step_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.gain_smoothness_scale,
        ),
    ),
    "total_energy_stability": SoftScoringRule(
        evaluate=total_energy_stability_penalty,
        kwargs_from_config=lambda config: {
            "max_step_change_db": config.total_energy_max_step_change_db,
        },
        normalize_penalty=lambda raw_penalty, config: _normalize_positive_penalty(
            raw_penalty,
            scale=config.total_energy_stability_scale,
        ),
    ),
}


def default_rule_weights(config: SoftScoringConfig) -> dict[str, float]:
    return {
        "vocals_overlap": float(config.weight_vocal_overlap),
        "bass_overlap": float(config.weight_bass_overlap),
        "drums_overlap": float(config.weight_drums_overlap),
        "other_overlap": float(config.weight_other_overlap),
        "gain_smoothness": float(config.weight_gain_smoothness),
        "total_energy_stability": float(config.weight_total_energy_stability),
    }


def evaluate_soft_scoring(
    candidate: TransitionSpec | TransitionCurves,
    *,
    config: SoftScoringConfig | None = None,
    enabled_rules: Iterable[str] | None = None,
    weights_override: Mapping[str, float] | None = None,
) -> SoftScoringResult:
    """
    Evaluate soft penalties and aggregate them into one scalar.

    This is designed for ablation:
      - enabled_rules controls which components are active
      - weights_override lets different search backends swap weights without touching rule code
    """

    curves = ensure_transition_curves(candidate)
    config = config or SoftScoringConfig(stems=curves.stems)
    enabled = tuple(enabled_rules or SOFT_RULES.keys())
    weights = default_rule_weights(config)
    if weights_override:
        weights.update({k: float(v) for k, v in weights_override.items()})

    penalties: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}

    for rule_name in enabled:
        rule = SOFT_RULES.get(rule_name)
        if rule is None:
            raise KeyError(f"Unknown soft scoring rule: {rule_name}")

        raw_penalty, detail = rule.evaluate(
            curves,
            **rule.kwargs_from_config(config),
        )
        penalty = rule.normalize_penalty(raw_penalty, config)

        penalties[rule_name] = float(penalty)
        details[rule_name] = {
            **detail,
            "raw_penalty": float(raw_penalty),
            "normalized_penalty": float(penalty),
        }

    total_penalty = float(sum(weights[name] * penalties[name] for name in penalties))
    total_score = -total_penalty
    return SoftScoringResult(
        total_penalty=total_penalty,
        total_score=total_score,
        component_penalties=penalties,
        weights={name: weights[name] for name in penalties},
        details=details,
    )

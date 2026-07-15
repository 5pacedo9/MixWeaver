from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, TYPE_CHECKING

import numpy as np

from mixer.mix import GainCurve

if TYPE_CHECKING:
    from searching.candidate.candidate_generator import TransitionCandidate


DEFAULT_STEMS: tuple[str, ...] = ("drums", "vocals", "bass", "other")
StemGainCurves = Mapping[str, GainCurve]
StemFeatureValues = Mapping[str, np.ndarray]
StemCurves = dict[str, np.ndarray]
StemFeatureDict = Mapping[str, Mapping[str, np.ndarray]]


@dataclass(frozen=True)
class TransitionSpec:
    """
    Search input in grid-aligned form.

    `a_*` always refers to the outgoing / previous track.
    `b_*` always refers to the incoming / next track.
    """

    mix_beats: int
    hop: int
    a_gain_curves: StemGainCurves
    b_gain_curves: StemGainCurves
    a_rms_db: StemFeatureValues
    b_rms_db: StemFeatureValues
    stems: tuple[str, ...] = DEFAULT_STEMS
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionCurves:
    """
    Materialized per-step arrays derived from TransitionSpec.

    `a_*` always refers to the outgoing / previous track.
    `b_*` always refers to the incoming / next track.
    """

    mix_beats: int
    hop: int
    num_steps: int
    stems: tuple[str, ...]
    a_gain_db: StemCurves
    b_gain_db: StemCurves
    a_rms_db: StemCurves
    b_rms_db: StemCurves
    a_effective_db: StemCurves
    b_effective_db: StemCurves
    extras: Mapping[str, Any] = field(default_factory=dict)


def infer_num_steps(mix_beats: int, hop: int) -> int:
    # Convention: mix_beats is the number of beat points, not beat intervals.
    # A beat grid of length mix_beats therefore has mix_beats - 1 intervals,
    # and each interval is subdivided into hop grid points, so total steps = (mix_beats - 1) * hop.
    if mix_beats < 2:
        raise ValueError(f"mix_beats must be >= 2, got {mix_beats}")
    if hop <= 0:
        raise ValueError(f"hop must be > 0, got {hop}")
    return (mix_beats - 1) * hop


def _validate_points_db(curve: GainCurve, *, stem_name: str, expected_steps: int) -> None:
    if curve.kind != "points_db":
        raise ValueError(
            f"Search currently only accepts GainCurve(kind='points_db'), "
            f"got kind='{curve.kind}' for stem '{stem_name}'"
        )
    if len(curve.points_db) != expected_steps:
        raise ValueError(
            f"Stem '{stem_name}' points_db length must equal num_steps={expected_steps}, "
            f"got {len(curve.points_db)}"
        )

    times = np.asarray([float(t_sec) for t_sec, _ in curve.points_db], dtype=np.float32)
    if times.size == 0:
        raise ValueError(f"Stem '{stem_name}' points_db must not be empty")
    if np.any(np.diff(times) < 0):
        raise ValueError(f"Stem '{stem_name}' points_db time axis must be non-decreasing")


def _points_db_to_db_array(
    curve: GainCurve,
    *,
    stem_name: str,
    expected_steps: int,
) -> np.ndarray:
    _validate_points_db(curve, stem_name=stem_name, expected_steps=expected_steps)
    db = np.asarray([float(db) for _, db in curve.points_db], dtype=np.float32)
    return np.maximum(db, np.float32(curve.db_floor))


def _validate_feature_db_array(
    values: np.ndarray,
    *,
    stem_name: str,
    expected_steps: int,
) -> np.ndarray:
    db = np.asarray(values, dtype=np.float32)
    if db.ndim != 1:
        raise ValueError(f"Stem '{stem_name}' rms_db must be a 1D array, got ndim={db.ndim}")
    if len(db) != expected_steps:
        raise ValueError(
            f"Stem '{stem_name}' rms_db length must equal num_steps={expected_steps}, "
            f"got {len(db)}"
        )
    return db


def build_transition_curves(spec: TransitionSpec) -> TransitionCurves:
    num_steps = infer_num_steps(spec.mix_beats, spec.hop)
    stems = tuple(spec.stems)

    a_gain_db = {
        stem: _points_db_to_db_array(spec.a_gain_curves[stem], stem_name=f"a_{stem}", expected_steps=num_steps)
        for stem in stems
    }
    b_gain_db = {
        stem: _points_db_to_db_array(spec.b_gain_curves[stem], stem_name=f"b_{stem}", expected_steps=num_steps)
        for stem in stems
    }
    a_rms_db = {
        stem: _validate_feature_db_array(spec.a_rms_db[stem], stem_name=f"a_{stem}", expected_steps=num_steps)
        for stem in stems
    }
    b_rms_db = {
        stem: _validate_feature_db_array(spec.b_rms_db[stem], stem_name=f"b_{stem}", expected_steps=num_steps)
        for stem in stems
    }
    a_effective_db = {stem: a_gain_db[stem] + a_rms_db[stem] for stem in stems}
    b_effective_db = {stem: b_gain_db[stem] + b_rms_db[stem] for stem in stems}

    return TransitionCurves(
        mix_beats=spec.mix_beats,
        hop=spec.hop,
        num_steps=num_steps,
        stems=stems,
        a_gain_db=a_gain_db,
        b_gain_db=b_gain_db,
        a_rms_db=a_rms_db,
        b_rms_db=b_rms_db,
        a_effective_db=a_effective_db,
        b_effective_db=b_effective_db,
        extras=dict(spec.extras),
    )


def ensure_transition_curves(candidate: TransitionSpec | TransitionCurves) -> TransitionCurves:
    if isinstance(candidate, TransitionCurves):
        return candidate
    if isinstance(candidate, TransitionSpec):
        return build_transition_curves(candidate)
    raise TypeError(
        "candidate must be TransitionSpec or TransitionCurves, "
        f"got {type(candidate).__name__}"
    )


def stack_all_effective_curves(curves: TransitionCurves) -> np.ndarray:
    ordered = [curves.a_effective_db[stem] for stem in curves.stems] + [
        curves.b_effective_db[stem] for stem in curves.stems
    ]
    return np.stack(ordered, axis=0)


def _validate_candidate_feature_array(
    values: np.ndarray,
    *,
    name: str,
    expected_steps: int,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got ndim={array.ndim}")
    if len(array) != expected_steps:
        raise ValueError(
            f"{name} length must equal candidate num_steps={expected_steps}, got {len(array)}"
        )
    return array


def _extract_candidate_time_sec(
    stem_features: Mapping[str, np.ndarray],
    *,
    stem: str,
    expected_steps: int,
) -> np.ndarray:
    if "time_sec" not in stem_features:
        raise KeyError(f"Missing 'time_sec' in feature dict for stem '{stem}'")
    return _validate_candidate_feature_array(
        stem_features["time_sec"],
        name=f"{stem}.time_sec",
        expected_steps=expected_steps,
    )


def _extract_candidate_rms_db(
    stem_features: Mapping[str, np.ndarray],
    *,
    stem: str,
    expected_steps: int,
) -> np.ndarray:
    rms_key = f"{stem}_rms_db"
    if rms_key not in stem_features:
        raise KeyError(f"Missing '{rms_key}' in feature dict for stem '{stem}'")
    return _validate_candidate_feature_array(
        stem_features[rms_key],
        name=rms_key,
        expected_steps=expected_steps,
    )


def _build_candidate_gain_curve(time_sec: np.ndarray, gain_db: np.ndarray) -> GainCurve:
    if len(time_sec) != len(gain_db):
        raise ValueError(
            f"time_sec length {len(time_sec)} does not match gain_db length {len(gain_db)}"
        )
    points_db = [(float(t_sec), float(db)) for t_sec, db in zip(time_sec, gain_db)]
    return GainCurve(kind="points_db", points_db=points_db)


def build_transition_spec_from_candidate(
    candidate: "TransitionCandidate",
    *,
    mix_beats: int,
    hop: int,
    a_stem_features: StemFeatureDict,
    b_stem_features: StemFeatureDict,
    stems: Iterable[str] = DEFAULT_STEMS,
) -> TransitionSpec:
    stems = tuple(stems)
    a_gain_curves: dict[str, GainCurve] = {}
    b_gain_curves: dict[str, GainCurve] = {}
    a_rms_db: dict[str, np.ndarray] = {}
    b_rms_db: dict[str, np.ndarray] = {}

    for stem in stems:
        if stem not in candidate.a_gain_db_by_stem or stem not in candidate.b_gain_db_by_stem:
            raise KeyError(f"Candidate '{candidate.candidate_id}' is missing stem '{stem}'")
        if stem not in a_stem_features or stem not in b_stem_features:
            raise KeyError(f"Missing stem features for '{stem}'")

        a_gain_db = np.asarray(candidate.a_gain_db_by_stem[stem], dtype=np.float32)
        b_gain_db = np.asarray(candidate.b_gain_db_by_stem[stem], dtype=np.float32)
        expected_steps = len(a_gain_db)
        if len(b_gain_db) != expected_steps:
            raise ValueError(
                f"Candidate '{candidate.candidate_id}' stem '{stem}' has mismatched gain lengths: "
                f"A={len(a_gain_db)}, B={len(b_gain_db)}"
            )

        a_time_sec = _extract_candidate_time_sec(
            a_stem_features[stem],
            stem=f"a_{stem}",
            expected_steps=expected_steps,
        )
        b_time_sec = _extract_candidate_time_sec(
            b_stem_features[stem],
            stem=f"b_{stem}",
            expected_steps=expected_steps,
        )
        a_rms_db[stem] = _extract_candidate_rms_db(
            a_stem_features[stem],
            stem=stem,
            expected_steps=expected_steps,
        )
        b_rms_db[stem] = _extract_candidate_rms_db(
            b_stem_features[stem],
            stem=stem,
            expected_steps=expected_steps,
        )
        a_gain_curves[stem] = _build_candidate_gain_curve(a_time_sec, a_gain_db)
        b_gain_curves[stem] = _build_candidate_gain_curve(b_time_sec, b_gain_db)

    return TransitionSpec(
        mix_beats=mix_beats,
        hop=hop,
        a_gain_curves=a_gain_curves,
        b_gain_curves=b_gain_curves,
        a_rms_db=a_rms_db,
        b_rms_db=b_rms_db,
        stems=stems,
        extras={"candidate_id": candidate.candidate_id, **dict(candidate.extras)},
    )


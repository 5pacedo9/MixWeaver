# Experiment Rules and Parameters

This file summarizes the main scoring rules, feature-extraction parameters,
and intro/outro search-window construction used by the submitted code and the
sanitized batch result files.

## Soft Scoring

The search minimizes a weighted sum of soft penalties. The reported
`total_score` is the negative of the total penalty:

```text
total_penalty = sum(weight_i * normalized_penalty_i)
total_score = -total_penalty
```

Each raw non-negative penalty is normalized as:

```text
normalized_penalty = raw_penalty / (raw_penalty + scale)
```

### Stem Overlap Rules

The four stem-overlap rules penalize frames where both tracks are active above
the stem-specific threshold. For each frame, the overlap excess is the smaller
of the two above-threshold excess values. The raw penalty combines the mean
conflict excess, maximum conflict excess, and conflict-frame ratio:

```text
raw_penalty = 0.5 * mean_excess_on_conflict
            + 0.3 * max_excess
            + 0.2 * conflict_ratio
```

| Rule | Stem | Threshold | Scale | Weight |
| --- | --- | ---: | ---: | ---: |
| `vocals_overlap` | vocals | -45 dB | 6 | 1.5 |
| `bass_overlap` | bass | -40 dB | 6 | 1.2 |
| `drums_overlap` | drums | -40 dB | 8 | 1.2 |
| `other_overlap` | other | -35 dB | 8 | 1.0 |

### Gain Smoothness

`gain_smoothness` penalizes abrupt first-order changes in each stem gain curve.
For every A/B stem gain curve, adjacent-frame changes above a 4 dB reference
step are accumulated with a squared excess term. The per-curve penalties are
averaged across all A/B stem curves.

| Rule | Reference step | Scale | Weight |
| --- | ---: | ---: | ---: |
| `gain_smoothness` | 4 dB | 16 | 0.8 |

### Total Energy Stability

`total_energy_stability` first sums all effective A/B stem curves in the
linear-amplitude domain, converts the sum back to dB, and penalizes abrupt
second-order changes in the resulting total-energy curve. The raw penalty
combines the mean excess, maximum excess, and event ratio for second-order
changes above the configured threshold.

| Rule | Max second-order step change | Scale | Weight |
| --- | ---: | ---: | ---: |
| `total_energy_stability` | 8 dB | 8 | 0.8 |

## Genetic Algorithm Search

The full search uses a genetic algorithm over per-stem transition-template
choices. Candidate fitness is the soft-scoring `total_score`.

| Parameter | Value |
| --- | ---: |
| Population size | 150 |
| Generations | 150 |
| Mutation rate | 0.1 |
| Crossover rate | 0.8 |
| Tournament size | 3 |
| Elite ratio | 0.02 |
| Early stopping patience | 20 generations |
| Default random seed | 0 |

Batch experiments evaluate five random seeds: `0`, `1`, `2`, `3`, and `4`.
Reported pair-level results use the best seed according to the corresponding
search score.

## Stem Feature Extraction

Stem features are extracted over the selected transition window using
beat-synchronous sampling with `hop = 4` steps per beat.

| Stem | RMS window | Active detection | Active threshold | Minimum active duration |
| --- | ---: | --- | ---: | ---: |
| drums | 0.08 s | no | n/a | n/a |
| vocals | 0.20 s | yes | -20 dB | 3.0 s |
| bass | 0.25 s | no | n/a | n/a |
| other | 0.20 s | yes | -45 dB | 3.0 s |

## Intro/Outro Search Window

The main search mode uses an intro/outro window built from the outgoing track
`A` and incoming track `B`.

1. Compute the available outro length of track `A` in beats.
2. Compute the available intro length of track `B` in beats.
3. Set `mix_beats` to the smaller of these two beat counts.
4. Use the final `mix_beats` beats of track `A`'s outro as the outgoing window.
5. Use the final `mix_beats` beats of track `B`'s intro as the incoming window.
6. Build the transition search window from these beat-index ranges.

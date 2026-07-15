from __future__ import annotations

from dataclasses import dataclass
from math import prod
import random
from typing import Iterable, Mapping, Sequence

from searching.candidate.candidate_generator import (
    PairedStemGroupCandidate,
    TransitionCandidate,
    TransitionContext,
    build_transition_candidate,
)
from searching.common import DEFAULT_STEMS, StemFeatureDict, build_transition_spec_from_candidate
from searching.scoring import SoftScoringConfig, SoftScoringResult, evaluate_soft_scoring


population_size = 150
generations = 150 # 80
mutation_rate = 0.1
crossover_rate = 0.8
tournament_size = 3
elite_ratio = 0.02
early_stop = 20
random_seed = 0


@dataclass(frozen=True)
class GASearchResult:
    best_candidate: TransitionCandidate | None
    best_transition_spec: object | None
    best_soft_result: SoftScoringResult | None
    total_search_space: int
    evaluated_candidates: int
    feasible_candidates: int
    generations_completed: int
    convergence_history: tuple["GAHistoryPoint", ...]


@dataclass(frozen=True)
class GAHistoryPoint:
    generation: int
    generation_best_fitness: float
    best_so_far_fitness: float
    feasible_population: int
    evaluated_unique: int


@dataclass(frozen=True)
class _EvaluatedIndividual:
    genes: tuple[int, ...]
    candidate: TransitionCandidate
    soft_result: SoftScoringResult | None
    fitness: float
    is_feasible: bool


def _compute_search_space_size(
    *,
    stems: Sequence[str],
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
) -> int:
    return prod(len(group_banks[stem]) for stem in stems)


def _full_length_candidate_indices(
    *,
    stem: str,
    mix_beats: int,
    bank: Sequence[PairedStemGroupCandidate],
) -> tuple[int, ...]:
    indices = [
        idx
        for idx, candidate in enumerate(bank)
        if candidate.extras.get("window_length_beats") == mix_beats
    ]
    if indices:
        return tuple(indices)

    # Some ablation setups (for example basic-swap-only banks built directly in
    # experiments) may not annotate window metadata. In that case we still want
    # the GA to initialize successfully and simply fall back to the whole bank.
    indices = [
        idx
        for idx, candidate in enumerate(bank)
        if candidate.extras.get("window_length_beats") is None
    ]
    if indices:
        return tuple(indices)

    indices = list(range(len(bank)))
    if not indices:
        raise ValueError(f"Stem '{stem}' has an empty bank")
    return tuple(indices)


def _sample_individual(
    *,
    rng: random.Random,
    stems: Sequence[str],
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
    full_length_indices: Mapping[str, Sequence[int]],
    prefer_full_length: bool,
) -> tuple[int, ...]:
    genes: list[int] = []
    for stem in stems:
        bank = group_banks[stem]
        if prefer_full_length:
            choices = tuple(full_length_indices[stem])
            genes.append(rng.choice(choices))
        else:
            genes.append(rng.randrange(len(bank)))
    return tuple(genes)


def _build_initial_population(
    *,
    rng: random.Random,
    stems: Sequence[str],
    mix_beats: int,
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
) -> list[tuple[int, ...]]:
    full_length_indices = {
        stem: _full_length_candidate_indices(
            stem=stem,
            mix_beats=mix_beats,
            bank=group_banks[stem],
        )
        for stem in stems
    }
    preferred_count = int(round(population_size * 0.7))
    preferred_count = min(population_size, max(0, preferred_count))

    population: list[tuple[int, ...]] = []
    for idx in range(population_size):
        population.append(
            _sample_individual(
                rng=rng,
                stems=stems,
                group_banks=group_banks,
                full_length_indices=full_length_indices,
                prefer_full_length=idx < preferred_count,
            )
        )
    return population


def _candidate_id_from_genes(genes: Sequence[int]) -> str:
    return "ga_candidate_" + "_".join(str(gene) for gene in genes)


def _evaluate_individual(
    *,
    genes: tuple[int, ...],
    stems: Sequence[str],
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
    mix_beats: int,
    hop: int,
    a_stem_features: StemFeatureDict,
    b_stem_features: StemFeatureDict,
    soft_config: SoftScoringConfig | None,
    soft_enabled_rules: Iterable[str] | None,
    soft_weights_override: Mapping[str, float] | None,
) -> _EvaluatedIndividual:
    selected_groups = [
        group_banks[stem][gene_idx]
        for stem, gene_idx in zip(stems, genes)
    ]
    candidate = build_transition_candidate(
        candidate_id=_candidate_id_from_genes(genes),
        stems=stems,
        selected_groups=selected_groups,
    )
    spec = build_transition_spec_from_candidate(
        candidate,
        mix_beats=mix_beats,
        hop=hop,
        a_stem_features=a_stem_features,
        b_stem_features=b_stem_features,
        stems=stems,
    )
    soft_result = evaluate_soft_scoring(
        spec,
        config=soft_config,
        enabled_rules=soft_enabled_rules,
        weights_override=soft_weights_override,
    )
    return _EvaluatedIndividual(
        genes=genes,
        candidate=candidate,
        soft_result=soft_result,
        fitness=float(soft_result.total_score),
        is_feasible=True,
    )


def _tournament_select(
    *,
    rng: random.Random,
    evaluated_population: Sequence[_EvaluatedIndividual],
) -> _EvaluatedIndividual:
    size = min(tournament_size, len(evaluated_population))
    contenders = rng.sample(list(evaluated_population), k=size)
    return max(contenders, key=lambda item: item.fitness)


def _crossover(
    *,
    rng: random.Random,
    parent_a: tuple[int, ...],
    parent_b: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(parent_a) != len(parent_b):
        raise ValueError("Parent gene lengths must match")
    if rng.random() >= crossover_rate:
        return parent_a, parent_b

    child_a: list[int] = []
    child_b: list[int] = []
    for gene_a, gene_b in zip(parent_a, parent_b):
        if rng.random() < 0.5:
            child_a.append(gene_a)
            child_b.append(gene_b)
        else:
            child_a.append(gene_b)
            child_b.append(gene_a)
    return tuple(child_a), tuple(child_b)


def _mutate(
    *,
    rng: random.Random,
    genes: tuple[int, ...],
    stems: Sequence[str],
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
) -> tuple[int, ...]:
    mutated = list(genes)
    for idx, stem in enumerate(stems):
        if rng.random() < mutation_rate:
            mutated[idx] = rng.randrange(len(group_banks[stem]))
    return tuple(mutated)


def ga_search(
    *,
    context: TransitionContext,
    group_banks: Mapping[str, Sequence[PairedStemGroupCandidate]],
    mix_beats: int,
    hop: int,
    a_stem_features: StemFeatureDict,
    b_stem_features: StemFeatureDict,
    stems: Iterable[str] = DEFAULT_STEMS,
    soft_config: SoftScoringConfig | None = None,
    soft_enabled_rules: Iterable[str] | None = None,
    soft_weights_override: Mapping[str, float] | None = None,
    random_seed_override: int | None = None,
) -> GASearchResult:
    stems = tuple(stems)
    rng = random.Random(random_seed if random_seed_override is None else int(random_seed_override))

    missing = [stem for stem in stems if stem not in group_banks]
    if missing:
        raise KeyError(f"Missing group banks for stems: {missing}")
    if any(len(group_banks[stem]) == 0 for stem in stems):
        empty = [stem for stem in stems if len(group_banks[stem]) == 0]
        raise ValueError(f"Empty group banks for stems: {empty}")

    search_space_size = _compute_search_space_size(stems=stems, group_banks=group_banks)
    population = _build_initial_population(
        rng=rng,
        stems=stems,
        mix_beats=mix_beats,
        group_banks=group_banks,
    )

    cache: dict[tuple[int, ...], _EvaluatedIndividual] = {}
    best_individual: _EvaluatedIndividual | None = None
    feasible_candidates = 0
    generations_without_improvement = 0
    generations_completed = 0
    convergence_history: list[GAHistoryPoint] = []

    for generation_idx in range(generations):
        evaluated_population: list[_EvaluatedIndividual] = []
        for genes in population:
            cached = cache.get(genes)
            if cached is None:
                cached = _evaluate_individual(
                    genes=genes,
                    stems=stems,
                    group_banks=group_banks,
                    mix_beats=mix_beats,
                    hop=hop,
                    a_stem_features=a_stem_features,
                    b_stem_features=b_stem_features,
                    soft_config=soft_config,
                    soft_enabled_rules=soft_enabled_rules,
                    soft_weights_override=soft_weights_override,
                )
                cache[genes] = cached
                if cached.is_feasible:
                    feasible_candidates += 1
            evaluated_population.append(cached)

        current_best = max(evaluated_population, key=lambda item: item.fitness)
        if best_individual is None or current_best.fitness > best_individual.fitness:
            best_individual = current_best
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        generations_completed = generation_idx + 1
        convergence_history.append(
            GAHistoryPoint(
                generation=generations_completed,
                generation_best_fitness=float(current_best.fitness),
                best_so_far_fitness=float(best_individual.fitness),
                feasible_population=sum(1 for item in evaluated_population if item.is_feasible),
                evaluated_unique=len(cache),
            )
        )
        if generations_without_improvement >= early_stop:
            break

        elite_count = max(1, int(round(population_size * elite_ratio)))
        elites = sorted(
            evaluated_population,
            key=lambda item: item.fitness,
            reverse=True,
        )[:elite_count]
        next_population = [elite.genes for elite in elites]

        while len(next_population) < population_size:
            parent_a = _tournament_select(
                rng=rng,
                evaluated_population=evaluated_population,
            )
            parent_b = _tournament_select(
                rng=rng,
                evaluated_population=evaluated_population,
            )
            child_a, child_b = _crossover(
                rng=rng,
                parent_a=parent_a.genes,
                parent_b=parent_b.genes,
            )
            next_population.append(
                _mutate(
                    rng=rng,
                    genes=child_a,
                    stems=stems,
                    group_banks=group_banks,
                )
            )
            if len(next_population) < population_size:
                next_population.append(
                    _mutate(
                        rng=rng,
                        genes=child_b,
                        stems=stems,
                        group_banks=group_banks,
                    )
                )

        population = next_population[:population_size]

    if best_individual is None or not best_individual.is_feasible or best_individual.soft_result is None:
        return GASearchResult(
            best_candidate=None,
            best_transition_spec=None,
            best_soft_result=None,
            total_search_space=search_space_size,
            evaluated_candidates=len(cache),
            feasible_candidates=feasible_candidates,
            generations_completed=generations_completed,
            convergence_history=tuple(convergence_history),
        )

    best_transition_spec = build_transition_spec_from_candidate(
        best_individual.candidate,
        mix_beats=mix_beats,
        hop=hop,
        a_stem_features=a_stem_features,
        b_stem_features=b_stem_features,
        stems=stems,
    )
    return GASearchResult(
        best_candidate=best_individual.candidate,
        best_transition_spec=best_transition_spec,
        best_soft_result=best_individual.soft_result,
        total_search_space=search_space_size,
        evaluated_candidates=len(cache),
        feasible_candidates=feasible_candidates,
        generations_completed=generations_completed,
        convergence_history=tuple(convergence_history),
    )

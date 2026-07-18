import numpy as np
import pytest

from genomehmm.hmm.baum_welch import (
    TrainingConfig,
    baum_welch,
    label_gc_rich_state,
    train_with_restarts,
)
from genomehmm.hmm.forward_backward import forward_backward
from genomehmm.hmm.model import DiscreteHMM


def _sample_sequences(
    model: DiscreteHMM,
    *,
    count: int,
    length: int,
    seed: int,
) -> tuple[tuple[str, ...], ...]:
    rng = np.random.default_rng(seed)
    sequences: list[tuple[str, ...]] = []
    for _ in range(count):
        state = int(rng.choice(model.n_states, p=model.pi))
        observations: list[str] = []
        for time in range(length):
            symbol = int(rng.choice(len(model.symbols), p=model.emission[state]))
            observations.append(model.symbols[symbol])
            if time + 1 < length:
                state = int(rng.choice(model.n_states, p=model.transition[state]))
        sequences.append(tuple(observations))
    return tuple(sequences)


def _acgt_model() -> DiscreteHMM:
    return DiscreteHMM(
        pi=np.array([0.8, 0.2]),
        transition=np.array([[0.995, 0.005], [0.01, 0.99]]),
        emission=np.array([[0.35, 0.15, 0.15, 0.35], [0.1, 0.4, 0.4, 0.1]]),
        symbols=("A", "C", "G", "T"),
    )


def test_restarts_learn_normalized_models_with_monotone_likelihood() -> None:
    sequences = _sample_sequences(_acgt_model(), count=6, length=400, seed=11)
    config = TrainingConfig(
        max_iterations=40,
        tolerance=1e-6,
        pseudocount=1e-6,
        restarts=3,
        seed=17,
    )

    result = train_with_restarts(sequences, ("A", "C", "G", "T"), config)

    assert len(result.runs) == 3
    assert result.best_index == int(np.argmax([run.history[-1] for run in result.runs]))
    assert all(np.all(np.diff(run.history) >= -1e-8) for run in result.runs)
    assert np.allclose(result.model.pi.sum(), 1.0)
    assert np.allclose(result.model.transition.sum(axis=1), 1.0)
    assert np.allclose(result.model.emission.sum(axis=1), 1.0)


def test_restarts_are_reproducible_from_seed() -> None:
    sequences = _sample_sequences(_acgt_model(), count=2, length=80, seed=12)
    config = TrainingConfig(max_iterations=3, restarts=2, seed=23)

    first = train_with_restarts(sequences, ("A", "C", "G", "T"), config)
    second = train_with_restarts(sequences, ("A", "C", "G", "T"), config)

    assert first.best_index == second.best_index
    for first_run, second_run in zip(first.runs, second.runs, strict=True):
        assert np.array_equal(first_run.initial_model.pi, second_run.initial_model.pi)
        assert np.array_equal(
            first_run.initial_model.transition, second_run.initial_model.transition
        )
        assert np.array_equal(first_run.initial_model.emission, second_run.initial_model.emission)
        assert first_run.history == second_run.history


def test_baum_welch_uses_each_sequence_start_for_initial_counts() -> None:
    initial_model = DiscreteHMM(
        pi=np.array([0.55, 0.45]),
        transition=np.array([[0.8, 0.2], [0.25, 0.75]]),
        emission=np.array([[0.7, 0.3], [0.2, 0.8]]),
        symbols=("A", "C"),
    )
    sequences = (("A", "A", "C"), ("C", "C"), ("A",))
    pseudocount = 0.125
    expected_counts = np.full(2, pseudocount)
    for sequence in sequences:
        expected_counts += forward_backward(initial_model, sequence).gamma[0]

    run = baum_welch(
        sequences,
        initial_model,
        TrainingConfig(max_iterations=1, tolerance=0.0, pseudocount=pseudocount),
    )

    assert np.allclose(run.model.pi, expected_counts / expected_counts.sum())
    assert len(run.history) == 2
    assert not run.converged


def test_baum_welch_reports_convergence_and_iteration_cap() -> None:
    model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[0.5, 0.5]]),
        symbols=("A", "C"),
    )
    sequences = (("A", "C"),)

    converged = baum_welch(
        sequences,
        model,
        TrainingConfig(max_iterations=5, tolerance=1e-6, pseudocount=0.0),
    )
    capped = baum_welch(
        (("A", "A"),),
        model,
        TrainingConfig(max_iterations=1, tolerance=0.0, pseudocount=0.0),
    )

    assert converged.converged
    assert len(converged.history) == 2
    assert not capped.converged
    assert len(capped.history) == 2


def test_label_gc_rich_state_respects_symbol_order() -> None:
    model = DiscreteHMM(
        pi=np.array([0.5, 0.5]),
        transition=np.array([[0.9, 0.1], [0.1, 0.9]]),
        emission=np.array([[0.35, 0.15, 0.35, 0.15], [0.1, 0.4, 0.1, 0.4]]),
        symbols=("T", "G", "A", "C"),
    )

    assert label_gc_rich_state(model) == 1


def test_baum_welch_rejects_non_finite_or_unnormalizable_updates() -> None:
    impossible_model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[1.0, 0.0]]),
        symbols=("A", "C"),
    )
    unreachable_state_model = DiscreteHMM(
        pi=np.array([1.0, 0.0]),
        transition=np.array([[1.0, 0.0], [0.0, 1.0]]),
        emission=np.array([[1.0], [1.0]]),
        symbols=("A",),
    )

    with pytest.raises(FloatingPointError, match="non-finite"):
        baum_welch(
            (("C",),),
            impossible_model,
            TrainingConfig(max_iterations=1, pseudocount=0.0),
        )
    with pytest.raises(FloatingPointError, match="normalize"):
        baum_welch(
            (("A", "A"),),
            unreachable_state_model,
            TrainingConfig(max_iterations=1, pseudocount=0.0),
        )


def test_training_rejects_empty_input_and_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="at least one sequence"):
        train_with_restarts((), ("A", "C", "G", "T"), TrainingConfig())
    with pytest.raises(ValueError, match="max_iterations"):
        TrainingConfig(max_iterations=0)
    with pytest.raises(ValueError, match="pseudocount"):
        TrainingConfig(pseudocount=-1.0)
    with pytest.raises(ValueError, match="restarts"):
        TrainingConfig(restarts=0)

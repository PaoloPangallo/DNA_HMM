"""Baum-Welch training for multiple first-order discrete observation sequences."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from genomehmm.hmm.first_order_forward_backward import first_order_forward_backward
from genomehmm.hmm.first_order_model import FirstOrderHMM, FloatArray, IntArray
from genomehmm.hmm.baum_welch import TrainingConfig, _validated_sequences, _normalize, ProgressReporter


@dataclass(frozen=True, slots=True)
class FirstOrderTrainingRun:
    """The initial and learned first-order model plus one EM likelihood trace."""

    initial_model: FirstOrderHMM
    model: FirstOrderHMM
    history: tuple[float, ...]
    converged: bool


@dataclass(frozen=True, slots=True)
class FirstOrderTrainingResult:
    """All restart runs and the first-order run with highest final likelihood."""

    model: FirstOrderHMM
    runs: tuple[FirstOrderTrainingRun, ...]
    best_index: int


def _expectation_counts(
    model: FirstOrderHMM,
    encoded_sequences: tuple[IntArray, ...],
    pseudocount: float,
) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    n_symbols = len(model.symbols)
    initial_counts = np.full(model.n_states, pseudocount, dtype=np.float64)
    transition_counts = np.full(
        (model.n_states, model.n_states), pseudocount, dtype=np.float64
    )
    emission_counts = np.full(
        (model.n_states, n_symbols, n_symbols), pseudocount, dtype=np.float64
    )
    total_log_likelihood = 0.0

    for encoded in encoded_sequences:
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            result = first_order_forward_backward(model, encoded, include_xi=True)
        if (
            not np.isfinite(result.log_likelihood)
            or not np.all(np.isfinite(result.gamma))
            or result.xi is None
            or not np.all(np.isfinite(result.xi))
        ):
            raise FloatingPointError("non-finite value encountered during expectation step")

        total_log_likelihood += result.log_likelihood
        initial_counts += result.gamma[0]
        transition_counts += np.sum(result.xi, axis=0)

        # Update first-order emission counts
        # gamma_t has shape (T-1, n_states)
        gamma_t = result.gamma[1:]
        prev_idx = encoded[:-1]
        curr_idx = encoded[1:]
        for state_idx in range(model.n_states):
            np.add.at(
                emission_counts[state_idx],
                (prev_idx, curr_idx),
                gamma_t[:, state_idx]
            )

    if not np.isfinite(total_log_likelihood):
        raise FloatingPointError("non-finite total log-likelihood")
    return total_log_likelihood, initial_counts, transition_counts, emission_counts


def first_order_baum_welch(
    sequences: Sequence[Sequence[str]],
    initial_model: FirstOrderHMM,
    config: TrainingConfig,
    progress_reporter: ProgressReporter | None = None,
) -> FirstOrderTrainingRun:
    """Fit one first-order HMM with multi-sequence Baum-Welch EM."""
    training_sequences = _validated_sequences(sequences)
    encoded_sequences = tuple(initial_model.encode(seq) for seq in training_sequences)
    model = initial_model
    history: list[float] = []

    # Compute initial likelihood and counts
    likelihood, initial_counts, transition_counts, emission_counts = (
        _expectation_counts(model, encoded_sequences, config.pseudocount)
    )
    history.append(likelihood)

    for iteration in range(config.max_iterations):
        if progress_reporter is not None:
            progress_reporter(restart=0, total_restarts=1, iteration=iteration, total_iterations=config.max_iterations)
        
        # M-step: Update model parameters
        # For first-order emission_counts, we must normalize axis=2 (each row of the transition grid for each state)
        new_emission = _normalize(emission_counts, axis=2, name="emission")
        model = FirstOrderHMM(
            pi=_normalize(initial_counts, axis=None, name="initial"),
            transition=_normalize(transition_counts, axis=1, name="transition"),
            emission=new_emission,
            symbols=model.symbols,
        )
        
        # E-step: Compute new likelihood and counts
        next_likelihood, initial_counts, transition_counts, emission_counts = (
            _expectation_counts(model, encoded_sequences, config.pseudocount)
        )
        
        improvement = next_likelihood - likelihood
        if improvement < -1e-8:
            raise FloatingPointError(
                f"log-likelihood decreased by {-improvement:.12g} during Baum-Welch"
            )
        history.append(next_likelihood)
        
        if 0.0 <= improvement < config.tolerance:
            return FirstOrderTrainingRun(initial_model, model, tuple(history), converged=True)
            
        likelihood = next_likelihood

    return FirstOrderTrainingRun(initial_model, model, tuple(history), converged=False)


def _initial_first_order_model(rng: np.random.Generator, symbols: tuple[str, ...]) -> FirstOrderHMM:
    pi = rng.dirichlet(np.array([8.0, 2.0]))
    transition = np.vstack(
        [
            rng.dirichlet(np.array([200.0, 1.0])),
            rng.dirichlet(np.array([1.0, 100.0])),
        ]
    )
    
    # emission shape: (2, 4, 4) (state, prev, curr)
    emission = np.empty((2, 4, 4), dtype=np.float64)
    for prev in range(4):
        # State 0: AT-rich background (A/T favored)
        emission[0, prev] = rng.dirichlet(np.array([3.0, 2.0, 2.0, 3.0]))
        
        # State 1: GC-rich CpG Island (G/C favored, especially G after C)
        if prev == 1:  # prev is C (A=0, C=1, G=2, T=3), favor curr is G
            emission[1, prev] = rng.dirichlet(np.array([2.0, 3.0, 6.0, 2.0]))
        else:
            emission[1, prev] = rng.dirichlet(np.array([2.0, 4.0, 4.0, 2.0]))
            
    return FirstOrderHMM(pi, transition, emission, symbols)


def train_first_order_with_restarts(
    sequences: Sequence[Sequence[str]],
    symbols: Sequence[str],
    config: TrainingConfig,
    progress_reporter: ProgressReporter | None = None,
) -> FirstOrderTrainingResult:
    """Train first-order HMM using random initializations and select the one with highest likelihood."""
    training_sequences = _validated_sequences(sequences)
    symbol_tuple = tuple(symbols)
    if len(symbol_tuple) != 4:
        raise ValueError("restart initialization requires exactly four symbols")

    rng = np.random.default_rng(config.seed)
    runs: list[FirstOrderTrainingRun] = []
    for restart in range(config.restarts):
        if progress_reporter is not None:
            progress_reporter(restart=restart, total_restarts=config.restarts, iteration=0, total_iterations=config.max_iterations)
        model = _initial_first_order_model(rng, symbol_tuple)
        
        wrapped_reporter = None
        if progress_reporter is not None:
            def make_reporter(r=restart):
                return lambda *, restart, total_restarts, iteration, total_iterations: progress_reporter(
                    restart=r,
                    total_restarts=config.restarts,
                    iteration=iteration,
                    total_iterations=total_iterations
                )
            wrapped_reporter = make_reporter()
        kwargs = {"progress_reporter": wrapped_reporter} if wrapped_reporter is not None else {}
        run = first_order_baum_welch(training_sequences, model, config, **kwargs)
        runs.append(run)
        
    best_index = int(np.argmax([run.history[-1] for run in runs]))
    return FirstOrderTrainingResult(runs[best_index].model, runs, best_index)

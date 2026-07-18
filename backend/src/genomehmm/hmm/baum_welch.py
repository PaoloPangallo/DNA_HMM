"""Baum-Welch training for multiple discrete observation sequences."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from genomehmm.hmm.forward_backward import forward_backward
from genomehmm.hmm.model import DiscreteHMM, FloatArray, IntArray


class ProgressReporter(Protocol):
    """Callback protocol for reporting training progress."""

    def __call__(self, *, restart: int, total_restarts: int, iteration: int, total_iterations: int) -> None: ...


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Controls EM convergence, smoothing, and deterministic restarts."""

    max_iterations: int = 20
    tolerance: float = 1e-6
    pseudocount: float = 1e-6
    restarts: int = 1
    seed: int = 17

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if not np.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("tolerance must be finite and non-negative")
        if not np.isfinite(self.pseudocount) or self.pseudocount < 0.0:
            raise ValueError("pseudocount must be finite and non-negative")
        if self.restarts <= 0:
            raise ValueError("restarts must be positive")


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """The initial and learned model plus one EM likelihood trace."""

    initial_model: DiscreteHMM
    model: DiscreteHMM
    history: tuple[float, ...]
    converged: bool


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """All restart runs and the run with highest final likelihood."""

    model: DiscreteHMM
    runs: tuple[TrainingRun, ...]
    best_index: int


def _validated_sequences(
    sequences: Sequence[Sequence[str]],
) -> tuple[tuple[str, ...], ...]:
    if not sequences:
        raise ValueError("training requires at least one sequence")
    copied = tuple(tuple(sequence) for sequence in sequences)
    if any(not sequence for sequence in copied):
        raise ValueError("training sequences must not be empty")
    return copied


def _normalize(counts: FloatArray, *, axis: int | None, name: str) -> FloatArray:
    totals = np.sum(counts, axis=axis, keepdims=axis is not None)
    if not np.all(np.isfinite(counts)) or not np.all(np.isfinite(totals)):
        raise FloatingPointError(f"cannot normalize non-finite {name} counts")
    if np.any(totals <= 0.0):
        raise FloatingPointError(f"cannot normalize {name} counts with zero total")
    normalized = counts / totals
    if not np.all(np.isfinite(normalized)):
        raise FloatingPointError(f"cannot normalize {name} counts")
    return normalized


def _expectation_counts(
    model: DiscreteHMM,
    encoded_sequences: tuple[IntArray, ...],
    pseudocount: float,
) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    initial_counts = np.full(model.n_states, pseudocount, dtype=np.float64)
    transition_counts = np.full(
        (model.n_states, model.n_states), pseudocount, dtype=np.float64
    )
    emission_counts = np.full(
        (model.n_states, len(model.symbols)), pseudocount, dtype=np.float64
    )
    total_log_likelihood = 0.0

    for encoded in encoded_sequences:
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            result = forward_backward(model, encoded)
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
        for symbol_index in range(len(model.symbols)):
            emission_counts[:, symbol_index] += np.sum(
                result.gamma[encoded == symbol_index], axis=0
            )

    if not np.isfinite(total_log_likelihood):
        raise FloatingPointError("non-finite total log-likelihood")
    return total_log_likelihood, initial_counts, transition_counts, emission_counts


def _total_log_likelihood(
    model: DiscreteHMM, sequences: tuple[tuple[str, ...], ...]
) -> float:
    total = 0.0
    for sequence in sequences:
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            likelihood = forward_backward(model, sequence, include_xi=False).log_likelihood
        if not np.isfinite(likelihood):
            raise FloatingPointError("non-finite log-likelihood after maximization step")
        total += likelihood
    if not np.isfinite(total):
        raise FloatingPointError("non-finite total log-likelihood")
    return total


def baum_welch(
    sequences: Sequence[Sequence[str]],
    initial_model: DiscreteHMM,
    config: TrainingConfig,
    progress_reporter: ProgressReporter | None = None,
) -> TrainingRun:
    """Fit one HMM with multi-sequence Baum-Welch expectation-maximization."""
    training_sequences = _validated_sequences(sequences)
    # Pre-encode sequences once to avoid encoding them on every expectation step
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
        model = DiscreteHMM(
            pi=_normalize(initial_counts, axis=None, name="initial"),
            transition=_normalize(transition_counts, axis=1, name="transition"),
            emission=_normalize(emission_counts, axis=1, name="emission"),
            symbols=model.symbols,
        )
        
        # E-step: Compute new likelihood and counts for next iteration/convergence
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
            return TrainingRun(initial_model, model, tuple(history), converged=True)
            
        likelihood = next_likelihood

    return TrainingRun(initial_model, model, tuple(history), converged=False)


def _initial_model(rng: np.random.Generator, symbols: tuple[str, ...]) -> DiscreteHMM:
    pi = rng.dirichlet(np.array([8.0, 2.0]))
    transition = np.vstack(
        [
            rng.dirichlet(np.array([200.0, 1.0])),
            rng.dirichlet(np.array([1.0, 100.0])),
        ]
    )
    emission = np.vstack(
        [
            rng.dirichlet(np.array([3.0, 2.0, 2.0, 3.0])),
            rng.dirichlet(np.array([2.0, 4.0, 4.0, 2.0])),
        ]
    )
    return DiscreteHMM(pi, transition, emission, symbols)


def train_with_restarts(
    sequences: Sequence[Sequence[str]],
    symbols: Sequence[str],
    config: TrainingConfig,
    progress_reporter: ProgressReporter | None = None,
) -> TrainingResult:
    """Train deterministic random initializations and select final likelihood."""
    training_sequences = _validated_sequences(sequences)
    symbol_tuple = tuple(symbols)
    if len(symbol_tuple) != 4:
        raise ValueError("restart initialization requires exactly four symbols")

    rng = np.random.default_rng(config.seed)
    runs: list[TrainingRun] = []
    for restart in range(config.restarts):
        if progress_reporter is not None:
            progress_reporter(restart=restart, total_restarts=config.restarts, iteration=0, total_iterations=config.max_iterations)
        model = _initial_model(rng, symbol_tuple)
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
        run = baum_welch(training_sequences, model, config, **kwargs)
        runs.append(run)
    best_index = int(np.argmax([run.history[-1] for run in runs]))
    return TrainingResult(runs[best_index].model, runs, best_index)


def label_gc_rich_state(model: DiscreteHMM) -> int:
    """Return the state whose combined C/G emission probability is greatest."""
    try:
        c_index = model.symbols.index("C")
        g_index = model.symbols.index("G")
    except ValueError:
        raise ValueError("model symbols must include C and G") from None
    return int(np.argmax(model.emission[:, c_index] + model.emission[:, g_index]))

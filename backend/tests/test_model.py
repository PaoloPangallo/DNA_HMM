from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from genomehmm.hmm.model import DiscreteHMM
from genomehmm.hmm.numerics import logsumexp


def test_model_validates_and_encodes() -> None:
    model = DiscreteHMM(
        pi=np.array([0.8, 0.2]),
        transition=np.array([[0.7, 0.3], [0.4, 0.6]]),
        emission=np.array([[0.2, 0.4, 0.4], [0.5, 0.4, 0.1]]),
        symbols=("1", "2", "3"),
    )

    assert model.n_states == 2
    assert model.encode(("3", "1", "3")).tolist() == [2, 0, 2]
    assert model.pi.dtype == np.float64
    assert model.transition.dtype == np.float64
    assert model.emission.dtype == np.float64


def test_model_is_frozen() -> None:
    model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[1.0]]),
        symbols=("A",),
    )

    with pytest.raises(FrozenInstanceError):
        model.pi = np.array([1.0])


def test_invalid_transition_is_rejected() -> None:
    with pytest.raises(ValueError, match="transition rows must sum to 1"):
        DiscreteHMM(
            np.array([0.5, 0.5]),
            np.array([[0.8, 0.3], [0.4, 0.6]]),
            np.array([[0.5, 0.5], [0.5, 0.5]]),
            ("A", "C"),
        )


def test_unknown_observation_is_rejected() -> None:
    model = DiscreteHMM(
        np.array([1.0]),
        np.array([[1.0]]),
        np.array([[0.5, 0.5]]),
        ("A", "C"),
    )

    with pytest.raises(ValueError, match="unknown observation symbol: G"):
        model.encode(("A", "G"))


@pytest.mark.parametrize(
    ("pi", "transition", "emission", "symbols", "message"),
    [
        (
            np.array([[1.0]]),
            np.array([[1.0]]),
            np.array([[1.0]]),
            ("A",),
            "pi must be one-dimensional",
        ),
        (
            np.array([1.0]),
            np.array([1.0]),
            np.array([[1.0]]),
            ("A",),
            "transition must be two-dimensional",
        ),
        (
            np.array([0.5, 0.5]),
            np.array([[1.0]]),
            np.array([[0.5, 0.5], [0.5, 0.5]]),
            ("A", "C"),
            "transition shape must be",
        ),
        (
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([1.0]),
            ("A",),
            "emission must be two-dimensional",
        ),
        (
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([[0.5], [0.5]]),
            ("A",),
            "emission rows must match states",
        ),
        (
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([[0.5, 0.5]]),
            ("A",),
            "symbols must match emission columns",
        ),
    ],
)
def test_invalid_dimensions_are_rejected(
    pi: np.ndarray,
    transition: np.ndarray,
    emission: np.ndarray,
    symbols: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        DiscreteHMM(pi, transition, emission, symbols)


@pytest.mark.parametrize(
    ("pi", "transition", "emission"),
    [
        (np.array([np.nan]), np.array([[1.0]]), np.array([[1.0]])),
        (np.array([1.0]), np.array([[np.inf]]), np.array([[1.0]])),
        (np.array([1.0]), np.array([[1.0]]), np.array([[np.nan]])),
    ],
)
def test_non_finite_probabilities_are_rejected(
    pi: np.ndarray, transition: np.ndarray, emission: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="finite"):
        DiscreteHMM(pi, transition, emission, ("A",))


@pytest.mark.parametrize(
    ("pi", "transition", "emission"),
    [
        (np.array([-0.1, 1.1]), np.eye(2), np.ones((2, 1))),
        (np.array([1.0]), np.array([[-1.0]]), np.array([[1.0]])),
        (np.array([1.0]), np.array([[1.0]]), np.array([[-1.0]])),
    ],
)
def test_negative_probabilities_are_rejected(
    pi: np.ndarray, transition: np.ndarray, emission: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        DiscreteHMM(pi, transition, emission, ("A",))


def test_symbols_must_be_unique() -> None:
    with pytest.raises(ValueError, match="symbols must be unique"):
        DiscreteHMM(
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([[0.5, 0.5]]),
            ("A", "A"),
        )


@pytest.mark.parametrize(
    ("pi", "transition", "emission", "message"),
    [
        (np.array([0.8]), np.array([[1.0]]), np.array([[1.0]]), "pi must sum to 1"),
        (
            np.array([1.0]),
            np.array([[1.0]]),
            np.array([[0.8]]),
            "emission rows must sum to 1",
        ),
    ],
)
def test_non_normalized_probabilities_are_rejected(
    pi: np.ndarray, transition: np.ndarray, emission: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        DiscreteHMM(pi, transition, emission, ("A",))


def test_log_parameters_map_exact_zero_to_negative_infinity() -> None:
    model = DiscreteHMM(
        np.array([1.0, 0.0]),
        np.array([[1.0, 0.0], [0.5, 0.5]]),
        np.array([[0.0, 1.0], [0.25, 0.75]]),
        ("A", "C"),
    )

    log_pi, log_transition, log_emission = model.log_parameters()

    assert log_pi.tolist() == [0.0, -np.inf]
    assert log_transition[0].tolist() == [0.0, -np.inf]
    assert log_emission[0].tolist() == [-np.inf, 0.0]


def test_logsumexp_all_negative_infinity() -> None:
    values = np.array([[-np.inf, -np.inf], [0.0, np.log(2.0)]])
    result = logsumexp(values, axis=1)

    assert result[0] == -np.inf
    assert np.isclose(result[1], np.log(3.0))


def test_logsumexp_reduces_all_axes() -> None:
    result = logsumexp(np.log(np.array([[1.0, 2.0], [3.0, 4.0]])))

    assert result.shape == ()
    assert np.isclose(result, np.log(10.0))


def test_logsumexp_propagates_positive_infinity() -> None:
    result = logsumexp(np.array([0.0, np.inf]))

    assert result == np.inf


def test_logsumexp_propagates_nan() -> None:
    result = logsumexp(np.array([0.0, np.nan]))

    assert np.isnan(result)

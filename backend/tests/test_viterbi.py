from itertools import product

import numpy as np
import pytest

from genomehmm.hmm.model import DiscreteHMM
from genomehmm.hmm.viterbi import viterbi


def test_viterbi_matches_slide_example() -> None:
    slide_model = DiscreteHMM(
        pi=np.array([0.8, 0.2]),
        transition=np.array([[0.7, 0.3], [0.4, 0.6]]),
        emission=np.array([[0.2, 0.4, 0.4], [0.5, 0.4, 0.1]]),
        symbols=("1", "2", "3"),
    )

    result = viterbi(slide_model, ("3", "1", "3"))

    assert result.path == (0, 0, 0)
    assert all(type(state) is int for state in result.path)
    assert np.isclose(np.exp(result.log_probability), 0.012544)


def test_viterbi_matches_enumeration_of_all_hidden_paths() -> None:
    model = DiscreteHMM(
        pi=np.array([0.6, 0.4]),
        transition=np.array([[0.75, 0.25], [0.35, 0.65]]),
        emission=np.array([[0.8, 0.2], [0.3, 0.7]]),
        symbols=("A", "B"),
    )
    observations = ("A", "B", "B", "A")
    encoded = model.encode(observations)
    path_probabilities: list[tuple[tuple[int, ...], float]] = []
    for path in product(range(model.n_states), repeat=len(observations)):
        joint_probability = model.pi[path[0]] * model.emission[path[0], encoded[0]]
        for time in range(1, len(observations)):
            joint_probability *= (
                model.transition[path[time - 1], path[time]]
                * model.emission[path[time], encoded[time]]
            )
        path_probabilities.append((path, float(joint_probability)))
    expected_path, expected_probability = max(
        path_probabilities, key=lambda path_probability: path_probability[1]
    )

    result = viterbi(model, observations)

    assert result.path == expected_path
    assert np.isclose(np.exp(result.log_probability), expected_probability)


def test_viterbi_rejects_empty_observations() -> None:
    model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[1.0]]),
        symbols=("A",),
    )

    with pytest.raises(ValueError, match="observations must not be empty"):
        viterbi(model, ())


def test_viterbi_rejects_unknown_observation_symbol() -> None:
    model = DiscreteHMM(
        pi=np.array([0.5, 0.5]),
        transition=np.array([[0.5, 0.5], [0.5, 0.5]]),
        emission=np.array([[0.5, 0.5], [0.5, 0.5]]),
        symbols=("A", "C"),
    )

    with pytest.raises(ValueError, match="unknown observation symbol: G"):
        viterbi(model, ("A", "G"))

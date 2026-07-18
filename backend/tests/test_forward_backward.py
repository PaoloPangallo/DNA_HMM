from itertools import product

import numpy as np
import pytest

from genomehmm.hmm.forward_backward import forward_backward
from genomehmm.hmm.model import DiscreteHMM


def test_forward_backward_matches_slide_example() -> None:
    slide_model = DiscreteHMM(
        pi=np.array([0.8, 0.2]),
        transition=np.array([[0.7, 0.3], [0.4, 0.6]]),
        emission=np.array([[0.2, 0.4, 0.4], [0.5, 0.4, 0.1]]),
        symbols=("1", "2", "3"),
    )

    result = forward_backward(slide_model, ("3", "1", "3"))

    assert np.isclose(np.exp(result.log_likelihood), 0.026264)
    assert np.allclose(
        result.gamma,
        np.array([[0.9308, 0.0692], [0.5477, 0.4523], [0.8236, 0.1764]]),
        atol=1e-4,
    )
    assert result.xi is not None and result.xi.shape == (2, 2, 2)


def test_forward_likelihood_matches_enumeration_of_all_hidden_paths() -> None:
    model = DiscreteHMM(
        pi=np.array([0.6, 0.4]),
        transition=np.array([[0.75, 0.25], [0.35, 0.65]]),
        emission=np.array([[0.8, 0.2], [0.3, 0.7]]),
        symbols=("A", "B"),
    )
    observations = ("A", "B", "A")
    encoded = model.encode(observations)
    total_probability = 0.0
    for path in product(range(model.n_states), repeat=len(observations)):
        joint_probability = model.pi[path[0]] * model.emission[path[0], encoded[0]]
        for time in range(1, len(observations)):
            joint_probability *= (
                model.transition[path[time - 1], path[time]]
                * model.emission[path[time], encoded[time]]
            )
        total_probability += joint_probability

    result = forward_backward(model, observations)

    assert np.isclose(np.exp(result.log_likelihood), total_probability)


def test_forward_backward_can_skip_xi() -> None:
    model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[1.0]]),
        symbols=("A",),
    )

    result = forward_backward(model, ("A",), include_xi=False)

    assert result.xi is None


def test_forward_backward_rejects_empty_observations() -> None:
    model = DiscreteHMM(
        pi=np.array([1.0]),
        transition=np.array([[1.0]]),
        emission=np.array([[1.0]]),
        symbols=("A",),
    )

    with pytest.raises(ValueError, match="observations must not be empty"):
        forward_backward(model, ())

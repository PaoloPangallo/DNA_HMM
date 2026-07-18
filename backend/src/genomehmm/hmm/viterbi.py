"""Log-space Viterbi decoding for discrete hidden Markov models."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from genomehmm.hmm.model import DiscreteHMM


@dataclass(frozen=True, slots=True)
class ViterbiResult:
    """The most probable hidden path and its joint log-probability."""

    path: tuple[int, ...]
    log_probability: float


def viterbi(model: DiscreteHMM, observations: Sequence[str]) -> ViterbiResult:
    """Decode the globally most probable hidden-state path in log-space."""
    encoded = model.encode(observations)
    if encoded.size == 0:
        raise ValueError("observations must not be empty")

    log_pi, log_transition, log_emission = model.log_parameters()
    sequence_length = len(encoded)
    log_delta = np.empty((sequence_length, model.n_states), dtype=np.float64)
    backpointers = np.empty((sequence_length, model.n_states), dtype=np.int64)

    log_delta[0] = log_pi + log_emission[:, encoded[0]]
    backpointers[0] = 0
    state_indices = np.arange(model.n_states)
    for time in range(1, sequence_length):
        predecessor_scores = (
            log_delta[time - 1, :, np.newaxis] + log_transition
        )
        backpointers[time] = np.argmax(predecessor_scores, axis=0)
        log_delta[time] = (
            predecessor_scores[backpointers[time], state_indices]
            + log_emission[:, encoded[time]]
        )

    final_state = int(np.argmax(log_delta[-1]))
    path = [final_state]
    for time in range(sequence_length - 1, 0, -1):
        path.append(int(backpointers[time, path[-1]]))
    path.reverse()

    return ViterbiResult(
        path=tuple(path),
        log_probability=float(log_delta[-1, final_state]),
    )

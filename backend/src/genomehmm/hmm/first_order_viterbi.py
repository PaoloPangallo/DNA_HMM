"""Log-space Viterbi decoding for first-order discrete hidden Markov models."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from genomehmm.hmm.first_order_model import FirstOrderHMM


@dataclass(frozen=True, slots=True)
class FirstOrderViterbiResult:
    """The most probable hidden path and its joint log-probability under a first-order HMM."""

    path: tuple[int, ...]
    log_probability: float


def first_order_viterbi(model: FirstOrderHMM, observations: Sequence[str]) -> FirstOrderViterbiResult:
    """Decode the globally most probable hidden-state path in log-space for a first-order HMM."""
    encoded = model.encode(observations)
    sequence_length = len(encoded)
    if sequence_length == 0:
        raise ValueError("observations must not be empty")

    log_pi, log_transition, log_emission = model.log_parameters()
    log_delta = np.empty((sequence_length, model.n_states), dtype=np.float64)
    backpointers = np.empty((sequence_length, model.n_states), dtype=np.int64)

    # For the first observation (time=0), assume uniform emission probability (0.25) across all states
    # since there is no preceding symbol.
    log_delta[0] = log_pi + np.log(0.25)
    backpointers[0] = 0
    state_indices = np.arange(model.n_states)

    for time in range(1, sequence_length):
        prev_symbol = encoded[time - 1]
        curr_symbol = encoded[time]
        
        # predecessor_scores has shape (n_states_prev, n_states_curr)
        predecessor_scores = (
            log_delta[time - 1, :, np.newaxis] + log_transition
        )
        backpointers[time] = np.argmax(predecessor_scores, axis=0)
        log_delta[time] = (
            predecessor_scores[backpointers[time], state_indices]
            + log_emission[:, prev_symbol, curr_symbol]
        )

    final_state = int(np.argmax(log_delta[-1]))
    path = [final_state]
    for time in range(sequence_length - 1, 0, -1):
        path.append(int(backpointers[time, path[-1]]))
    path.reverse()

    return FirstOrderViterbiResult(
        path=tuple(path),
        log_probability=float(log_delta[-1, final_state]),
    )

"""Log-space Forward-Backward inference for first-order discrete hidden Markov models."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from genomehmm.hmm.first_order_model import FirstOrderHMM, FloatArray, IntArray
from genomehmm.hmm.numerics import logsumexp


@dataclass(frozen=True, slots=True)
class FirstOrderForwardBackwardResult:
    """Likelihood and posterior quantities computed by Forward-Backward for a first-order HMM."""

    log_likelihood: float
    log_alpha: FloatArray
    log_beta: FloatArray
    gamma: FloatArray
    xi: FloatArray | None


def first_order_forward_backward(
    model: FirstOrderHMM,
    observations: Sequence[str] | IntArray,
    include_xi: bool = True,
) -> FirstOrderForwardBackwardResult:
    """Run Forward-Backward inference in log-space for a first-order HMM."""
    if isinstance(observations, np.ndarray) and observations.dtype == np.int64:
        encoded = observations
    else:
        encoded = model.encode(observations)
    sequence_length = encoded.size
    if sequence_length == 0:
        raise ValueError("observations must not be empty")

    log_pi, log_transition, log_emission = model.log_parameters()
    log_alpha = np.empty((sequence_length, model.n_states), dtype=np.float64)
    log_beta = np.empty_like(log_alpha)

    # For the first observation (time=0), assume uniform emission probability (0.25)
    log_alpha[0] = log_pi + np.log(0.25)

    for time in range(1, sequence_length):
        prev = encoded[time - 1]
        curr = encoded[time]
        log_alpha[time] = log_emission[:, prev, curr] + logsumexp(
            log_alpha[time - 1, :, np.newaxis] + log_transition,
            axis=0,
        )

    log_beta[-1] = 0.0
    for time in range(sequence_length - 2, -1, -1):
        prev = encoded[time]
        curr = encoded[time + 1]
        log_beta[time] = logsumexp(
            log_transition
            + log_emission[:, prev, curr][np.newaxis, :]
            + log_beta[time + 1, np.newaxis, :],
            axis=1,
        )

    log_likelihood = float(logsumexp(log_alpha[-1]))
    gamma = np.exp(log_alpha + log_beta - log_likelihood)

    xi: FloatArray | None = None
    if include_xi:
        log_emission_t = log_emission[:, encoded[:-1], encoded[1:]]  # shape: (n_states, T-1)
        log_xi = (
            log_alpha[:-1, :, np.newaxis]
            + log_transition[np.newaxis, :, :]
            + log_emission_t.T[:, np.newaxis, :]
            + log_beta[1:, np.newaxis, :]
            - log_likelihood
        )
        xi = np.exp(log_xi)

    return FirstOrderForwardBackwardResult(
        log_likelihood=log_likelihood,
        log_alpha=log_alpha,
        log_beta=log_beta,
        gamma=gamma,
        xi=xi,
    )

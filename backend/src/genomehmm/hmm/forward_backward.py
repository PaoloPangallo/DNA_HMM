"""Log-space Forward-Backward inference for discrete hidden Markov models."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from genomehmm.hmm.model import DiscreteHMM, FloatArray, IntArray
from genomehmm.hmm.numerics import logsumexp


@dataclass(frozen=True, slots=True)
class ForwardBackwardResult:
    """Likelihood and posterior quantities computed by Forward-Backward."""

    log_likelihood: float
    log_alpha: FloatArray
    log_beta: FloatArray
    gamma: FloatArray
    xi: FloatArray | None


def forward_backward(
    model: DiscreteHMM,
    observations: Sequence[str] | IntArray,
    include_xi: bool = True,
) -> ForwardBackwardResult:
    """Run Forward-Backward inference in log-space for one observation sequence."""
    if isinstance(observations, np.ndarray) and observations.dtype == np.int64:
        encoded = observations
    else:
        encoded = model.encode(observations)
    if encoded.size == 0:
        raise ValueError("observations must not be empty")

    log_pi, log_transition, log_emission = model.log_parameters()
    sequence_length = encoded.size
    log_alpha = np.empty((sequence_length, model.n_states), dtype=np.float64)
    log_beta = np.empty_like(log_alpha)

    log_alpha[0] = log_pi + log_emission[:, encoded[0]]
    if model.n_states == 2:
        for time in range(1, sequence_length):
            val = log_alpha[time - 1, :, np.newaxis] + log_transition
            a0, b0 = val[0, 0], val[1, 0]
            if a0 == b0:
                logsum0 = a0 + 0.6931471805599453
            else:
                logsum0 = np.maximum(a0, b0) + np.log1p(np.exp(-np.abs(a0 - b0)))
            a1, b1 = val[0, 1], val[1, 1]
            if a1 == b1:
                logsum1 = a1 + 0.6931471805599453
            else:
                logsum1 = np.maximum(a1, b1) + np.log1p(np.exp(-np.abs(a1 - b1)))
            log_alpha[time] = log_emission[:, encoded[time]] + np.array([logsum0, logsum1])
    else:
        for time in range(1, sequence_length):
            log_alpha[time] = log_emission[:, encoded[time]] + logsumexp(
                log_alpha[time - 1, :, np.newaxis] + log_transition,
                axis=0,
            )

    log_beta[-1] = 0.0
    if model.n_states == 2:
        for time in range(sequence_length - 2, -1, -1):
            val = (
                log_transition
                + log_emission[:, encoded[time + 1]][np.newaxis, :]
                + log_beta[time + 1, np.newaxis, :]
            )
            a0, b0 = val[0, 0], val[0, 1]
            if a0 == b0:
                logsum0 = a0 + 0.6931471805599453
            else:
                logsum0 = np.maximum(a0, b0) + np.log1p(np.exp(-np.abs(a0 - b0)))
            a1, b1 = val[1, 0], val[1, 1]
            if a1 == b1:
                logsum1 = a1 + 0.6931471805599453
            else:
                logsum1 = np.maximum(a1, b1) + np.log1p(np.exp(-np.abs(a1 - b1)))
            log_beta[time] = np.array([logsum0, logsum1])
    else:
        for time in range(sequence_length - 2, -1, -1):
            log_beta[time] = logsumexp(
                log_transition
                + log_emission[:, encoded[time + 1]][np.newaxis, :]
                + log_beta[time + 1, np.newaxis, :],
                axis=1,
            )

    if model.n_states == 2:
        a, b = log_alpha[-1, 0], log_alpha[-1, 1]
        if a == b:
            log_likelihood = float(a + 0.6931471805599453)
        else:
            log_likelihood = float(np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))))
    else:
        log_likelihood = float(logsumexp(log_alpha[-1]))

    gamma = np.exp(log_alpha + log_beta - log_likelihood)

    xi: FloatArray | None = None
    if include_xi:
        log_xi = (
            log_alpha[:-1, :, np.newaxis]
            + log_transition[np.newaxis, :, :]
            + log_emission[:, encoded[1:]].T[:, np.newaxis, :]
            + log_beta[1:, np.newaxis, :]
            - log_likelihood
        )
        xi = np.exp(log_xi)

    return ForwardBackwardResult(
        log_likelihood=log_likelihood,
        log_alpha=log_alpha,
        log_beta=log_beta,
        gamma=gamma,
        xi=xi,
    )

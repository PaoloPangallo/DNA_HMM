"""Validated representation of a first-order (dinucleotide) hidden Markov model."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class FirstOrderHMM:
    """A first-order HMM where emission probabilities depend on state and the previous symbol."""

    pi: FloatArray
    transition: FloatArray
    emission: FloatArray  # Shape: (n_states, n_symbols_prev, n_symbols_curr)
    symbols: tuple[str, ...]
    _symbol_to_index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pi = np.array(self.pi, dtype=np.float64, copy=True)
        transition = np.array(self.transition, dtype=np.float64, copy=True)
        emission = np.array(self.emission, dtype=np.float64, copy=True)
        symbols = tuple(self.symbols)
        n_symbols = len(symbols)

        if pi.ndim != 1:
            raise ValueError("pi must be one-dimensional")
        if transition.ndim != 2:
            raise ValueError("transition must be two-dimensional")
        n_states = pi.shape[0]
        if transition.shape != (n_states, n_states):
            raise ValueError(f"transition shape must be ({n_states}, {n_states})")
        if emission.ndim != 3:
            raise ValueError("emission must be three-dimensional (n_states, n_symbols_prev, n_symbols_curr)")
        if emission.shape[0] != n_states:
            raise ValueError("emission shape[0] must match n_states")
        if emission.shape[1] != n_symbols or emission.shape[2] != n_symbols:
            raise ValueError(f"emission dimensions 1 and 2 must match number of symbols ({n_symbols}, {n_symbols})")
        if len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be unique")

        for name, array in (
            ("pi", pi),
            ("transition", transition),
            ("emission", emission),
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} probabilities must be finite")
            if np.any(array < 0.0):
                raise ValueError(f"{name} probabilities must be non-negative")

        if not np.isclose(np.sum(pi), 1.0, atol=1e-9, rtol=0.0):
            raise ValueError("pi must sum to 1")
        if not np.allclose(
            np.sum(transition, axis=1), 1.0, atol=1e-9, rtol=0.0
        ):
            raise ValueError("transition rows must sum to 1")
        
        # Verify that for each state, for each previous symbol, the emissions sum to 1
        # emission shape: (n_states, n_symbols_prev, n_symbols_curr)
        # Summing over axis=2 (n_symbols_curr) should yield all 1.0s
        if not np.allclose(np.sum(emission, axis=2), 1.0, atol=1e-9, rtol=0.0):
            raise ValueError("emission rows (axis=2) must sum to 1 for all states and previous symbols")

        pi.setflags(write=False)
        transition.setflags(write=False)
        emission.setflags(write=False)
        object.__setattr__(self, "pi", pi)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "emission", emission)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(
            self, "_symbol_to_index", {symbol: index for index, symbol in enumerate(symbols)}
        )

    @property
    def n_states(self) -> int:
        """Return the number of hidden states."""
        return self.pi.shape[0]

    def encode(self, observations: Sequence[str]) -> IntArray:
        """Encode observation symbols as emission indices."""
        encoded: list[int] = []
        for symbol in observations:
            try:
                encoded.append(self._symbol_to_index[symbol])
            except KeyError:
                raise ValueError(f"unknown observation symbol: {symbol}") from None
        return np.asarray(encoded, dtype=np.int64)

    def log_parameters(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return initial, transition, and emission probabilities in log-space."""
        with np.errstate(divide="ignore"):
            return np.log(self.pi), np.log(self.transition), np.log(self.emission)

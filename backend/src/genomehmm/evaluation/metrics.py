"""Base-level interval conversion and binary evaluation metrics."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Interval:
    """A half-open interval in segment-local coordinates."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Base-level confusion counts and derived binary metrics."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float


class _IntervalLike(Protocol):
    @property
    def start(self) -> int:
        ...

    @property
    def end(self) -> int:
        ...


def path_to_intervals(
    path: Sequence[int], positive_state: int
) -> tuple[Interval, ...]:
    """Convert contiguous positive-state runs to half-open local intervals."""
    intervals: list[Interval] = []
    run_start: int | None = None
    for position, state in enumerate(path):
        if state == positive_state and run_start is None:
            run_start = position
        elif state != positive_state and run_start is not None:
            intervals.append(Interval(run_start, position))
            run_start = None
    if run_start is not None:
        intervals.append(Interval(run_start, len(path)))
    return tuple(intervals)


def evaluate_intervals(
    sequence_length: int,
    predicted_intervals: Iterable[_IntervalLike],
    reference_intervals: Iterable[_IntervalLike],
) -> BinaryMetrics:
    """Evaluate predicted intervals against references at single-base resolution."""
    if sequence_length < 0:
        raise ValueError("sequence_length must not be negative")
    predicted = _interval_mask(sequence_length, predicted_intervals)
    reference = _interval_mask(sequence_length, reference_intervals)

    tp = sum(prediction and truth for prediction, truth in zip(predicted, reference))
    fp = sum(prediction and not truth for prediction, truth in zip(predicted, reference))
    tn = sum(not prediction and not truth for prediction, truth in zip(predicted, reference))
    fn = sum(not prediction and truth for prediction, truth in zip(predicted, reference))

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
    return BinaryMetrics(tp, fp, tn, fn, precision, recall, f1)


def _interval_mask(
    sequence_length: int, intervals: Iterable[_IntervalLike]
) -> list[bool]:
    mask = [False] * sequence_length
    for interval in intervals:
        if interval.start < 0 or interval.start >= interval.end or interval.end > sequence_length:
            raise ValueError(
                f"interval [{interval.start}, {interval.end}) is outside valid half-open bounds"
            )
        mask[interval.start : interval.end] = [True] * (interval.end - interval.start)
    return mask


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0

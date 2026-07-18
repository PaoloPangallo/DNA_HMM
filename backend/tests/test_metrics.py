import pytest

from genomehmm.data.repository import ReferenceInterval
from genomehmm.evaluation.metrics import (
    Interval,
    evaluate_intervals,
    path_to_intervals,
)


def test_path_to_intervals_uses_half_open_run_boundaries() -> None:
    assert path_to_intervals((1, 1, 0, 1), positive_state=1) == (
        Interval(0, 2),
        Interval(3, 4),
    )


def test_path_to_intervals_handles_no_positive_and_all_positive_paths() -> None:
    assert path_to_intervals((0, 0, 0), positive_state=1) == ()
    assert path_to_intervals((1, 1, 1), positive_state=1) == (Interval(0, 3),)


def test_evaluate_intervals_computes_base_level_confusion_and_f1() -> None:
    metrics = evaluate_intervals(
        4,
        (Interval(0, 2),),
        (ReferenceInterval(1, 3),),
    )

    assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (1, 1, 1, 1)
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_evaluate_intervals_defines_zero_denominator_metrics_as_zero() -> None:
    metrics = evaluate_intervals(4, (), ())

    assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (0, 0, 4, 0)
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0


def test_evaluate_intervals_treats_overlapping_and_adjacent_intervals_as_a_union() -> None:
    metrics = evaluate_intervals(
        6,
        (Interval(0, 2), Interval(2, 4), Interval(3, 6)),
        (Interval(0, 6),),
    )

    assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (6, 0, 0, 0)
    assert (metrics.precision, metrics.recall, metrics.f1) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "interval",
    [Interval(-1, 1), Interval(1, 1), Interval(2, 1), Interval(0, 5)],
)
def test_evaluate_intervals_rejects_invalid_half_open_bounds(interval: Interval) -> None:
    with pytest.raises(ValueError, match="half-open"):
        evaluate_intervals(4, (interval,), ())


def test_evaluate_intervals_rejects_negative_sequence_length() -> None:
    with pytest.raises(ValueError, match="sequence_length"):
        evaluate_intervals(-1, (), ())

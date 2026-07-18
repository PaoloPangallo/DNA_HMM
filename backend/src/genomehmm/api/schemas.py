"""Strict response contracts for the GenomeHMM API."""

from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from genomehmm.data.repository import Split
from genomehmm.hmm.model import DiscreteHMM


class StrictResponseModel(BaseModel):
    """Base class for immutable, strictly validated API responses."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class HealthResponse(StrictResponseModel):
    """Service health response."""

    status: Literal["ok"]


class SegmentMetadata(StrictResponseModel):
    """Metadata common to segment summaries and details."""

    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    chrom: str = Field(min_length=1, max_length=32)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    split: Split
    length: int = Field(gt=0)
    gc_fraction: float = Field(ge=0.0, le=1.0)


class SegmentSummary(SegmentMetadata):
    """Dataset list item with a bounded sequence preview."""

    sequence_preview: str = Field(min_length=80, max_length=80, pattern=r"^[ACGT]+$")


class SegmentDetail(SegmentMetadata):
    """One segment with its complete observation sequence."""

    sequence: str = Field(min_length=5_000, max_length=5_000, pattern=r"^[ACGT]+$")


class ErrorResponse(StrictResponseModel):
    """Simple API error body."""

    detail: str = Field(min_length=1)


class HMMParameters(StrictResponseModel):
    """A two-state DNA HMM represented entirely by JSON-compatible lists."""

    pi: list[float] = Field(min_length=2, max_length=2)
    transition: list[list[float]] = Field(min_length=2, max_length=2)
    emission: list[list[float]] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def validate_distributions(self) -> Self:
        """Delegate probability and shape validation without normalizing input."""
        self.to_hmm()
        return self

    def to_hmm(self) -> DiscreteHMM:
        """Construct the numerical model used by inference and validation."""
        return DiscreteHMM(
            pi=np.asarray(self.pi, dtype=np.float64),
            transition=np.asarray(self.transition, dtype=np.float64),
            emission=np.asarray(self.emission, dtype=np.float64),
            symbols=("A", "C", "G", "T"),
        )

    @classmethod
    def from_hmm(cls, model: DiscreteHMM) -> Self:
        """Serialize NumPy-backed parameters as native Python floats."""
        return cls(
            pi=[float(value) for value in model.pi],
            transition=[
                [float(value) for value in row] for row in model.transition
            ],
            emission=[[float(value) for value in row] for row in model.emission],
        )


class TrainRequest(StrictResponseModel):
    """Bounded, deterministic unsupervised training controls."""

    segment_ids: list[
        Annotated[
            str,
            Field(
                min_length=1,
                max_length=64,
                pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
            ),
        ]
    ] = Field(default_factory=list)
    max_iterations: int = Field(default=50, ge=1, le=200)
    tolerance: float = Field(default=1e-6, ge=1e-9, le=1e-2)
    restarts: int = Field(default=3, ge=1, le=5)
    seed: int = Field(default=42, ge=0)


class TrainingRunSummary(StrictResponseModel):
    """Compact outcome for one deterministic restart."""

    run: int = Field(ge=0)
    final_log_likelihood: float
    converged: bool
    iterations: int = Field(ge=1, le=200)


class TrainResponse(StrictResponseModel):
    """Best training run, learned model, and restart diagnostics."""

    initial_parameters: HMMParameters
    parameters: HMMParameters
    history: list[float] = Field(min_length=2)
    runs: list[TrainingRunSummary] = Field(min_length=1, max_length=5)
    converged: bool
    iterations: int = Field(ge=1, le=200)
    gc_rich_state: int = Field(ge=0, le=1)
    warnings: list[str]


class AnalyzeRequest(StrictResponseModel):
    """A stateless analysis request carrying the complete learned model."""

    segment_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )
    parameters: HMMParameters


class IntervalResponse(StrictResponseModel):
    """A segment-local half-open interval."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)


class MetricsResponse(StrictResponseModel):
    """Base-level confusion counts and derived binary metrics."""

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)


class AnalyzeResponse(StrictResponseModel):
    """Likelihood, decoding, regions, and optional reference evaluation."""

    sequence: str = Field(min_length=1, max_length=5_000, pattern=r"^[ACGT]+$")
    log_likelihood: float
    mean_log_likelihood: float
    posterior_gc_rich: list[float] = Field(min_length=1, max_length=5_000)
    viterbi_path: list[int] = Field(min_length=1, max_length=5_000)
    viterbi_log_probability: float
    viterbi_intervals: list[IntervalResponse]
    reference_intervals: list[IntervalResponse]
    metrics: MetricsResponse | None
    gc_rich_state: int = Field(ge=0, le=1)

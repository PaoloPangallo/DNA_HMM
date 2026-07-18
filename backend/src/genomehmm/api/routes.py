"""Stateless HTTP routes for genomic dataset and HMM exploration."""

import logging
import threading
import uuid
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Path, status

from genomehmm.api.dependencies import get_repository
from genomehmm.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ErrorResponse,
    HealthResponse,
    HMMParameters,
    IntervalResponse,
    MetricsResponse,
    SegmentDetail,
    SegmentSummary,
    TrainingRunSummary,
    TrainRequest,
    TrainResponse,
)
from genomehmm.data import DatasetRepository, Segment
from genomehmm.evaluation import evaluate_intervals, path_to_intervals
from genomehmm.hmm.baum_welch import (
    ProgressReporter,
    TrainingConfig,
    label_gc_rich_state,
    train_with_restarts,
)

logger = logging.getLogger("genomehmm.api")
from genomehmm.hmm.forward_backward import forward_backward
from genomehmm.hmm.viterbi import viterbi

_TASKS: dict[str, dict] = {}
_TASKS_LOCK = threading.Lock()

router = APIRouter(prefix="/api")
SegmentId = Annotated[
    str,
    Path(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    ),
]


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report whether the stateless API process is available."""
    return HealthResponse(status="ok")


@router.get("/dataset/segments", response_model=list[SegmentSummary])
def list_segments(
    repository: Annotated[DatasetRepository, Depends(get_repository)],
) -> list[SegmentSummary]:
    """List metadata and bounded previews for every dataset segment."""
    return [_summary(segment) for segment in repository.list_segments()]


@router.get(
    "/dataset/segments/{segment_id}",
    response_model=SegmentDetail,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
)
def get_segment(
    segment_id: SegmentId,
    repository: Annotated[DatasetRepository, Depends(get_repository)],
) -> SegmentDetail:
    """Return the complete sequence for one dataset segment."""
    try:
        segment = repository.get_segment(segment_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="segment not found",
        ) from None
    return _detail(segment)


MAX_TRAINING_BASES = 500_000


@router.post(
    "/models/train",
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    },
)
def start_training(
    request: TrainRequest,
    repository: Annotated[DatasetRepository, Depends(get_repository)],
) -> dict:
    """Start asynchronous model training and return a task ID for polling."""
    logger.info("Received request to start HMM training. Configuration: max_iterations=%d, restarts=%d, seed=%d", request.max_iterations, request.restarts, request.seed)
    segments = _training_segments(request.segment_ids, repository)
    total_bases = sum(segment.length for segment in segments)
    if total_bases > MAX_TRAINING_BASES:
        logger.warning("Rejected training request: total bases %d exceeds maximum limit of %d", total_bases, MAX_TRAINING_BASES)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="maximum total training bases is 500000",
        )

    config = TrainingConfig(
        max_iterations=request.max_iterations,
        tolerance=request.tolerance,
        restarts=request.restarts,
        seed=request.seed,
    )

    task_id = str(uuid.uuid4())
    logger.info("Initializing task %s with status 'pending' using %d sequences (%d total bases)", task_id, len(segments), total_bases)
    with _TASKS_LOCK:
        _TASKS[task_id] = {
            "status": "pending",
            "progress": None,
            "result": None,
            "error": None,
        }

    def _run(
        tid: str,
        seqs: tuple[str, ...],
        cfg: TrainingConfig,
    ) -> None:
        logger.info("[%s] Thread started for training task", tid)
        def _report(*, restart: int, total_restarts: int, iteration: int, total_iterations: int) -> None:
            logger.info("[%s] Progress: Restart %d/%d, Iteration %d/%d", tid, restart + 1, total_restarts, iteration + 1, total_iterations)
            with _TASKS_LOCK:
                if tid in _TASKS:
                    _TASKS[tid]["status"] = "running"
                    _TASKS[tid]["progress"] = {
                        "restart": restart,
                        "total_restarts": total_restarts,
                        "iteration": iteration,
                        "total_iterations": total_iterations,
                    }

        try:
            with _TASKS_LOCK:
                if tid in _TASKS:
                    _TASKS[tid]["status"] = "running"
            result = train_with_restarts(
                list(seqs),
                ("A", "C", "G", "T"),
                cfg,
                progress_reporter=_report,
            )
            best_run = result.runs[result.best_index]
            iterations = len(best_run.history) - 1
            payload = TrainResponse(
                initial_parameters=HMMParameters.from_hmm(best_run.initial_model),
                parameters=HMMParameters.from_hmm(best_run.model),
                history=[float(value) for value in best_run.history],
                runs=[
                    TrainingRunSummary(
                        run=index,
                        final_log_likelihood=float(run.history[-1]),
                        converged=run.converged,
                        iterations=len(run.history) - 1,
                    )
                    for index, run in enumerate(result.runs)
                ],
                converged=best_run.converged,
                iterations=iterations,
                gc_rich_state=label_gc_rich_state(best_run.model),
                warnings=[] if best_run.converged else ["maximum iterations reached"],
            )
            logger.info("[%s] Training task completed successfully after %d iterations", tid, iterations)
            with _TASKS_LOCK:
                if tid in _TASKS:
                    _TASKS[tid]["status"] = "completed"
                    _TASKS[tid]["result"] = payload.model_dump()
        except FloatingPointError as exc:
            logger.error("[%s] FloatingPointError during training: %s", tid, str(exc))
            with _TASKS_LOCK:
                if tid in _TASKS:
                    _TASKS[tid]["status"] = "error"
                    _TASKS[tid]["error"] = "training failed numerical validation"
        except Exception as exc:
            logger.error("[%s] Exception during training: %s", tid, str(exc), exc_info=True)
            with _TASKS_LOCK:
                if tid in _TASKS:
                    _TASKS[tid]["status"] = "error"
                    _TASKS[tid]["error"] = str(exc)

    sequences = tuple(segment.sequence for segment in segments)
    thread = threading.Thread(target=_run, args=(task_id, sequences, config), daemon=True)
    thread.start()
    logger.info("Training thread started for task %s", task_id)

    return {"task_id": task_id}


@router.get(
    "/models/train/{task_id}",
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
    },
)
def get_training_status(task_id: str) -> dict:
    """Poll for the status of an asynchronous training task."""
    with _TASKS_LOCK:
        task = _TASKS.get(task_id)
    if task is None:
        logger.warning("Status poll failed: Task ID %s not found", task_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="task not found",
        )
    response: dict = {"status": task["status"], "progress": task["progress"]}
    if task["status"] == "completed":
        response["result"] = task["result"]
    elif task["status"] == "error":
        response["error"] = task["error"]
    return response


@router.post(
    "/models/analyze",
    response_model=AnalyzeResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    },
)
def analyze_model(
    request: AnalyzeRequest,
    repository: Annotated[DatasetRepository, Depends(get_repository)],
) -> AnalyzeResponse:
    """Analyze one held-out segment using only request-carried parameters."""
    try:
        segment = repository.get_segment(request.segment_id)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="segment not found",
        ) from None
    if segment.split == "train":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="analysis accepts validation or test segments only",
        )
    if segment.length > 5_000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="analysis supports at most 5000 bases",
        )

    model = request.parameters.to_hmm()
    gc_rich_state = label_gc_rich_state(model)
    with np.errstate(invalid="ignore"):
        posterior = forward_backward(model, segment.sequence, include_xi=False)
        decoding = viterbi(model, segment.sequence)
    if (
        not np.isfinite(posterior.log_likelihood)
        or not np.isfinite(decoding.log_probability)
        or not np.all(np.isfinite(posterior.gamma))
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="sequence is impossible under model",
        )
    predicted = path_to_intervals(decoding.path, gc_rich_state)
    references = repository.reference_intervals(segment.id)
    metrics = evaluate_intervals(segment.length, predicted, references)

    return AnalyzeResponse(
        sequence=segment.sequence,
        log_likelihood=float(posterior.log_likelihood),
        mean_log_likelihood=float(posterior.log_likelihood / segment.length),
        posterior_gc_rich=[
            float(value) for value in posterior.gamma[:, gc_rich_state]
        ],
        viterbi_path=[int(state) for state in decoding.path],
        viterbi_log_probability=float(decoding.log_probability),
        viterbi_intervals=[
            IntervalResponse(start=interval.start, end=interval.end)
            for interval in predicted
        ],
        reference_intervals=[
            IntervalResponse(start=interval.start, end=interval.end)
            for interval in references
        ],
        metrics=MetricsResponse(
            tp=int(metrics.tp),
            fp=int(metrics.fp),
            tn=int(metrics.tn),
            fn=int(metrics.fn),
            precision=float(metrics.precision),
            recall=float(metrics.recall),
            f1=float(metrics.f1),
        ),
        gc_rich_state=gc_rich_state,
    )


def _training_segments(
    segment_ids: list[str], repository: DatasetRepository
) -> tuple[Segment, ...]:
    if not segment_ids:
        segments = tuple(
            segment
            for segment in repository.list_segments()
            if segment.split == "train"
        )
    else:
        selected: list[Segment] = []
        for segment_id in segment_ids:
            try:
                segment = repository.get_segment(segment_id)
            except KeyError:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="training segment not found",
                ) from None
            if segment.split != "train":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="training accepts train segments only",
                )
            selected.append(segment)
        segments = tuple(selected)

    if not segments:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="training requires at least one train segment",
        )
    return segments


def _summary(segment: Segment) -> SegmentSummary:
    return SegmentSummary(
        id=segment.id,
        chrom=segment.chrom,
        start=segment.start,
        end=segment.end,
        split=segment.split,
        length=segment.length,
        gc_fraction=_gc_fraction(segment.sequence),
        sequence_preview=segment.sequence[:80],
    )


def _detail(segment: Segment) -> SegmentDetail:
    return SegmentDetail(
        id=segment.id,
        chrom=segment.chrom,
        start=segment.start,
        end=segment.end,
        split=segment.split,
        length=segment.length,
        gc_fraction=_gc_fraction(segment.sequence),
        sequence=segment.sequence,
    )


def _gc_fraction(sequence: str) -> float:
    return (sequence.count("G") + sequence.count("C")) / len(sequence)

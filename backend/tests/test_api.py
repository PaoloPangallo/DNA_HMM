from __future__ import annotations

import time
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from genomehmm.api import routes as api_routes
from genomehmm.api.dependencies import get_repository
from genomehmm.data import DatasetRepository, ReferenceInterval, Segment


def _start_and_wait(client: TestClient, request: dict, timeout: float = 120.0) -> dict:
    """POST to start async training, then poll GET until completion."""
    start = time.monotonic()
    post_resp = client.post("/api/models/train", json=request)
    assert post_resp.status_code == 200
    task_id = post_resp.json()["task_id"]
    while time.monotonic() - start < timeout:
        get_resp = client.get(f"/api/models/train/{task_id}")
        assert get_resp.status_code == 200
        payload = get_resp.json()
        if payload["status"] == "completed":
            return payload["result"]
        if payload["status"] == "error":
            raise AssertionError(f"training failed: {payload.get('error')}")
        time.sleep(0.5)
    raise AssertionError(f"training did not complete within {timeout}s")


def test_health_reports_ok(api_client: TestClient) -> None:
    response = api_client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_segment_list_returns_all_read_only_summaries(
    api_client: TestClient, repository: DatasetRepository
) -> None:
    expected = repository.list_segments()[0]

    response = api_client.get("/api/dataset/segments")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 120
    assert payload[0] == {
        "id": expected.id,
        "chrom": expected.chrom,
        "start": expected.start,
        "end": expected.end,
        "split": expected.split,
        "length": 5_000,
        "gc_fraction": (expected.sequence.count("G") + expected.sequence.count("C"))
        / expected.length,
        "sequence_preview": expected.sequence[:80],
    }
    assert all(len(summary["sequence_preview"]) == 80 for summary in payload)
    assert all("sequence" not in summary for summary in payload)


def test_segment_detail_returns_the_full_sequence(
    api_client: TestClient, repository: DatasetRepository
) -> None:
    expected = repository.get_segment("validation-a-0001")

    response = api_client.get(f"/api/dataset/segments/{expected.id}")

    assert response.status_code == 200
    assert response.json() == {
        "id": expected.id,
        "chrom": expected.chrom,
        "start": expected.start,
        "end": expected.end,
        "split": expected.split,
        "length": 5_000,
        "gc_fraction": (expected.sequence.count("G") + expected.sequence.count("C"))
        / expected.length,
        "sequence": expected.sequence,
    }
    assert len(response.json()["sequence"]) == 5_000


def test_unknown_segment_returns_not_found(api_client: TestClient) -> None:
    response = api_client.get("/api/dataset/segments/missing-segment")

    assert response.status_code == 404
    assert response.json() == {"detail": "segment not found"}


@pytest.mark.parametrize("segment_id", ["INVALID", "invalid!", "a" * 65])
def test_malformed_segment_id_is_rejected(
    api_client: TestClient, segment_id: str
) -> None:
    response = api_client.get(f"/api/dataset/segments/{segment_id}")

    assert response.status_code == 422


def test_cors_allows_only_the_vite_development_origin(
    api_client: TestClient,
) -> None:
    allowed = api_client.get(
        "/api/health", headers={"Origin": "http://localhost:5173"}
    )
    rejected = api_client.get(
        "/api/health", headers={"Origin": "http://localhost:3000"}
    )

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in rejected.headers


def test_cors_preflight_allows_model_post_requests(api_client: TestClient) -> None:
    response = api_client.options(
        "/api/models/train",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_training_returns_serialized_best_run_and_non_convergence_warning(
    api_client: TestClient,
) -> None:
    request = {
        "segment_ids": ["train-a-0001"],
        "max_iterations": 1,
        "tolerance": 1e-6,
        "restarts": 1,
        "seed": 23,
    }

    payload = _start_and_wait(api_client, request)
    assert set(payload) == {
        "initial_parameters",
        "parameters",
        "history",
        "runs",
        "converged",
        "iterations",
        "gc_rich_state",
        "warnings",
    }
    assert set(payload["parameters"]) == {"pi", "transition", "emission"}
    assert len(payload["parameters"]["pi"]) == 2
    assert [len(row) for row in payload["parameters"]["transition"]] == [2, 2]
    assert [len(row) for row in payload["parameters"]["emission"]] == [4, 4]
    assert payload["iterations"] == 1
    assert len(payload["history"]) == 2
    assert payload["runs"] == [
        {
            "run": 0,
            "final_log_likelihood": payload["history"][-1],
            "converged": False,
            "iterations": 1,
        }
    ]
    assert payload["converged"] is False
    assert payload["warnings"] == ["maximum iterations reached"]
    assert payload["gc_rich_state"] in (0, 1)
    gc_rich_state = payload["gc_rich_state"]
    background_state = 1 - gc_rich_state
    emissions = payload["parameters"]["emission"]
    assert emissions[gc_rich_state][1] + emissions[gc_rich_state][2] >= (
        emissions[background_state][1] + emissions[background_state][2]
    )


def test_training_is_deterministic_for_a_fixed_seed(api_client: TestClient) -> None:
    request = {
        "segment_ids": ["train-a-0001"],
        "max_iterations": 1,
        "restarts": 1,
        "seed": 7,
    }

    first = _start_and_wait(api_client, request)
    second = _start_and_wait(api_client, request)

    assert first == second


@pytest.mark.parametrize("segment_id", ["validation-a-0001", "test-a-0001"])
def test_training_rejects_non_training_segments(
    api_client: TestClient, segment_id: str
) -> None:
    response = api_client.post(
        "/api/models/train",
        json={"segment_ids": [segment_id], "max_iterations": 1, "restarts": 1},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "training accepts train segments only"}


def test_training_rejects_requests_over_the_total_base_limit(
    api_client: TestClient, repository: DatasetRepository
) -> None:
    train_ids = [
        segment.id for segment in repository.list_segments() if segment.split == "train"
    ]
    over_limit_ids = train_ids + train_ids[:21]

    response = api_client.post(
        "/api/models/train",
        json={"segment_ids": over_limit_ids, "max_iterations": 1, "restarts": 1},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "maximum total training bases is 500000"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_iterations", 0),
        ("max_iterations", 201),
        ("tolerance", 1e-10),
        ("tolerance", 0.02),
        ("restarts", 0),
        ("restarts", 6),
    ],
)
def test_training_rejects_configuration_outside_safe_limits(
    api_client: TestClient, field: str, value: int | float
) -> None:
    request: dict[str, object] = {
        "segment_ids": ["train-a-0001"],
        "max_iterations": 1,
        "restarts": 1,
    }
    request[field] = value

    response = api_client.post("/api/models/train", json=request)

    assert response.status_code == 422


VALID_PARAMETERS = {
    "pi": [0.8, 0.2],
    "transition": [[0.995, 0.005], [0.01, 0.99]],
    "emission": [[0.35, 0.15, 0.15, 0.35], [0.1, 0.4, 0.4, 0.1]],
}


def test_analysis_returns_likelihood_decoding_intervals_and_reference_metrics(
    api_client: TestClient, repository: DatasetRepository
) -> None:
    expected = repository.get_segment("validation-a-0001")
    expected_references = repository.reference_intervals(expected.id)

    response = api_client.post(
        "/api/models/analyze",
        json={"segment_id": expected.id, "parameters": VALID_PARAMETERS},
    )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "sequence",
        "log_likelihood",
        "mean_log_likelihood",
        "posterior_gc_rich",
        "viterbi_path",
        "viterbi_log_probability",
        "viterbi_intervals",
        "reference_intervals",
        "metrics",
        "gc_rich_state",
    }
    assert payload["sequence"] == expected.sequence
    assert payload["mean_log_likelihood"] == pytest.approx(
        payload["log_likelihood"] / 5_000
    )
    assert len(payload["posterior_gc_rich"]) == 5_000
    assert all(0.0 <= value <= 1.0 for value in payload["posterior_gc_rich"])
    assert len(payload["viterbi_path"]) == 5_000
    assert set(payload["viterbi_path"]) <= {0, 1}
    assert payload["gc_rich_state"] == 1
    assert payload["reference_intervals"] == [
        {"start": interval.start, "end": interval.end}
        for interval in expected_references
    ]
    assert sum(
        payload["metrics"][key] for key in ("tp", "fp", "tn", "fn")
    ) == 5_000
    assert all(
        0 <= interval["start"] < interval["end"] <= 5_000
        for interval in payload["viterbi_intervals"]
    )


def test_analysis_is_deterministic_and_carries_no_server_model_state(
    api_client: TestClient,
) -> None:
    request = {
        "segment_id": "test-a-0001",
        "parameters": VALID_PARAMETERS,
    }

    first = api_client.post("/api/models/analyze", json=request)
    second = api_client.post("/api/models/analyze", json=request)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


def test_analysis_rejects_training_segments(api_client: TestClient) -> None:
    response = api_client.post(
        "/api/models/analyze",
        json={"segment_id": "train-a-0001", "parameters": VALID_PARAMETERS},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "analysis accepts validation or test segments only"}


@pytest.mark.parametrize(
    "parameters",
    [
        {
            **VALID_PARAMETERS,
            "pi": [0.7, 0.2],
        },
        {
            **VALID_PARAMETERS,
            "transition": [[0.5, 0.4], [0.01, 0.99]],
        },
        {
            **VALID_PARAMETERS,
            "emission": [[0.4, 0.2, 0.2, -0.2], [0.1, 0.4, 0.4, 0.1]],
        },
        {
            **VALID_PARAMETERS,
            "emission": [[0.25, 0.25, 0.25], [0.1, 0.4, 0.4, 0.1]],
        },
    ],
)
def test_analysis_rejects_invalid_parameters_without_normalizing(
    api_client: TestClient, parameters: dict[str, object]
) -> None:
    response = api_client.post(
        "/api/models/analyze",
        json={"segment_id": "validation-a-0001", "parameters": parameters},
    )

    assert response.status_code == 422


def test_analysis_rejects_unknown_segments(api_client: TestClient) -> None:
    response = api_client.post(
        "/api/models/analyze",
        json={"segment_id": "missing-segment", "parameters": VALID_PARAMETERS},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "segment not found"}


def test_analysis_rejects_a_sequence_impossible_under_the_model(
    api_client: TestClient,
) -> None:
    impossible_parameters = {
        "pi": [0.5, 0.5],
        "transition": [[0.9, 0.1], [0.1, 0.9]],
        "emission": [[0.0, 0.5, 0.5, 0.0], [0.0, 0.5, 0.5, 0.0]],
    }

    response = api_client.post(
        "/api/models/analyze",
        json={
            "segment_id": "validation-a-0001",
            "parameters": impossible_parameters,
        },
    )

    assert response.status_code == 422, response.text
    assert response.json() == {"detail": "sequence is impossible under model"}
    assert "nan" not in response.text.lower()
    assert "inf" not in response.text.lower()


def test_analysis_rejects_future_segments_over_visualization_limit(
    api_client: TestClient,
) -> None:
    oversized = Segment(
        id="validation-future-0001",
        chrom="chr22",
        start=0,
        end=5_001,
        split="validation",
        sequence="A" * 5_001,
    )

    class OversizedRepository(DatasetRepository):
        def __init__(self) -> None:
            pass

        def get_segment(self, segment_id: str) -> Segment:
            if segment_id != oversized.id:
                raise KeyError(segment_id)
            return oversized

        def reference_intervals(
            self, segment_id: str
        ) -> tuple[ReferenceInterval, ...]:
            if segment_id != oversized.id:
                raise KeyError(segment_id)
            return ()

    replacement = OversizedRepository()
    application = cast(FastAPI, api_client.app)
    application.dependency_overrides[get_repository] = lambda: replacement
    try:
        response = api_client.post(
            "/api/models/analyze",
            json={"segment_id": oversized.id, "parameters": VALID_PARAMETERS},
        )
    finally:
        application.dependency_overrides.pop(get_repository)

    assert response.status_code == 422
    assert response.json() == {"detail": "analysis supports at most 5000 bases"}


def test_training_sanitizes_numerical_failures(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_numerically(*args: object, **kwargs: object) -> None:
        raise FloatingPointError("private matrix diagnostics")

    monkeypatch.setattr(api_routes, "train_with_restarts", fail_numerically)
    with TestClient(api_client.app, raise_server_exceptions=False) as client:
        post_resp = client.post(
            "/api/models/train",
            json={
                "segment_ids": ["train-a-0001"],
                "max_iterations": 1,
                "restarts": 1,
            },
        )
    assert post_resp.status_code == 200
    task_id = post_resp.json()["task_id"]
    get_resp = client.get(f"/api/models/train/{task_id}")
    assert get_resp.status_code == 200
    payload = get_resp.json()
    assert payload["status"] == "error"
    assert payload["error"] == "training failed numerical validation"
    assert "matrix" not in str(payload)


def test_training_never_reads_reference_labels(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid_reference_access(
        self: DatasetRepository, segment_id: str
    ) -> tuple[ReferenceInterval, ...]:
        raise AssertionError(f"training read labels for {segment_id}")

    monkeypatch.setattr(
        DatasetRepository,
        "reference_intervals",
        forbid_reference_access,
    )

    payload = _start_and_wait(
        api_client,
        {
            "segment_ids": ["train-a-0001"],
            "max_iterations": 1,
            "restarts": 1,
            "seed": 31,
        },
    )

    assert "parameters" in payload
    assert payload["iterations"] == 1

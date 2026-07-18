from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from genomehmm.data.repository import DatasetRepository, ReferenceInterval


DATA_DIR = Path(__file__).parents[2] / "data"


@pytest.fixture
def snapshot_dir() -> Iterator[Path]:
    root = Path(__file__).parent / ".tmp_dataset_repository"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _copy_snapshot(tmp_path: Path) -> Path:
    snapshot = tmp_path / "data"
    shutil.copytree(DATA_DIR, snapshot)
    return snapshot


def _edit_manifest(
    data_dir: Path, edit: Callable[[dict[str, Any]], None]
) -> None:
    path = data_dir / "manifest.json"
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="ascii"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="ascii")


def _replace_in_file(data_dir: Path, filename: str, old: str, new: str) -> None:
    path = data_dir / filename
    text = path.read_text(encoding="ascii")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="ascii", newline="\n")

    def update_hash(manifest: dict[str, Any]) -> None:
        manifest["files"][filename]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    _edit_manifest(data_dir, update_hash)


def test_repository_loads_immutable_snapshot_and_isolates_training_sequences() -> None:
    repository = DatasetRepository(DATA_DIR)

    segments = repository.list_segments()
    training_sequences = repository.sequences_for_split("train")

    assert len(segments) == 120
    assert len({segment.id for segment in segments}) == 120
    assert all(segment.length == len(segment.sequence) == 5_000 for segment in segments)
    assert len(training_sequences) == 80
    assert all(isinstance(sequence, tuple) for sequence in training_sequences)
    assert all(
        len(sequence) == 5_000 and set(sequence) <= set("ACGT")
        for sequence in training_sequences
    )
    assert all(not hasattr(sequence, "reference_intervals") for sequence in training_sequences)
    with pytest.raises(FrozenInstanceError):
        segments[0].split = "test"  # type: ignore[misc]


def test_reference_intervals_translate_and_clip_global_bed_coordinates() -> None:
    repository = DatasetRepository(DATA_DIR)

    assert repository.reference_intervals("validation-a-0018") == (
        ReferenceInterval(start=4_852, end=5_000),
    )
    assert repository.reference_intervals("validation-a-0019") == (
        ReferenceInterval(start=0, end=656),
        ReferenceInterval(start=1_132, end=1_369),
    )


def test_unknown_segment_id_and_split_fail() -> None:
    repository = DatasetRepository(DATA_DIR)

    with pytest.raises(KeyError, match="missing-segment"):
        repository.get_segment("missing-segment")
    with pytest.raises(KeyError, match="missing-segment"):
        repository.reference_intervals("missing-segment")
    with pytest.raises(ValueError, match="split.*development"):
        repository.sequences_for_split("development")


@pytest.mark.parametrize("filename", ["manifest.json", "segments.fasta", "cpg_islands.bed"])
def test_missing_snapshot_file_reports_its_name(snapshot_dir: Path, filename: str) -> None:
    data_dir = _copy_snapshot(snapshot_dir)
    (data_dir / filename).unlink()

    with pytest.raises(ValueError, match=filename.replace(".", r"\.")):
        DatasetRepository(data_dir)


def test_file_checksum_mismatch_is_rejected(snapshot_dir: Path) -> None:
    data_dir = _copy_snapshot(snapshot_dir)
    fasta_path = data_dir / "segments.fasta"
    lines = fasta_path.read_text(encoding="ascii").splitlines()
    lines[1:3] = [lines[1] + lines[2]]
    fasta_path.write_text("\n".join(lines) + "\n", encoding="ascii")

    with pytest.raises(ValueError, match=r"segments\.fasta.*sha256"):
        DatasetRepository(data_dir)


def test_semantic_corruption_reports_file_and_record_before_hash(snapshot_dir: Path) -> None:
    data_dir = _copy_snapshot(snapshot_dir)
    fasta_path = data_dir / "segments.fasta"
    text = fasta_path.read_text(encoding="ascii")
    fasta_path.write_text(text.replace("TTTTTTTGT", "NTTTTTTGT", 1), encoding="ascii")

    with pytest.raises(ValueError, match=r"segments\.fasta.*train-a-0001.*ACGT"):
        DatasetRepository(data_dir)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda segment: segment.update(split="development"),
            r"manifest\.json.*train-a-0001.*split",
        ),
        (
            lambda segment: segment.update(start=19_700_001),
            r"manifest\.json.*train-a-0001.*coordinates",
        ),
        (
            lambda segment: segment.update(length=4_999),
            r"manifest\.json.*train-a-0001.*length",
        ),
        (
            lambda segment: segment.update(sequence_sha256="0" * 64),
            r"manifest\.json.*train-a-0001.*sha256",
        ),
        (
            lambda segment: segment.update(reference_intervals=[{"start": 10, "end": 10}]),
            r"manifest\.json.*train-a-0001.*reference interval",
        ),
    ],
)
def test_malformed_manifest_record_reports_file_and_id(
    snapshot_dir: Path, edit: Callable[[dict[str, Any]], None], message: str
) -> None:
    data_dir = _copy_snapshot(snapshot_dir)

    def edit_first_segment(manifest: dict[str, Any]) -> None:
        edit(manifest["segments"][0])

    _edit_manifest(data_dir, edit_first_segment)

    with pytest.raises(ValueError, match=message):
        DatasetRepository(data_dir)


def test_duplicate_manifest_id_is_rejected(snapshot_dir: Path) -> None:
    data_dir = _copy_snapshot(snapshot_dir)

    def duplicate_id(manifest: dict[str, Any]) -> None:
        manifest["segments"][1]["id"] = manifest["segments"][0]["id"]

    _edit_manifest(data_dir, duplicate_id)

    with pytest.raises(ValueError, match=r"manifest\.json.*train-a-0001.*duplicate"):
        DatasetRepository(data_dir)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "start=19700000 end=19705000 split=train",
            "start=19700001 end=19705000 split=train",
            r"segments\.fasta.*train-a-0001.*coordinates",
        ),
        (
            "start=19700000 end=19705000 split=train",
            "start=19700000 end=19705000 split=test",
            r"segments\.fasta.*train-a-0001.*split",
        ),
        ("TTTTTTTGT", "NTTTTTTGT", r"segments\.fasta.*train-a-0001.*ACGT"),
    ],
)
def test_malformed_fasta_record_reports_file_and_id(
    snapshot_dir: Path, old: str, new: str, message: str
) -> None:
    data_dir = _copy_snapshot(snapshot_dir)
    _replace_in_file(data_dir, "segments.fasta", old, new)

    with pytest.raises(ValueError, match=message):
        DatasetRepository(data_dir)


def test_bed_and_manifest_reference_intervals_must_agree(snapshot_dir: Path) -> None:
    data_dir = _copy_snapshot(snapshot_dir)

    def alter_reference(manifest: dict[str, Any]) -> None:
        segment = next(
            item for item in manifest["segments"] if item["id"] == "validation-a-0001"
        )
        segment["reference_intervals"] = [{"start": 0, "end": 346}]

    _edit_manifest(data_dir, alter_reference)

    with pytest.raises(
        ValueError,
        match=r"manifest\.json.*validation-a-0001.*cpg_islands\.bed",
    ):
        DatasetRepository(data_dir)


def test_invalid_bed_half_open_interval_reports_record(snapshot_dir: Path) -> None:
    data_dir = _copy_snapshot(snapshot_dir)
    _replace_in_file(
        data_dir,
        "cpg_islands.bed",
        "chr22\t50000000\t50000347",
        "chr22\t50000000\t50000000",
    )

    with pytest.raises(ValueError, match=r"cpg_islands\.bed.*line 1.*half-open"):
        DatasetRepository(data_dir)

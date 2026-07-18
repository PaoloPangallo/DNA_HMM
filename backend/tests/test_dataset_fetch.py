from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from scripts.fetch_ucsc_dataset import (
    GenomicInterval,
    Region,
    generate_snapshot,
    segment_region,
)


def test_segment_region_normalizes_sequence_and_clips_reference_intervals() -> None:
    region = Region("synthetic", "chr22", 10_000, 20_000, "validation")
    sequence = "acgt" * 2_500
    cpg_intervals = (GenomicInterval("chr22", 14_990, 15_010),)

    segments = segment_region(region, sequence, cpg_intervals)

    assert tuple(segment.id for segment in segments) == (
        "synthetic-0001",
        "synthetic-0002",
    )
    assert tuple(segment.sequence for segment in segments) == (
        "ACGT" * 1_250,
        "ACGT" * 1_250,
    )
    assert tuple(segment.split for segment in segments) == ("validation", "validation")
    assert tuple(segment.reference_intervals for segment in segments) == (
        ((4_990, 5_000),),
        ((0, 10),),
    )


def test_segment_region_rejects_non_acgt_symbols() -> None:
    region = Region("synthetic", "chr22", 10_000, 20_000, "test")

    with pytest.raises(ValueError, match="non-ACGT"):
        segment_region(region, "ACGT" * 2_499 + "ACGN", ())


def test_generate_snapshot_writes_deterministic_files_with_fake_http() -> None:
    region = Region("synthetic", "chr22", 10_000, 20_000, "validation")
    output = Path(__file__).parent / ".tmp_dataset_fetch"
    shutil.rmtree(output, ignore_errors=True)

    def fake_fetch_json(url: str) -> dict[str, Any]:
        if "/getData/sequence" in url:
            return {
                "downloadTime": "2026:07:14T10:00:00Z",
                "downloadTimeStamp": 1_752_487_200_000,
                "genome": "hg38",
                "chrom": "chr22",
                "start": 10_000,
                "end": 20_000,
                "dna": "acgt" * 2_500,
            }
        if "/getData/track" in url:
            return {
                "downloadTime": "2026:07:14T10:00:00Z",
                "downloadTimeStamp": 1_752_487_200_000,
                "genome": "hg38",
                "track": "cpgIslandExt",
                "chrom": "chr22",
                "start": 10_000,
                "end": 20_000,
                "cpgIslandExt": [
                    {
                        "bin": 1,
                        "chrom": "chr22",
                        "chromStart": 14_990,
                        "chromEnd": 15_010,
                        "name": "CpG: 20",
                        "length": 20,
                        "cpgNum": 2,
                        "gcNum": 12,
                        "perCpg": 20.0,
                        "perGc": 60.0,
                        "obsExp": 0.8,
                    }
                ],
            }
        raise AssertionError(f"unexpected URL: {url}")

    try:
        generate_snapshot(
            output,
            regions=(region,),
            fetch_json=fake_fetch_json,
            retrieved_at="2026-07-14T10:00:00Z",
        )

        fasta = (output / "segments.fasta").read_text(encoding="ascii")
        fasta_lines = fasta.splitlines()
        headers = [line for line in fasta_lines if line.startswith(">")]
        sequence_lines = [line for line in fasta_lines if not line.startswith(">")]
        assert headers == [
            ">synthetic-0001 chrom=chr22 start=10000 end=15000 split=validation",
            ">synthetic-0002 chrom=chr22 start=15000 end=20000 split=validation",
        ]
        assert all(len(line) == 80 for line in sequence_lines if line != "ACGT" * 10)
        assert sequence_lines.count("ACGT" * 10) == 2
        assert (output / "cpg_islands.bed").read_text(encoding="ascii") == (
            "chr22\t14990\t15010\tCpG: 20\n"
        )

        manifest_bytes = (output / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        assert manifest["schema_version"] == 1
        assert manifest["assembly"] == {"name": "GRCh38", "ucsc_genome": "hg38"}
        assert manifest["retrieved_at"] == "2026-07-14T10:00:00Z"
        assert manifest["request_parameters"]["sequence"] == {"genome": "hg38"}
        assert manifest["request_parameters"]["track"] == {
            "genome": "hg38",
            "track": "cpgIslandExt",
        }
        assert [segment["split"] for segment in manifest["segments"]] == [
            "validation",
            "validation",
        ]
        assert manifest["files"]["segments.fasta"]["sha256"] == hashlib.sha256(
            fasta.encode("ascii")
        ).hexdigest()
        assert manifest["files"]["cpg_islands.bed"]["sha256"] == hashlib.sha256(
            (output / "cpg_islands.bed").read_bytes()
        ).hexdigest()
        assert manifest_bytes.endswith(b"\n")
    finally:
        shutil.rmtree(output, ignore_errors=True)

def test_committed_snapshot_satisfies_dataset_invariants() -> None:
    data_dir = Path(__file__).parents[2] / "data"
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="ascii"))

    assert manifest["assembly"] == {"name": "GRCh38", "ucsc_genome": "hg38"}
    assert manifest["window_size"] == 5_000
    assert manifest["retrieved_at"].endswith("Z")
    assert manifest["regions"] == [
        {"name": "train-a", "chrom": "chr22", "start": 19_700_000, "end": 19_800_000, "split": "train"},
        {"name": "train-b", "chrom": "chr22", "start": 37_800_000, "end": 37_900_000, "split": "train"},
        {"name": "train-c", "chrom": "chr22", "start": 41_900_000, "end": 42_000_000, "split": "train"},
        {"name": "train-d", "chrom": "chr22", "start": 46_600_000, "end": 46_700_000, "split": "train"},
        {"name": "validation-a", "chrom": "chr22", "start": 50_000_000, "end": 50_100_000, "split": "validation"},
        {"name": "test-a", "chrom": "chr22", "start": 50_200_000, "end": 50_300_000, "split": "test"},
    ]

    fasta_records: dict[str, str] = {}
    current_id: str | None = None
    for line in (data_dir / "segments.fasta").read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            current_id = line[1:].split()[0]
            assert current_id not in fasta_records
            fasta_records[current_id] = ""
        else:
            assert current_id is not None
            fasta_records[current_id] += line

    segments = manifest["segments"]
    assert len(segments) == len(fasta_records) == 120
    assert Counter(segment["split"] for segment in segments) == {
        "train": 80,
        "validation": 20,
        "test": 20,
    }
    assert sum(len(sequence) for sequence in fasta_records.values()) == 600_000
    assert all(len(sequence) == 5_000 for sequence in fasta_records.values())
    assert all(set(sequence) <= set("ACGT") for sequence in fasta_records.values())

    ordered_coordinates = sorted((segment["start"], segment["end"]) for segment in segments)
    assert all(end <= next_start for (_, end), (next_start, _) in zip(ordered_coordinates, ordered_coordinates[1:]))
    for segment in segments:
        sequence = fasta_records[segment["id"]]
        assert segment["chrom"] == "chr22"
        assert segment["end"] - segment["start"] == segment["length"] == len(sequence) == 5_000
        assert segment["sequence_sha256"] == hashlib.sha256(sequence.encode("ascii")).hexdigest()
        if segment["split"] == "train":
            assert segment["reference_intervals"] == []

    annotation_splits: set[str] = set()
    for line in (data_dir / "cpg_islands.bed").read_text(encoding="ascii").splitlines():
        chrom, raw_start, raw_end, _name = line.split("\t", 3)
        start, end = int(raw_start), int(raw_end)
        assert chrom == "chr22"
        assert start < end
        overlaps = {
            segment["split"]
            for segment in segments
            if segment["chrom"] == chrom and segment["start"] < end and segment["end"] > start
        }
        assert overlaps and overlaps <= {"validation", "test"}
        annotation_splits.update(overlaps)
    assert annotation_splits == {"validation", "test"}

    for filename, metadata in manifest["files"].items():
        assert metadata["sha256"] == hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()

    provenance = (data_dir / "PROVENANCE.md").read_text(encoding="ascii")
    assert "official UCSC Genome" in provenance
    assert "Browser REST API" in provenance
    assert "GRCh38/hg38" in provenance
    assert "cpgIslandExt" in provenance
    assert "never as training labels" in provenance
    assert "educational" in provenance.lower()


def test_generate_snapshot_rejects_mismatched_ucsc_coordinates() -> None:
    region = Region("synthetic", "chr22", 10_000, 15_000, "train")
    output = Path(__file__).parent / ".tmp_dataset_fetch"
    shutil.rmtree(output, ignore_errors=True)

    def fake_fetch_json(_url: str) -> dict[str, Any]:
        return {
            "downloadTime": "2026:07:14T10:00:00Z",
            "downloadTimeStamp": 1_752_487_200_000,
            "genome": "hg38",
            "chrom": "chr22",
            "start": 10_001,
            "end": 15_000,
            "dna": "ACGT" * 1_250,
        }

    try:
        with pytest.raises(ValueError, match="coordinates"):
            generate_snapshot(
                output,
                regions=(region,),
                fetch_json=fake_fetch_json,
                retrieved_at="2026-07-14T10:00:00Z",
            )
    finally:
        shutil.rmtree(output, ignore_errors=True)

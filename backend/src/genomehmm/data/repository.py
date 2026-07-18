"""Strict, immutable repository for the offline genomic dataset snapshot."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

Split = Literal["train", "validation", "test"]
ALLOWED_SPLITS = frozenset({"train", "validation", "test"})
REQUIRED_FILES = ("manifest.json", "segments.fasta", "cpg_islands.bed")


@dataclass(frozen=True, slots=True)
class ReferenceInterval:
    """A segment-local, half-open reference interval."""

    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Segment:
    """One immutable genomic window and its observation sequence."""

    id: str
    chrom: str
    start: int
    end: int
    split: Split
    sequence: str

    @property
    def length(self) -> int:
        """Return the number of bases in the segment."""
        return len(self.sequence)


@dataclass(frozen=True, slots=True)
class _ManifestSegment:
    id: str
    chrom: str
    start: int
    end: int
    length: int
    split: Split
    sequence_sha256: str
    reference_intervals: tuple[ReferenceInterval, ...]


@dataclass(frozen=True, slots=True)
class _FastaRecord:
    id: str
    chrom: str
    start: int
    end: int
    split: Split
    sequence: str


@dataclass(frozen=True, slots=True)
class _BedInterval:
    chrom: str
    start: int
    end: int
    line_number: int


class DatasetRepository:
    """Load and validate a dataset directory before exposing read-only records."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = Path(data_dir)
        for filename in REQUIRED_FILES:
            path = self._data_dir / filename
            if not path.is_file():
                raise ValueError(f"{filename}: required snapshot file is missing")

        manifest, expected_hashes, window_size = _load_manifest(
            self._data_dir / "manifest.json"
        )
        fasta = _load_fasta(self._data_dir / "segments.fasta")
        segments = _join_manifest_and_fasta(manifest, fasta, window_size)
        bed = _load_bed(self._data_dir / "cpg_islands.bed")
        intervals = _translate_bed_intervals(segments, bed)
        _validate_manifest_references(manifest, intervals)
        _validate_file_hashes(self._data_dir, expected_hashes)

        self._segments = segments
        self._segments_by_id = {segment.id: segment for segment in segments}
        self._reference_intervals = intervals

    def list_segments(self) -> tuple[Segment, ...]:
        """Return all segments in deterministic manifest order."""
        return self._segments

    def get_segment(self, segment_id: str) -> Segment:
        """Return one segment, raising KeyError when its ID is unknown."""
        try:
            return self._segments_by_id[segment_id]
        except KeyError:
            raise KeyError(f"unknown segment ID: {segment_id}") from None

    def sequences_for_split(self, split: str) -> tuple[tuple[str, ...], ...]:
        """Return observation-only symbol tuples for one validated split."""
        validated_split = _parse_split(split, "split selection")
        return tuple(
            tuple(segment.sequence)
            for segment in self._segments
            if segment.split == validated_split
        )

    def reference_intervals(
        self, segment_id: str
    ) -> tuple[ReferenceInterval, ...]:
        """Return clipped local reference intervals for one segment."""
        if segment_id not in self._segments_by_id:
            raise KeyError(f"unknown segment ID: {segment_id}")
        return self._reference_intervals[segment_id]


def _load_manifest(
    path: Path,
) -> tuple[tuple[_ManifestSegment, ...], dict[str, str], int]:
    try:
        raw: object = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"manifest.json: cannot read valid JSON: {exc}") from exc
    root = _object(raw, "manifest.json")
    schema_version = _integer(root.get("schema_version"), "manifest.json: schema_version")
    if schema_version != 1:
        raise ValueError(f"manifest.json: unsupported schema_version {schema_version}")
    window_size = _integer(root.get("window_size"), "manifest.json: window_size")
    if window_size <= 0:
        raise ValueError("manifest.json: window_size must be positive")

    raw_files = _object(root.get("files"), "manifest.json: files")
    expected_hashes: dict[str, str] = {}
    for filename, raw_metadata in raw_files.items():
        if not filename or Path(filename).name != filename:
            raise ValueError(f"manifest.json: invalid file name {filename!r}")
        metadata = _object(raw_metadata, f"manifest.json: files record {filename}")
        expected_hashes[filename] = _sha256_value(
            metadata.get("sha256"), f"manifest.json: files record {filename}"
        )
    for filename in REQUIRED_FILES[1:]:
        if filename not in expected_hashes:
            raise ValueError(f"manifest.json: missing sha256 for {filename}")

    raw_segments = root.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("manifest.json: segments must be an array")
    records: list[_ManifestSegment] = []
    seen: set[str] = set()
    for index, raw_segment in enumerate(raw_segments, start=1):
        context = f"manifest.json: segment record {index}"
        item = _object(raw_segment, context)
        record_id = _text(item.get("id"), f"{context} id")
        context = f"manifest.json: record {record_id}"
        if record_id in seen:
            raise ValueError(f"{context}: duplicate ID")
        seen.add(record_id)
        chrom = _text(item.get("chrom"), f"{context}: chrom")
        start = _integer(item.get("start"), f"{context}: start")
        end = _integer(item.get("end"), f"{context}: end")
        length = _integer(item.get("length"), f"{context}: length")
        if start < 0 or start >= end:
            raise ValueError(f"{context}: coordinates must be valid half-open bounds")
        if length != end - start:
            raise ValueError(f"{context}: length does not match coordinates")
        split = _parse_split(item.get("split"), context)
        sequence_sha256 = _sha256_value(item.get("sequence_sha256"), context)
        references = _manifest_references(
            item.get("reference_intervals"), context, length
        )
        records.append(
            _ManifestSegment(
                record_id,
                chrom,
                start,
                end,
                length,
                split,
                sequence_sha256,
                references,
            )
        )
    if not records:
        raise ValueError("manifest.json: segments must not be empty")
    return tuple(records), expected_hashes, window_size


def _manifest_references(
    raw: object, context: str, length: int
) -> tuple[ReferenceInterval, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{context}: reference_intervals must be an array")
    references: list[ReferenceInterval] = []
    for index, raw_reference in enumerate(raw, start=1):
        item = _object(raw_reference, f"{context}: reference interval {index}")
        start = _integer(item.get("start"), f"{context}: reference interval {index} start")
        end = _integer(item.get("end"), f"{context}: reference interval {index} end")
        if start < 0 or start >= end or end > length:
            raise ValueError(
                f"{context}: reference interval {index} is not within half-open segment bounds"
            )
        references.append(ReferenceInterval(start, end))
    return tuple(references)


def _validate_file_hashes(data_dir: Path, expected_hashes: dict[str, str]) -> None:
    for filename, expected in expected_hashes.items():
        path = data_dir / filename
        if not path.is_file():
            raise ValueError(f"{filename}: file listed in manifest.json is missing")
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"{filename}: cannot read file for sha256: {exc}") from exc
        if actual != expected:
            raise ValueError(f"{filename}: sha256 does not match manifest.json")


def _load_fasta(path: Path) -> tuple[_FastaRecord, ...]:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"segments.fasta: cannot read ASCII data: {exc}") from exc
    records: list[_FastaRecord] = []
    seen: set[str] = set()
    header: tuple[str, str, int, int, Split] | None = None
    sequence_parts: list[str] = []

    def finish_record() -> None:
        nonlocal header, sequence_parts
        if header is None:
            return
        record_id, chrom, start, end, split = header
        sequence = "".join(sequence_parts)
        context = f"segments.fasta: record {record_id}"
        if not sequence or set(sequence) - set("ACGT"):
            raise ValueError(f"{context}: sequence must contain uppercase ACGT only")
        if len(sequence) != end - start:
            raise ValueError(f"{context}: sequence length does not match coordinates")
        records.append(_FastaRecord(record_id, chrom, start, end, split, sequence))
        header = None
        sequence_parts = []

    for line_number, line in enumerate(lines, start=1):
        if line.startswith(">"):
            finish_record()
            header = _parse_fasta_header(line, line_number)
            if header[0] in seen:
                raise ValueError(f"segments.fasta: record {header[0]}: duplicate ID")
            seen.add(header[0])
        elif header is None:
            raise ValueError(
                f"segments.fasta: line {line_number}: sequence appears before a header"
            )
        elif not line:
            raise ValueError(f"segments.fasta: record {header[0]}: empty sequence line")
        else:
            sequence_parts.append(line)
    finish_record()
    if not records:
        raise ValueError("segments.fasta: no records")
    return tuple(records)


def _parse_fasta_header(
    line: str, line_number: int
) -> tuple[str, str, int, int, Split]:
    fields = line[1:].split()
    record_id = fields[0] if fields else f"line {line_number}"
    context = f"segments.fasta: record {record_id}"
    if len(fields) != 5:
        raise ValueError(f"{context}: header must contain chrom/start/end/split")
    metadata: dict[str, str] = {}
    for field in fields[1:]:
        key, separator, value = field.partition("=")
        if not separator or key in metadata:
            raise ValueError(f"{context}: malformed header metadata")
        metadata[key] = value
    if set(metadata) != {"chrom", "start", "end", "split"}:
        raise ValueError(f"{context}: header must contain chrom/start/end/split")
    chrom = metadata["chrom"]
    if not chrom:
        raise ValueError(f"{context}: chrom must not be empty")
    try:
        start = int(metadata["start"])
        end = int(metadata["end"])
    except ValueError as exc:
        raise ValueError(f"{context}: coordinates must be integers") from exc
    if start < 0 or start >= end:
        raise ValueError(f"{context}: coordinates must be valid half-open bounds")
    split = _parse_split(metadata["split"], context)
    return record_id, chrom, start, end, split


def _join_manifest_and_fasta(
    manifest: tuple[_ManifestSegment, ...],
    fasta: tuple[_FastaRecord, ...],
    window_size: int,
) -> tuple[Segment, ...]:
    fasta_by_id = {record.id: record for record in fasta}
    manifest_ids = {record.id for record in manifest}
    extra = next((record.id for record in fasta if record.id not in manifest_ids), None)
    if extra is not None:
        raise ValueError(f"segments.fasta: record {extra}: absent from manifest.json")

    segments: list[Segment] = []
    for expected in manifest:
        context = f"segments.fasta: record {expected.id}"
        actual = fasta_by_id.get(expected.id)
        if actual is None:
            raise ValueError(f"{context}: missing record required by manifest.json")
        if (actual.chrom, actual.start, actual.end) != (
            expected.chrom,
            expected.start,
            expected.end,
        ):
            raise ValueError(f"{context}: coordinates disagree with manifest.json")
        if actual.split != expected.split:
            raise ValueError(f"{context}: split disagrees with manifest.json")
        if len(actual.sequence) != expected.length or expected.length != window_size:
            raise ValueError(f"{context}: length disagrees with manifest.json")
        actual_hash = hashlib.sha256(actual.sequence.encode("ascii")).hexdigest()
        if actual_hash != expected.sequence_sha256:
            raise ValueError(
                f"manifest.json: record {expected.id}: "
                "sequence sha256 disagrees with segments.fasta"
            )
        segments.append(
            Segment(
                expected.id,
                expected.chrom,
                expected.start,
                expected.end,
                expected.split,
                actual.sequence,
            )
        )
    return tuple(segments)


def _load_bed(path: Path) -> tuple[_BedInterval, ...]:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cpg_islands.bed: cannot read ASCII data: {exc}") from exc
    records: list[_BedInterval] = []
    for line_number, line in enumerate(lines, start=1):
        fields = line.split("\t")
        if len(fields) < 3:
            raise ValueError(f"cpg_islands.bed: line {line_number}: expected BED fields")
        chrom = fields[0]
        try:
            start = int(fields[1])
            end = int(fields[2])
        except ValueError as exc:
            raise ValueError(
                f"cpg_islands.bed: line {line_number}: coordinates must be integers"
            ) from exc
        if not chrom or start < 0 or start >= end:
            raise ValueError(
                f"cpg_islands.bed: line {line_number}: invalid half-open interval"
            )
        records.append(_BedInterval(chrom, start, end, line_number))
    return tuple(records)


def _translate_bed_intervals(
    segments: tuple[Segment, ...], bed: tuple[_BedInterval, ...]
) -> dict[str, tuple[ReferenceInterval, ...]]:
    translated: dict[str, list[ReferenceInterval]] = {
        segment.id: [] for segment in segments
    }
    for interval in bed:
        overlaps = [
            segment
            for segment in segments
            if segment.chrom == interval.chrom
            and segment.start < interval.end
            and segment.end > interval.start
        ]
        if not overlaps:
            raise ValueError(
                f"cpg_islands.bed: line {interval.line_number}: interval overlaps no segment"
            )
        for segment in overlaps:
            if segment.split == "train":
                raise ValueError(
                    f"cpg_islands.bed: line {interval.line_number}: "
                    f"record {segment.id} exposes training labels"
                )
            translated[segment.id].append(
                ReferenceInterval(
                    max(interval.start, segment.start) - segment.start,
                    min(interval.end, segment.end) - segment.start,
                )
            )
    return {
        segment_id: tuple(references)
        for segment_id, references in translated.items()
    }


def _validate_manifest_references(
    manifest: tuple[_ManifestSegment, ...],
    actual: dict[str, tuple[ReferenceInterval, ...]],
) -> None:
    for record in manifest:
        if record.reference_intervals != actual[record.id]:
            raise ValueError(
                f"manifest.json: record {record.id}: reference intervals "
                "disagree with cpg_islands.bed"
            )


def _object(raw: object, context: str) -> dict[str, object]:
    if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
        raise ValueError(f"{context}: expected an object")
    return cast(dict[str, object], raw)


def _text(raw: object, context: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{context}: expected a non-empty string")
    return raw


def _integer(raw: object, context: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{context}: expected an integer")
    return raw


def _parse_split(raw: object, context: str) -> Split:
    if not isinstance(raw, str) or raw not in ALLOWED_SPLITS:
        raise ValueError(f"{context}: invalid split {raw!r}")
    return cast(Split, raw)


def _sha256_value(raw: object, context: str) -> str:
    if (
        not isinstance(raw, str)
        or len(raw) != 64
        or any(character not in "0123456789abcdef" for character in raw)
    ):
        raise ValueError(f"{context}: sha256 must be 64 lowercase hexadecimal characters")
    return raw

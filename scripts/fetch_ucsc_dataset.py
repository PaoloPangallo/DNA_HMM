from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ASSEMBLY = "hg38"
ASSEMBLY_NAME = "GRCh38"
TRACK = "cpgIslandExt"
WINDOW_SIZE = 5_000
API_BASE_URL = "https://api.genome.ucsc.edu"
USER_AGENT = "GenomeHMM-Explorer/0.1 educational-project"
HTTP_TIMEOUT_SECONDS = 10.0
EVALUATION_SPLITS = frozenset({"validation", "test"})


@dataclass(frozen=True)
class Region:
    name: str
    chrom: str
    start: int
    end: int
    split: str


@dataclass(frozen=True)
class GenomicInterval:
    chrom: str
    start: int
    end: int


@dataclass(frozen=True)
class ReferenceRecord:
    interval: GenomicInterval
    name: str


@dataclass(frozen=True)
class Segment:
    id: str
    chrom: str
    start: int
    end: int
    split: str
    sequence: str
    reference_intervals: tuple[tuple[int, int], ...]


SOURCE_REGIONS = (
    Region("train-a", "chr22", 19_700_000, 19_800_000, "train"),
    Region("train-b", "chr22", 37_800_000, 37_900_000, "train"),
    Region("train-c", "chr22", 41_900_000, 42_000_000, "train"),
    Region("train-d", "chr22", 46_600_000, 46_700_000, "train"),
    Region("validation-a", "chr22", 50_000_000, 50_100_000, "validation"),
    Region("test-a", "chr22", 50_200_000, 50_300_000, "test"),
)

FetchJson = Callable[[str], Mapping[str, Any]]


def segment_region(
    region: Region,
    sequence: str,
    reference_intervals: tuple[GenomicInterval, ...],
) -> tuple[Segment, ...]:
    normalized = sequence.upper()
    expected_length = region.end - region.start
    if len(normalized) != expected_length:
        raise ValueError(
            f"sequence length {len(normalized)} does not match region length {expected_length}"
        )
    invalid = sorted(set(normalized) - set("ACGT"))
    if invalid:
        raise ValueError(f"sequence contains non-ACGT symbols: {''.join(invalid)}")
    if expected_length % WINDOW_SIZE != 0:
        raise ValueError("region length must be divisible by window size")

    segments: list[Segment] = []
    for index, offset in enumerate(range(0, expected_length, WINDOW_SIZE), start=1):
        start = region.start + offset
        end = start + WINDOW_SIZE
        clipped = tuple(
            (max(interval.start, start) - start, min(interval.end, end) - start)
            for interval in reference_intervals
            if interval.chrom == region.chrom and interval.start < end and interval.end > start
        )
        segments.append(
            Segment(
                id=f"{region.name}-{index:04d}",
                chrom=region.chrom,
                start=start,
                end=end,
                split=region.split,
                sequence=normalized[offset : offset + WINDOW_SIZE],
                reference_intervals=clipped,
            )
        )
    return tuple(segments)


def _fetch_json(url: str) -> Mapping[str, Any]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError(f"UCSC response from {url} is not a JSON object")
    return payload


def _endpoint_url(endpoint: str, parameters: Mapping[str, str | int]) -> str:
    return f"{API_BASE_URL}{endpoint}?{urlencode(parameters)}"


def _require_int(item: Mapping[str, Any], key: str) -> int:
    value = item.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"UCSC field {key!r} must be an integer")
    return value


def _validate_response_region(
    payload: Mapping[str, Any], region: Region, endpoint: str
) -> None:
    actual = (
        payload.get("genome"),
        payload.get("chrom"),
        _require_int(payload, "start"),
        _require_int(payload, "end"),
    )
    expected = (ASSEMBLY, region.chrom, region.start, region.end)
    if actual != expected:
        raise ValueError(
            f"UCSC {endpoint} response coordinates or assembly {actual!r} "
            f"do not match request {expected!r}"
        )


def _sequence_for_region(region: Region, fetch_json: FetchJson) -> str:
    url = _endpoint_url(
        "/getData/sequence",
        {"genome": ASSEMBLY, "chrom": region.chrom, "start": region.start, "end": region.end},
    )
    payload = fetch_json(url)
    _validate_response_region(payload, region, "sequence")
    dna = payload.get("dna")
    if not isinstance(dna, str):
        raise ValueError(f"UCSC sequence response for {region.name} has no DNA string")
    return dna


def _references_for_region(region: Region, fetch_json: FetchJson) -> tuple[ReferenceRecord, ...]:
    if region.split not in EVALUATION_SPLITS:
        return ()
    url = _endpoint_url(
        "/getData/track",
        {
            "genome": ASSEMBLY,
            "track": TRACK,
            "chrom": region.chrom,
            "start": region.start,
            "end": region.end,
        },
    )
    payload = fetch_json(url)
    _validate_response_region(payload, region, "track")
    raw_items = payload.get(TRACK)
    if not isinstance(raw_items, list):
        raise ValueError(f"UCSC track response for {region.name} has no {TRACK} list")

    records: list[ReferenceRecord] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            raise ValueError(f"UCSC track response for {region.name} contains a non-object item")
        chrom = raw_item.get("chrom")
        if chrom != region.chrom:
            raise ValueError(f"UCSC track item chromosome {chrom!r} does not match {region.chrom}")
        raw_start = _require_int(raw_item, "chromStart")
        raw_end = _require_int(raw_item, "chromEnd")
        start = max(raw_start, region.start)
        end = min(raw_end, region.end)
        if start >= end:
            continue
        raw_name = raw_item.get("name", TRACK)
        name = str(raw_name).replace("\t", " ").replace("\r", " ").replace("\n", " ")
        records.append(ReferenceRecord(GenomicInterval(region.chrom, start, end), name))
    return tuple(records)


def _fasta_text(segments: Sequence[Segment]) -> str:
    lines: list[str] = []
    for segment in segments:
        lines.append(
            f">{segment.id} chrom={segment.chrom} start={segment.start} "
            f"end={segment.end} split={segment.split}"
        )
        lines.extend(
            segment.sequence[offset : offset + 80]
            for offset in range(0, len(segment.sequence), 80)
        )
    return "\n".join(lines) + "\n"


def _bed_text(records: Sequence[ReferenceRecord]) -> str:
    unique = sorted(
        {(record.interval.chrom, record.interval.start, record.interval.end, record.name) for record in records}
    )
    return "".join(f"{chrom}\t{start}\t{end}\t{name}\n" for chrom, start, end, name in unique)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _provenance_text(retrieved_at: str, regions: Sequence[Region]) -> str:
    coordinates = "\n".join(
        f"- `{region.name}`: `{region.chrom}:{region.start}-{region.end}` ({region.split})"
        for region in regions
    )
    return f"""# Dataset provenance

This directory is a versioned, offline snapshot sourced from the official UCSC Genome
Browser REST API (`{API_BASE_URL}`). Sequences use the GRCh38/hg38 assembly. CpG
annotations use the `{TRACK}` track and are included only for validation and test regions,
never as training labels.

Retrieved (UTC): `{retrieved_at}`

## Source regions

{coordinates}

## Refresh

From the repository root:

```powershell
backend\\.venv\\Scripts\\python scripts\\fetch_ucsc_dataset.py --output data
```

The refresh command uses `/getData/sequence` for every listed region and `/getData/track`
only for validation/test regions. Requests use a {HTTP_TIMEOUT_SECONDS:g}-second timeout.

## Educational limitation

This dataset supports an educational two-state, single-nucleotide HMM. It is not a clinical
resource or a complete biological CpG-island detector; the UCSC annotations provide only an
indicative evaluation reference.
"""


def generate_snapshot(
    output: Path,
    *,
    regions: Sequence[Region] = SOURCE_REGIONS,
    fetch_json: FetchJson | None = None,
    retrieved_at: str | None = None,
) -> None:
    fetch = _fetch_json if fetch_json is None else fetch_json
    timestamp = retrieved_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )
    output.mkdir(parents=True, exist_ok=True)

    segments: list[Segment] = []
    reference_records: list[ReferenceRecord] = []
    for region in regions:
        records = _references_for_region(region, fetch)
        sequence = _sequence_for_region(region, fetch)
        segments.extend(
            segment_region(region, sequence, tuple(record.interval for record in records))
        )
        reference_records.extend(records)

    fasta_bytes = _fasta_text(segments).encode("ascii")
    bed_bytes = _bed_text(reference_records).encode("ascii")
    provenance_bytes = _provenance_text(timestamp, regions).encode("ascii")
    (output / "segments.fasta").write_bytes(fasta_bytes)
    (output / "cpg_islands.bed").write_bytes(bed_bytes)
    (output / "PROVENANCE.md").write_bytes(provenance_bytes)

    manifest = {
        "schema_version": 1,
        "assembly": {"name": ASSEMBLY_NAME, "ucsc_genome": ASSEMBLY},
        "retrieved_at": timestamp,
        "window_size": WINDOW_SIZE,
        "sources": [
            {
                "name": "UCSC Genome Browser REST API",
                "base_url": API_BASE_URL,
                "sequence_endpoint": "/getData/sequence",
                "track_endpoint": "/getData/track",
            }
        ],
        "request_parameters": {
            "sequence": {"genome": ASSEMBLY},
            "track": {"genome": ASSEMBLY, "track": TRACK},
        },
        "regions": [
            {
                "name": region.name,
                "chrom": region.chrom,
                "start": region.start,
                "end": region.end,
                "split": region.split,
            }
            for region in regions
        ],
        "segments": [
            {
                "id": segment.id,
                "source_region": segment.id.rsplit("-", 1)[0],
                "chrom": segment.chrom,
                "start": segment.start,
                "end": segment.end,
                "length": len(segment.sequence),
                "split": segment.split,
                "sequence_sha256": _sha256(segment.sequence.encode("ascii")),
                "reference_intervals": [
                    {"start": start, "end": end}
                    for start, end in segment.reference_intervals
                ],
            }
            for segment in segments
        ],
        "files": {
            "segments.fasta": {"sha256": _sha256(fasta_bytes)},
            "cpg_islands.bed": {"sha256": _sha256(bed_bytes)},
            "PROVENANCE.md": {"sha256": _sha256(provenance_bytes)},
        },
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (output / "manifest.json").write_text(manifest_text, encoding="ascii", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh the deterministic UCSC chr22 snapshot")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    generate_snapshot(args.output)


if __name__ == "__main__":
    main()

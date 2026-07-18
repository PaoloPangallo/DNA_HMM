# Dataset provenance

This directory is a versioned, offline snapshot sourced from the official UCSC Genome
Browser REST API (`https://api.genome.ucsc.edu`). Sequences use the GRCh38/hg38 assembly. CpG
annotations use the `cpgIslandExt` track and are included only for validation and test regions,
never as training labels.

Retrieved (UTC): `2026-07-14T10:59:36Z`

## Source regions

- `train-a`: `chr22:19700000-19800000` (train)
- `train-b`: `chr22:37800000-37900000` (train)
- `train-c`: `chr22:41900000-42000000` (train)
- `train-d`: `chr22:46600000-46700000` (train)
- `validation-a`: `chr22:50000000-50100000` (validation)
- `test-a`: `chr22:50200000-50300000` (test)

## Refresh

From the repository root:

```powershell
backend\.venv\Scripts\python scripts\fetch_ucsc_dataset.py --output data
```

The refresh command uses `/getData/sequence` for every listed region and `/getData/track`
only for validation/test regions. Requests use a 10-second timeout.

## Educational limitation

This dataset supports an educational two-state, single-nucleotide HMM. It is not a clinical
resource or a complete biological CpG-island detector; the UCSC annotations provide only an
indicative evaluation reference.

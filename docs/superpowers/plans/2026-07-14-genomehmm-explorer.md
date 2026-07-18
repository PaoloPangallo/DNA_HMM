# GenomeHMM Explorer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline-capable full-stack teaching application that learns a two-state discrete HMM from real GRCh38 DNA, evaluates likelihood with Forward/Backward, decodes GC-rich regions with Viterbi, and trains parameters with Baum-Welch.

**Architecture:** A pure NumPy HMM package sits behind a stateless FastAPI service. A React and Mantine guided interface calls the API and displays dataset metadata, training convergence, learned matrices, posterior probabilities, Viterbi regions, UCSC reference intervals, and evaluation metrics. A checked-in UCSC snapshot makes normal use fully offline.

**Tech Stack:** Python 3.12+, NumPy 2.5.1, FastAPI 0.139.0, Pydantic 2.13.4, pytest 9.1.1, React 19.2.7, TypeScript 7.0.2, Vite 8.1.4, Mantine 9.4.1, Recharts 3.9.2, Vitest 4.1.10, Playwright 1.61.1.

## Global Constraints

- Implement Forward/Backward, Viterbi, and Baum-Welch from scratch; do not use `hmmlearn` or SciPy inference routines.
- Perform HMM inference and decoding in log-space with a local `logsumexp` implementation.
- Use exactly two hidden states and the application alphabet `A`, `C`, `G`, `T`.
- Assign `GC_RICH` after training to the state with the larger `P(C) + P(G)`.
- Keep UCSC CpG annotations out of training; use them only for validation/test evaluation.
- Include a versioned local GRCh38 snapshot; normal app use must not require network access.
- Keep every visualized sequence at exactly 5,000 bases or fewer.
- Keep the backend stateless; add no database, authentication, or server-side model sessions.
- Reject empty sequences, non-ACGT symbols, non-finite parameters, negative probabilities, and non-normalized distributions.
- Distinguish a non-convergence warning from a blocking numerical error.
- Reproduce slide likelihood `0.026264` and Viterbi path `H-H-H`.
- Treat CpG comparison as educational GC-rich evaluation, not clinical interpretation.

## Locked File Structure

```text
.
|-- .gitignore
|-- README.md
|-- data/{segments.fasta,cpg_islands.bed,manifest.json,PROVENANCE.md}
|-- scripts/fetch_ucsc_dataset.py
|-- backend/
|   |-- pyproject.toml
|   |-- src/genomehmm/
|   |   |-- hmm/{model.py,numerics.py,forward_backward.py,viterbi.py,baum_welch.py}
|   |   |-- data/repository.py
|   |   |-- evaluation/metrics.py
|   |   `-- api/{app.py,dependencies.py,routes.py,schemas.py}
|   `-- tests/{test_model.py,test_forward_backward.py,test_viterbi.py,test_baum_welch.py,test_dataset_fetch.py,test_dataset_repository.py,test_metrics.py,test_api.py}
`-- frontend/
    |-- package.json
    |-- tsconfig.json
    |-- vite.config.ts
    |-- playwright.config.ts
    |-- src/
    |   |-- main.tsx
    |   |-- App.tsx
    |   |-- theme.ts
    |   |-- api/{client.ts,types.ts}
    |   |-- components/{ParameterTable.tsx,GenomeTracks.tsx}
    |   |-- features/{dataset/DatasetStep.tsx,training/TrainingStep.tsx,analysis/AnalysisStep.tsx}
    |   `-- test/{setup.ts,handlers.ts}
    |-- tests/{app.test.tsx,dataset-step.test.tsx,training-step.test.tsx,analysis-step.test.tsx}
    `-- e2e/guided-flow.spec.ts
```

---

### Task 1: Repository, probability model, and numerical foundation

**Files:**
- Create: `.gitignore`
- Create: `backend/pyproject.toml`
- Create: `backend/src/genomehmm/__init__.py`
- Create: `backend/src/genomehmm/hmm/__init__.py`
- Create: `backend/src/genomehmm/hmm/model.py`
- Create: `backend/src/genomehmm/hmm/numerics.py`
- Test: `backend/tests/test_model.py`

**Interfaces:**
- Produces: `DiscreteHMM(pi, transition, emission, symbols)`, `encode(observations)`, `log_parameters()`, and `logsumexp(values, axis)`.
- Consumes: NumPy arrays and Python symbol sequences.

- [ ] **Step 1: Initialize Git and write failing model tests**

Run `git init`. Create tests for a valid Hot/Cold model, non-normalized transition rows, an unknown observation symbol, and an all-`-inf` row:

```python
import numpy as np
import pytest
from genomehmm.hmm.model import DiscreteHMM
from genomehmm.hmm.numerics import logsumexp


def test_model_validates_and_encodes() -> None:
    model = DiscreteHMM(
        pi=np.array([0.8, 0.2]),
        transition=np.array([[0.7, 0.3], [0.4, 0.6]]),
        emission=np.array([[0.2, 0.4, 0.4], [0.5, 0.4, 0.1]]),
        symbols=("1", "2", "3"),
    )
    assert model.n_states == 2
    assert model.encode(("3", "1", "3")).tolist() == [2, 0, 2]


def test_invalid_transition_is_rejected() -> None:
    with pytest.raises(ValueError, match="transition rows must sum to 1"):
        DiscreteHMM(
            np.array([0.5, 0.5]),
            np.array([[0.8, 0.3], [0.4, 0.6]]),
            np.array([[0.5, 0.5], [0.5, 0.5]]),
            ("A", "C"),
        )


def test_logsumexp_all_negative_infinity() -> None:
    values = np.array([[-np.inf, -np.inf], [0.0, np.log(2.0)]])
    result = logsumexp(values, axis=1)
    assert result[0] == -np.inf
    assert np.isclose(result[1], np.log(3.0))
```

- [ ] **Step 2: Create backend package metadata and verify failure**

Use this dependency set in `backend/pyproject.toml`: FastAPI 0.139.0, NumPy 2.5.1, Pydantic 2.13.4, Uvicorn 0.51.0; dev dependencies HTTPX 0.28.1, mypy 2.3.0, pytest 9.1.1, pytest-cov 7.1.0, Ruff 0.15.21. Require Python 3.12, setuptools build backend, strict mypy, Ruff line length 100, and `[tool.setuptools.packages.find] where = ["src"]` for the src layout.

```powershell
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest tests/test_model.py -v
```

Expected: import failure because the model module is absent.

- [ ] **Step 3: Implement the immutable model and stable `logsumexp`**

Make `DiscreteHMM` a frozen dataclass. Convert inputs to `float64`; validate dimensions, finite non-negative values, unique symbols, and unit sums with `atol=1e-9`. Exact zeros become `-inf` under `np.errstate(divide="ignore")`.

```python
def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    maximum = np.max(array, axis=axis, keepdims=True)
    safe_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    total = np.sum(np.exp(array - safe_maximum), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        result = np.log(total) + safe_maximum
    result = np.where(np.isfinite(maximum), result, -np.inf)
    return np.asarray(result.squeeze()) if axis is None else np.squeeze(result, axis=axis)
```

- [ ] **Step 4: Run tests and static checks**

```powershell
.venv\Scripts\python -m pytest tests/test_model.py -v
.venv\Scripts\python -m ruff check src tests
.venv\Scripts\python -m mypy src
```

Expected: tests pass and static checks are clean.

- [ ] **Step 5: Commit the foundation**

Add `.venv/`, `node_modules/`, `dist/`, caches, coverage, `.superpowers/`, and `__pycache__/` to `.gitignore`.

```powershell
git add .gitignore backend
git commit -m "chore: initialize GenomeHMM numerical core"
```

---

### Task 2: Forward-Backward and slide regression

**Files:**
- Create: `backend/src/genomehmm/hmm/forward_backward.py`
- Test: `backend/tests/test_forward_backward.py`

**Interfaces:**
- Produces: `ForwardBackwardResult(log_likelihood, log_alpha, log_beta, gamma, xi)` and `forward_backward(model, observations, include_xi=True)`.
- Consumes: `DiscreteHMM.encode()` and `log_parameters()`.

- [ ] **Step 1: Write failing slide and brute-force tests**

```python
result = forward_backward(slide_model, ("3", "1", "3"))
assert np.isclose(np.exp(result.log_likelihood), 0.026264)
assert np.allclose(
    result.gamma,
    np.array([[0.9308, 0.0692], [0.5477, 0.4523], [0.8236, 0.1764]]),
    atol=1e-4,
)
assert result.xi is not None and result.xi.shape == (2, 2, 2)
```

Add a two-state/two-symbol test that enumerates every hidden path with `itertools.product` and compares the summed joint probability with Forward.

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_forward_backward.py -v`.
Expected: import failure for `forward_backward`.

- [ ] **Step 3: Implement both recursions in log-space**

Use `(T,N)` alpha/beta arrays. Initialize alpha from initial plus first emission; recurse with `logsumexp`. Initialize final beta to zero and recurse backward. Compute:

```python
log_likelihood = float(logsumexp(log_alpha[-1]))
gamma = np.exp(log_alpha + log_beta - log_likelihood)
```

When requested, compute `(T-1,N,N)` xi from alpha, transition, next emission, beta, and likelihood. Reject empty input.

- [ ] **Step 4: Verify and commit**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_forward_backward.py -v
backend\.venv\Scripts\python -m pytest backend/tests/test_model.py -v
git add backend/src/genomehmm/hmm/forward_backward.py backend/tests/test_forward_backward.py
git commit -m "feat: add log-space forward backward inference"
```

---

### Task 3: Viterbi global decoding

**Files:**
- Create: `backend/src/genomehmm/hmm/viterbi.py`
- Test: `backend/tests/test_viterbi.py`

**Interfaces:**
- Produces: `ViterbiResult(path, log_probability)` and `viterbi(model, observations)`.
- Consumes: `DiscreteHMM` and encoded observations.

- [ ] **Step 1: Write failing slide and brute-force tests**

```python
result = viterbi(slide_model, ("3", "1", "3"))
assert result.path == (0, 0, 0)
assert np.isclose(np.exp(result.log_probability), 0.012544)
```

Add complete hidden-path enumeration and assert matching best path and score.

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_viterbi.py -v`.
Expected: import failure for the Viterbi module.

- [ ] **Step 3: Implement max-product and backtracking**

Allocate `(T,N)` delta and integer backpointers. At each destination state, store `argmax(delta[t-1] + log_transition[:,j])` and add the destination emission. Backtrack from `argmax(delta[-1])`; return Python integers in an immutable tuple.

- [ ] **Step 4: Verify and commit**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_viterbi.py backend/tests/test_forward_backward.py -v
git add backend/src/genomehmm/hmm/viterbi.py backend/tests/test_viterbi.py
git commit -m "feat: add Viterbi sequence decoding"
```


---

### Task 4: Baum-Welch learning and restart selection

**Files:**
- Create: `backend/src/genomehmm/hmm/baum_welch.py`
- Test: `backend/tests/test_baum_welch.py`

**Interfaces:**
- Produces: `TrainingConfig`, `TrainingRun(initial_model, model, history, converged)`, `TrainingResult(model, runs, best_index)`, `baum_welch`, `train_with_restarts`, and `label_gc_rich_state`.
- Consumes: `forward_backward`, `DiscreteHMM`, and multiple observation sequences.

- [ ] **Step 1: Write failing learning tests**

Generate six sequences of 400 observations from a fixed two-state ACGT model. Assert normalization, monotone likelihood, restart selection, seed reproducibility, and separate initial-state counts:

```python
config = TrainingConfig(
    max_iterations=40,
    tolerance=1e-6,
    pseudocount=1e-6,
    restarts=3,
    seed=17,
)
result = train_with_restarts(sequences, ("A", "C", "G", "T"), config)
assert len(result.runs) == 3
assert result.best_index == int(np.argmax([run.history[-1] for run in result.runs]))
assert all(np.all(np.diff(run.history) >= -1e-8) for run in result.runs)
assert np.allclose(result.model.pi.sum(), 1.0)
assert np.allclose(result.model.transition.sum(axis=1), 1.0)
assert np.allclose(result.model.emission.sum(axis=1), 1.0)
```

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_baum_welch.py -v`.
Expected: import failure for the training module.

- [ ] **Step 3: Implement the multi-sequence EM update**

For each sequence, sum `gamma[0]` into initial counts, sum xi over time into transition counts, and add every gamma row to the emission column of its observed symbol. Add pseudocounts before normalizing. Record total sequence log-likelihood before every update and after the final update. Stop when non-negative improvement is below tolerance. Raise `FloatingPointError` for non-finite values or a decrease larger than `1e-8`; return `converged=False` at the iteration cap.

- [ ] **Step 4: Implement deterministic initial models and state labeling**

```python
pi = rng.dirichlet(np.array([8.0, 2.0]))
transition = np.vstack([
    rng.dirichlet(np.array([200.0, 1.0])),
    rng.dirichlet(np.array([1.0, 100.0])),
])
emission = np.vstack([
    rng.dirichlet(np.array([3.0, 2.0, 2.0, 3.0])),
    rng.dirichlet(np.array([2.0, 4.0, 4.0, 2.0])),
])
```

Choose the highest final-likelihood run. `label_gc_rich_state` must locate C and G in `model.symbols` and compare their emission sums.

- [ ] **Step 5: Run gates and commit**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_baum_welch.py -v
backend\.venv\Scripts\python -m pytest backend/tests/test_forward_backward.py backend/tests/test_viterbi.py -v
backend\.venv\Scripts\python -m ruff check backend/src backend/tests
backend\.venv\Scripts\python -m mypy backend/src
git add backend/src/genomehmm/hmm/baum_welch.py backend/tests/test_baum_welch.py
git commit -m "feat: add Baum Welch learning with restarts"
```

---

### Task 5: Deterministic UCSC dataset snapshot

**Files:**
- Create: `scripts/fetch_ucsc_dataset.py`
- Create: `data/segments.fasta`
- Create: `data/cpg_islands.bed`
- Create: `data/manifest.json`
- Create: `data/PROVENANCE.md`
- Test: `backend/tests/test_dataset_fetch.py`

**Interfaces:**
- Produces: 120 non-overlapping 5,000-base segments and deterministic metadata.
- Consumes: UCSC `/getData/sequence` and `/getData/track` only when refreshing data.

- [ ] **Step 1: Write failing pure-function tests**

Use a synthetic 10,000-base region and an interval crossing the 5,000-base boundary. Assert two exact IDs, uppercase ACGT, split propagation, and correctly clipped local reference intervals.

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_dataset_fetch.py -v`.
Expected: import failure for `scripts.fetch_ucsc_dataset`.

- [ ] **Step 3: Implement the exact source-region table**

```python
SOURCE_REGIONS = (
    Region("train-a", "chr22", 19_700_000, 19_800_000, "train"),
    Region("train-b", "chr22", 37_800_000, 37_900_000, "train"),
    Region("train-c", "chr22", 41_900_000, 42_000_000, "train"),
    Region("train-d", "chr22", 46_600_000, 46_700_000, "train"),
    Region("validation-a", "chr22", 50_000_000, 50_100_000, "validation"),
    Region("test-a", "chr22", 50_200_000, 50_300_000, "test"),
)
WINDOW_SIZE = 5_000
```

Use standard-library `urllib.request` with user agent `GenomeHMM-Explorer/0.1 educational-project`. Query `genome=hg38`; use track `cpgIslandExt`. Reject non-ACGT sequence data. Write FASTA lines at 80 characters, global half-open BED coordinates, and a JSON manifest containing assembly, sources, request parameters, UTC retrieval timestamp, split, window coordinates, and SHA-256 hashes.

- [ ] **Step 4: Generate and validate the real snapshot**

```powershell
backend\.venv\Scripts\python scripts\fetch_ucsc_dataset.py --output data
backend\.venv\Scripts\python -m pytest backend/tests/test_dataset_fetch.py -v
```

Expected invariants: 120 FASTA records; split counts 80/20/20; every record length 5,000; total bases 600,000; all symbols ACGT; at least one reference interval in validation and test.

- [ ] **Step 5: Document and commit provenance**

`PROVENANCE.md` must list UCSC REST API, GRCh38/hg38, cpgIslandExt, all coordinates, retrieval date, refresh command, and the educational limitation.

```powershell
git add scripts data backend/tests/test_dataset_fetch.py
git commit -m "data: add reproducible chr22 UCSC snapshot"
```

---

### Task 6: Dataset repository and split isolation

**Files:**
- Create: `backend/src/genomehmm/data/__init__.py`
- Create: `backend/src/genomehmm/data/repository.py`
- Test: `backend/tests/test_dataset_repository.py`

**Interfaces:**
- Produces: `Segment`, `ReferenceInterval`, `DatasetRepository.list_segments()`, `get_segment(id)`, `sequences_for_split(split)`, and `reference_intervals(id)`.
- Consumes: FASTA, BED, and manifest from Task 5.

- [ ] **Step 1: Write failing repository tests**

Assert 120 records, 80 training sequences, exact 5,000-base lengths, unknown-ID failure, and translation of global BED intervals to clipped local coordinates. Assert `sequences_for_split("train")` returns only symbol tuples and exposes no labels.

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_dataset_repository.py -v`.
Expected: import failure for the repository.

- [ ] **Step 3: Implement strict parsing**

Use frozen dataclasses. Validate unique IDs, allowed splits, manifest/FASTA coordinate and length agreement, uppercase ACGT, and valid half-open reference bounds. Raise `ValueError` with file and record ID on malformed data.

- [ ] **Step 4: Verify and commit**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_dataset_repository.py backend/tests/test_dataset_fetch.py -v
git add backend/src/genomehmm/data backend/tests/test_dataset_repository.py
git commit -m "feat: add validated genomic dataset repository"
```

---

### Task 7: Region conversion and evaluation metrics

**Files:**
- Create: `backend/src/genomehmm/evaluation/__init__.py`
- Create: `backend/src/genomehmm/evaluation/metrics.py`
- Test: `backend/tests/test_metrics.py`

**Interfaces:**
- Produces: `Interval(start,end)`, `BinaryMetrics(tp,fp,tn,fn,precision,recall,f1)`, `path_to_intervals`, and `evaluate_intervals`.
- Consumes: decoded state path, positive state index, sequence length, and local reference intervals.

- [ ] **Step 1: Write failing boundary tests**

```python
assert path_to_intervals((1, 1, 0, 1), positive_state=1) == (
    Interval(0, 2),
    Interval(3, 4),
)
metrics = evaluate_intervals(4, (Interval(0, 2),), (Interval(1, 3),))
assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (1, 1, 1, 1)
assert metrics.f1 == 0.5
```

Also test paths with no positive state and zero-denominator metrics returning `0.0`.

- [ ] **Step 2: Implement and verify**

Convert intervals to Boolean masks, validate half-open bounds, compute confusion counts, precision, recall, and F1.

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_metrics.py -v
git add backend/src/genomehmm/evaluation backend/tests/test_metrics.py
git commit -m "feat: add GC-rich interval evaluation"
```


---

### Task 8: FastAPI shell and dataset endpoints

**Files:**
- Create: `backend/src/genomehmm/api/__init__.py`
- Create: `backend/src/genomehmm/api/app.py`
- Create: `backend/src/genomehmm/api/dependencies.py`
- Create: `backend/src/genomehmm/api/routes.py`
- Create: `backend/src/genomehmm/api/schemas.py`
- Create: `backend/tests/conftest.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Produces: `create_app(data_dir: Path | None = None)`, `GET /api/health`, `GET /api/dataset/segments`, and `GET /api/dataset/segments/{segment_id}`.
- Consumes: `DatasetRepository`.

- [ ] **Step 1: Write failing endpoint tests**

Use `TestClient`. Assert health returns `{"status":"ok"}`; the list has 120 summaries with ID, split, coordinates, length, GC fraction, and 80-base preview; detail returns the full 5,000 bases; unknown IDs return 404 with `segment not found`.

- [ ] **Step 2: Verify failure**

Run `backend\.venv\Scripts\python -m pytest backend/tests/test_api.py -v`.
Expected: import failure for `create_app`.

- [ ] **Step 3: Implement the app factory and read-only routes**

Default to project-root `data` and allow test injection. Configure CORS only for `http://localhost:5173`. Use one repository dependency per app instance. Define strict Pydantic response schemas, calculate GC fraction from the sequence, and export module-level `app = create_app()` for Uvicorn.

- [ ] **Step 4: Verify and commit**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_api.py -v
backend\.venv\Scripts\python -m ruff check backend/src backend/tests
backend\.venv\Scripts\python -m mypy backend/src
git add backend/src/genomehmm/api backend/tests/conftest.py backend/tests/test_api.py
git commit -m "feat: expose genomic dataset API"
```

---

### Task 9: Training and analysis API contracts

**Files:**
- Modify: `backend/src/genomehmm/api/schemas.py`
- Modify: `backend/src/genomehmm/api/routes.py`
- Modify: `backend/tests/test_api.py`

**Interfaces:**
- Produces: `POST /api/models/train` and `POST /api/models/analyze`.
- Consumes: Tasks 2-7 interfaces.

- [ ] **Step 1: Write failing training endpoint tests**

Lock request constraints:

```text
segment_ids: [] means all train segments
max_iterations: default 50, range 1..200
tolerance: default 1e-6, range 1e-9..1e-2
restarts: default 3, range 1..5
seed: default 42
maximum total training bases: 500,000
```

Assert response fields `initial_parameters`, `parameters`, `history`, `runs`, `converged`, `iterations`, `gc_rich_state`, and `warnings`. Reject validation/test IDs and over-limit requests with 422.

- [ ] **Step 2: Implement strict JSON parameter schemas**

Represent pi, transition, and emission as JSON lists. A Pydantic model validator must construct `DiscreteHMM` with symbols `("A","C","G","T")`, reject invalid distributions, and never normalize user input. Serialize NumPy values to Python floats and integers.

- [ ] **Step 3: Implement and verify training**

Use all training segments for an empty ID list. Return the best run's initial/final parameters and full history plus compact restart summaries. Non-convergence returns 200 with warning `maximum iterations reached`; numerical failure returns 500 with `training failed numerical validation` and no matrices in the error.

- [ ] **Step 4: Write failing analysis endpoint tests**

The request contains `segment_id` and learned parameters. Assert response fields:

```text
sequence, log_likelihood, mean_log_likelihood,
posterior_gc_rich, viterbi_path, viterbi_log_probability,
viterbi_intervals, reference_intervals, metrics, gc_rich_state
```

Posterior/path lengths must be 5,000; intervals are local half-open coordinates. Reject train segments from evaluation.

- [ ] **Step 5: Implement analysis and run backend gate**

Call Forward-Backward without xi, label the GC-rich state, call Viterbi, convert intervals, and evaluate against references. Reject future segments over 5,000 bases.

```powershell
backend\.venv\Scripts\python -m pytest backend/tests/test_api.py -v
backend\.venv\Scripts\python -m pytest backend/tests -v
backend\.venv\Scripts\python -m pytest backend/tests --cov=genomehmm --cov-report=term-missing --cov-fail-under=85
git add backend/src/genomehmm/api backend/tests/test_api.py
git commit -m "feat: expose HMM training and analysis APIs"
```

Expected: full backend suite passes with at least 85 percent coverage.

---

### Task 10: React foundation, API client, and Dataset step

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/theme.ts`
- Create: `frontend/src/api/types.ts`
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/features/dataset/DatasetStep.tsx`
- Create: `frontend/src/test/setup.ts`
- Create: `frontend/src/test/handlers.ts`
- Test: `frontend/tests/app.test.tsx`
- Test: `frontend/tests/dataset-step.test.tsx`

**Interfaces:**
- Produces: API types matching Task 9, `listSegments`, `getSegment`, `trainModel`, `analyzeSegment`, and `DatasetStep` selection callback.
- Consumes: backend JSON through `/api`.

- [ ] **Step 1: Create exact package metadata and failing tests**

```json
{
  "name": "genomehmm-frontend",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc -b && vite build",
    "test": "vitest run",
    "test:watch": "vitest",
    "e2e": "playwright test"
  },
  "dependencies": {
    "@mantine/charts": "9.4.1",
    "@mantine/core": "9.4.1",
    "@mantine/hooks": "9.4.1",
    "@mantine/notifications": "9.4.1",
    "@tabler/icons-react": "3.44.0",
    "react": "19.2.7",
    "react-dom": "19.2.7",
    "recharts": "3.9.2"
  },
  "devDependencies": {
    "@playwright/test": "1.61.1",
    "@testing-library/react": "16.3.2",
    "@testing-library/user-event": "14.6.1",
    "@types/react": "19.2.17",
    "@types/react-dom": "19.2.3",
    "@vitejs/plugin-react": "6.0.3",
    "jsdom": "29.1.1",
    "msw": "2.15.0",
    "typescript": "7.0.2",
    "vite": "8.1.4",
    "vitest": "4.1.10"
  }
}
```

Test rendering three Stepper labels, mocked segment loading, validation selection, coordinates, split, length, GC fraction, and sequence preview.

- [ ] **Step 2: Install and verify failure**

```powershell
cd frontend
$env:npm_config_cache="C:\tmp\genomehmm-npm-cache"
npm install
npm test
```

Expected: missing `App` and `DatasetStep` failures.

- [ ] **Step 3: Implement typed fetch and MSW handlers**

`request<T>` parses JSON, extracts FastAPI `detail` for errors, throws `ApiError(status,message)`, and accepts an AbortSignal. Handlers must return exact Task 9 response shapes. Configure Vitest with `environment: "jsdom"` and `setupFiles: ["./src/test/setup.ts"]`; configure Vite proxy `/api` to `http://127.0.0.1:8000`.

- [ ] **Step 4: Implement approved guided shell and Dataset step**

Use Mantine AppShell, Container, Stepper, Select, Badge, Code, and Skeleton. Keep active step in `App`; disable Training until dataset load succeeds. Show fixed 80-window training summary and group evaluation selector by validation/test. Use the approved navy header, blue Dataset, green Training, and amber Analysis accents.

- [ ] **Step 5: Verify and commit**

```powershell
npm test
npm run build
git add frontend
git commit -m "feat: add guided React dataset experience"
```


---

### Task 11: Baum-Welch Training step and learned matrices

**Files:**
- Create: `frontend/src/components/ParameterTable.tsx`
- Create: `frontend/src/features/training/TrainingStep.tsx`
- Modify: `frontend/src/App.tsx`
- Test: `frontend/tests/training-step.test.tsx`

**Interfaces:**
- Produces: `onTrainingComplete(response: TrainResponse)` and enables Analysis.
- Consumes: `trainModel`, all training IDs, and Task 9 `TrainResponse`.

- [ ] **Step 1: Write failing interaction tests**

Render with MSW. Set iterations 20, tolerance `0.000001`, restarts 2, seed 42, and click `Addestra con Baum-Welch`. Assert request body, loading state, convergence badge, likelihood chart, initial/learned matrix headings, restart summaries, and warning alert.

- [ ] **Step 2: Verify failure**

Run `npm test -- training-step.test.tsx` from `frontend`.
Expected: import failure for `TrainingStep`.

- [ ] **Step 3: Implement controls, chart, and matrices**

Use Mantine NumberInput, Button, Alert, Badge, Table, and LineChart. Defaults match the API; controls disable during requests. Plot the best run history and list every restart final likelihood. `ParameterTable` labels pi, transition rows/columns, and A/C/G/T emission columns; display four decimals but retain full precision in state.

- [ ] **Step 4: Implement explicit error semantics**

An API error preserves inputs and disables Analysis. A valid non-converged response shows amber warning and permits Analysis. A numerical error never stores parameters.

- [ ] **Step 5: Verify and commit**

```powershell
npm test -- training-step.test.tsx
npm test
npm run build
git add frontend/src/components/ParameterTable.tsx frontend/src/features/training frontend/src/App.tsx frontend/tests/training-step.test.tsx
git commit -m "feat: visualize Baum Welch training"
```

---

### Task 12: Forward, posterior, and Viterbi Analysis step

**Files:**
- Create: `frontend/src/components/GenomeTracks.tsx`
- Create: `frontend/src/features/analysis/AnalysisStep.tsx`
- Modify: `frontend/src/App.tsx`
- Test: `frontend/tests/analysis-step.test.tsx`

**Interfaces:**
- Produces: likelihood cards, efficient SVG tracks, metrics, and teaching copy.
- Consumes: selected evaluation segment, learned parameters, and `AnalyzeResponse`.

- [ ] **Step 1: Write failing analysis tests**

Mock a 5,000-position response. Assert total/mean log-likelihood, Viterbi log-probability, GC-rich state, precision, recall, F1, confusion counts, and labels `Posterior GC-rich`, `Viterbi`, `UCSC CpG`. Unit-test `downsample(values,800)` for max length 800 and constant-mean preservation.

- [ ] **Step 2: Verify failure**

Run `npm test -- analysis-step.test.tsx`.
Expected: missing AnalysisStep and GenomeTracks.

- [ ] **Step 3: Implement efficient SVG tracks**

Do not render 5,000 DOM nodes. Downsample posterior values to at most 800 chunk averages and render one polyline. Render predicted/reference intervals as rectangles in `viewBox="0 0 1000 140"` with:

```typescript
const x = (interval.start / length) * 1000;
const width = ((interval.end - interval.start) / length) * 1000;
```

Use green for Viterbi, amber for UCSC, and clear labels/legend outside the SVG.

- [ ] **Step 4: Implement analysis cards and exact teaching copy**

Use metric cards and a 2x2 confusion table. Include:

```text
Forward somma la massa di tutti i cammini e produce la likelihood.
Forward-Backward combina passato e futuro per stimare la probabilita locale degli stati.
Viterbi usa il massimo e restituisce un unico cammino globale.
```

Show a limitation alert: the two-state model detects GC-rich composition and does not directly model CG dinucleotides.

- [ ] **Step 5: Verify responsive layout and commit**

```powershell
npm test -- analysis-step.test.tsx
npm test
npm run build
```

Inspect 1440x900, 1024x768, and 390x844. Expected: no page-level horizontal overflow; only the genomic track card may scroll.

```powershell
git add frontend/src/components/GenomeTracks.tsx frontend/src/features/analysis frontend/src/App.tsx frontend/tests/analysis-step.test.tsx
git commit -m "feat: add Forward and Viterbi analysis view"
```

---

### Task 13: End-to-end workflow, documentation, and final gate

**Files:**
- Create: `frontend/playwright.config.ts`
- Create: `frontend/e2e/guided-flow.spec.ts`
- Create: `README.md`
- Modify: `.gitignore`

**Interfaces:**
- Produces: reproducible full-system verification and student-facing documentation.
- Consumes: completed backend, checked-in data, and frontend.

- [ ] **Step 1: Write the failing Playwright journey**

The journey must open the app, confirm 80 training and 40 evaluation windows, open Training, run 3 iterations/1 restart/seed 42, verify matrices/history, continue to Analysis, choose a test segment, run analysis, verify three tracks and F1, and capture a final artifact screenshot.

- [ ] **Step 2: Verify failure**

```powershell
cd frontend
npx playwright install chromium
npm run e2e
```

Expected: missing Playwright server configuration.

- [ ] **Step 3: Configure real backend and frontend servers**

Use Playwright `webServer` entries:

```text
..\backend\.venv\Scripts\python -m uvicorn genomehmm.api.app:app --host 127.0.0.1 --port 8000
npm run dev -- --host 127.0.0.1 --port 5173
```

Set baseURL `http://127.0.0.1:5173`, local retries 0, and trace `retain-on-failure`.

- [ ] **Step 4: Write README and five-minute exam script**

Document purpose, algorithm mapping, architecture, dataset provenance, biological limitation, Windows setup, backend/frontend tests, dataset refresh, and a five-minute demo. State that normal app use is offline after dependencies are installed.

- [ ] **Step 5: Run the complete verification suite**

```powershell
backend\.venv\Scripts\python -m pytest backend/tests -v
backend\.venv\Scripts\python -m pytest backend/tests --cov=genomehmm --cov-report=term-missing --cov-fail-under=85
backend\.venv\Scripts\python -m ruff check backend/src backend/tests scripts
backend\.venv\Scripts\python -m mypy backend/src
cd frontend
npm test
npm run build
npm run e2e
```

Expected: all tests pass, backend coverage is at least 85 percent, static checks are clean, production build succeeds, and Playwright passes.

- [ ] **Step 6: Perform manual acceptance checks**

Verify the nine approved criteria: offline snapshot; three from-scratch algorithms; slide numeric results; two-state GRCh38 training; likelihood/posterior/Viterbi UI; CpG isolation from training; explicit errors; passing suites; documented biological limits.

- [ ] **Step 7: Commit finished project**

```powershell
git add README.md .gitignore frontend/playwright.config.ts frontend/e2e
git commit -m "test: verify complete GenomeHMM guided workflow"
git status --short
```

Expected: `git status --short` has no output.

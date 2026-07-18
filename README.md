# GenomeHMM Explorer

GenomeHMM Explorer e' un laboratorio didattico full-stack per osservare una Hidden
Markov Model discreta a due stati su DNA umano reale. Addestra il modello senza
etichette su 80 finestre di `chr22`, poi analizza 40 finestre separate di
validation/test. Il progetto non e' uno strumento clinico.

## Dalle slide all'app

| Problema nelle slide | Algoritmo implementato da zero | Risultato mostrato |
| --- | --- | --- |
| Likelihood: quanto e' plausibile la sequenza? | Forward in log-spazio | log-likelihood totale e media |
| Decoding: qual e' il cammino nascosto migliore? | Viterbi in log-spazio | cammino e intervalli GC-rich |
| Learning: come si apprendono i parametri? | Baum-Welch (EM) | storia della likelihood, `pi`, transizioni ed emissioni |

Forward-Backward calcola anche le posteriori locali e le quantita' `gamma` e
`xi` usate nell'E-step di Baum-Welch. I test numerici riproducono l'esempio
Hot/Cold delle slide: likelihood `0.026264` e cammino Viterbi `H-H-H`.

## Architettura

- `backend/src/genomehmm/hmm`: modello, Forward-Backward, Viterbi e Baum-Welch
  in Python/NumPy, senza librerie HMM esterne.
- `backend/src/genomehmm/api`: API stateless FastAPI per dataset, training e
  analisi.
- `frontend/src`: interfaccia React/Mantine guidata in tre passaggi: Dataset,
  Training e Analisi.
- `data`: snapshot versionato; `scripts/fetch_ucsc_dataset.py` lo rigenera.
- `frontend/e2e`: un happy path Playwright Chromium sul backend e frontend
  reali.

Il frontend inoltra `/api` a `http://127.0.0.1:8000`. Il modello appreso
resta nel browser e viene inviato all'API per l'analisi: il servizio non conserva
sessioni.

## Dataset, provenienza e separazione CpG

Lo snapshot incluso proviene dalla UCSC Genome Browser REST API, assemblaggio
umano GRCh38/hg38, cromosoma 22. Contiene 120 finestre non sovrapposte da 5.000
basi: 80 di training, 20 di validation e 20 di test. Data, coordinate, richieste
e hash SHA-256 sono registrati in `data/manifest.json` e
`data/PROVENANCE.md`.

Le annotazioni `cpgIslandExt` sono scaricate soltanto per validation e test.
Il training legge esclusivamente sequenze A/C/G/T: le CpG non sono etichette e
non influenzano Baum-Welch. In analisi servono solo come riferimento indicativo
per precisione, recall, F1 e matrice di confusione.

## Limite biologico

Lo stato chiamato `GC_RICH` e' quello con la maggiore
`P(C) + P(G)`. Una HMM a due stati con emissioni su singoli nucleotidi rileva
soprattutto differenze di composizione GC e non modella direttamente il
dinucleotide CG. Quindi l'app non riconosce in modo definitivo le CpG island e
non sostituisce metodi bioinformatici specifici.

## Setup su Windows

Prerequisiti: Python 3.12 e Node.js 20.19+ (oppure 22.12+).

Il modo più semplice per avviare il progetto è utilizzare lo script PowerShell `run.ps1` fornito nella radice del repository. Lo script verificherà le dipendenze, offrirà di installarle se mancano, e avvierà sia il backend che il frontend in due finestre PowerShell separate:

```powershell
.\run.ps1
```

In alternativa, per l'installazione e l'avvio manuale da PowerShell nella radice del repository:

```powershell
# Creazione venv e installazione dipendenze backend
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -e "backend[dev]"

# Installazione dipendenze frontend
cd frontend
npm ci
npx playwright install chromium
cd ..
```

Avviare due terminali dalla radice:

```powershell
# Terminale 1 (Backend)
backend\.venv\Scripts\python -m uvicorn genomehmm.api.app:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminale 2 (Frontend)
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Aprire `http://127.0.0.1:5173`.

Dopo l'installazione delle dipendenze, il normale uso dell'app e' offline: usa
solo lo snapshot gia' incluso e non contatta UCSC. Il refresh del dataset e una
nuova installazione delle dipendenze richiedono invece la rete.

## Refresh del dataset

Il comando seguente sostituisce lo snapshot usando le API UCSC e quindi richiede
accesso Internet:

```powershell
backend\.venv\Scripts\python scripts\fetch_ucsc_dataset.py --output data
```

Prima di accettare il nuovo snapshot, controllare le modifiche a manifest,
provenienza, FASTA e BED e rieseguire i test.

## Verifica

Dalla radice:

```powershell
backend\.venv\Scripts\python -m pytest backend/tests -v
backend\.venv\Scripts\python -m mypy backend/src
cd frontend
npm test
npm run build
npm run e2e
```

`npm run e2e` avvia automaticamente backend e frontend reali, esegue un solo
happy path Chromium e salva lo screenshot finale in
`frontend/test-results/genomehmm-final.png`. Report, trace e screenshot di
errore sono artefatti locali ignorati da Git.

Se gli strumenti opzionali sono installati, il controllo esteso e':

```powershell
backend\.venv\Scripts\python -m pytest backend/tests --cov=genomehmm --cov-report=term-missing --cov-fail-under=85
backend\.venv\Scripts\python -m ruff check backend/src backend/tests scripts
```

## Uso guidato

1. In Dataset verificare le 80 finestre di training e scegliere una finestra
   test.
2. In Training impostare iterazioni, restart e seed, quindi avviare Baum-Welch.
3. Controllare crescita della likelihood e matrici iniziali/apprese.
4. In Analisi confrontare likelihood Forward, posteriori Forward-Backward,
   intervalli Viterbi e riferimento UCSC; leggere F1 con il limite biologico.

## Scaletta demo d'esame (5 minuti)

- **0:00-0:40 - Obiettivo.** Presentare HMM a due stati, osservazioni A/C/G/T e
  distinzione tra likelihood, decoding e learning.
- **0:40-1:20 - Dataset.** Mostrare GRCh38/chr22, 80 finestre di training e 40
  di evaluation; scegliere `test-a-0001` e sottolineare l'isolamento CpG.
- **1:20-2:40 - Training.** Usare 3 iterazioni, 1 restart e seed 42; spiegare
  Baum-Welch, storia della likelihood e matrici apprese.
- **2:40-4:15 - Analisi.** Mostrare likelihood Forward, posteriori locali,
  cammino/intervalli Viterbi, tre tracce allineate e F1 rispetto a UCSC.
- **4:15-5:00 - Conclusione.** Citare regressioni numeriche delle slide,
  riproducibilita'/offline e limite: GC-rich non equivale a CpG island.

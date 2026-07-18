# GenomeHMM Explorer - Design

**Data:** 14 luglio 2026  
**Stato:** approvato dall'utente  
**Fonte didattica:** `hmm2.pdf`, con particolare attenzione ai tre problemi fondamentali delle HMM: likelihood, decoding e learning.

## 1. Obiettivo

Realizzare un piccolo progetto didattico full-stack che applichi in modo esplicito e verificabile gli algoritmi Forward/Backward, Viterbi e Baum-Welch a sequenze genomiche reali composte dai simboli `A`, `C`, `G` e `T`.

L'applicazione, chiamata **GenomeHMM Explorer**, usera' una HMM discreta a due stati nascosti:

- `BACKGROUND`: regione con composizione nucleotidica ordinaria;
- `GC_RICH`: regione con maggiore probabilita' di emettere `C` e `G`.

Il modello verra' addestrato senza etichette. Dopo il training, lo stato con il valore maggiore di `P(C) + P(G)` verra' identificato come `GC_RICH`. Annotazioni CpG reali saranno usate esclusivamente per una valutazione indicativa e non come supervisione.

## 2. Obiettivi didattici

Il progetto deve rendere visibili le differenze tra i tre problemi trattati nelle slide:

1. **Likelihood:** Forward calcola quanto una sequenza sia plausibile per il modello.
2. **Decoding:** Viterbi ricostruisce il percorso nascosto globalmente piu' probabile.
3. **Learning:** Baum-Welch apprende distribuzione iniziale, transizioni ed emissioni da sequenze non etichettate.

Forward-Backward fornira' inoltre le posteriori locali e le quantita' `gamma` e `xi` necessarie a Baum-Welch.

## 3. Ambito e non-obiettivi

### Incluso

- Implementazione degli algoritmi da zero con Python e NumPy.
- Backend FastAPI stateless.
- Frontend React, TypeScript e Mantine.
- Dataset locale, reale, versionato e utilizzabile offline.
- Percorso guidato in tre fasi: Dataset, Training, Analisi.
- Test numerici, unitari, API e del flusso frontend.

### Escluso

- Database, autenticazione e account utente.
- Download di dati UCSC durante il normale utilizzo dell'app.
- Generalizzazione a emissioni gaussiane o alfabeti diversi da `A/C/G/T`.
- Interpretazione clinica dei risultati.
- Riconoscimento biologico completo delle CpG island: il modello a due stati e' un rilevatore didattico di regioni GC-rich.

## 4. Dataset

Il dataset sara' uno snapshot riproducibile di segmenti del cromosoma 22 dell'assemblaggio umano GRCh38. Le sequenze e le annotazioni saranno ottenute dalle interfacce ufficiali UCSC e salvate nel progetto.

Formato previsto:

- `segments.fasta`: sequenze genomiche;
- `cpg_islands.bed`: intervalli CpG annotati;
- `manifest.json`: provenienza, assemblaggio, coordinate, split e data di acquisizione.

Il manifest assegnera' ogni segmento a `train`, `validation` o `test`. Le annotazioni non saranno lette dal codice di training. Per la visualizzazione saranno usate finestre fino a 5.000 nucleotidi; Baum-Welch potra' aggregare statistiche attese su piu' sequenze, reimpostando la distribuzione iniziale per ogni sequenza.

## 5. Modello HMM

Il modello discreto sara' definito da `lambda = (A, B, pi)`:

- `pi`: vettore iniziale di dimensione 2;
- `A`: matrice di transizione `2 x 2`;
- `B`: matrice di emissione `2 x 4` nell'ordine `A, C, G, T`.

Ogni distribuzione dovra' contenere valori finiti e non negativi e avere somma unitaria entro una tolleranza numerica. La classe del modello sara' indipendente dall'API e dal dataset.

## 6. Algoritmi

### Forward/Backward

Il calcolo avverra' in log-spazio tramite una funzione `logsumexp` implementata nel progetto. L'output comprendera':

- log-likelihood totale;
- log-likelihood media per nucleotide;
- matrici log-alpha e log-beta;
- posteriori `gamma`;
- posteriori di transizione `xi` quando richieste dal training.

### Viterbi

Viterbi usera' lo stesso modello in log-spazio, sostituendo la somma con il massimo e conservando i backpointer. Restituira' percorso, punteggio logaritmico e intervalli contigui assegnati allo stato `GC_RICH`.

### Baum-Welch

Baum-Welch supportera' piu' sequenze, sommera' i conteggi attesi dell'E-step e normalizzera' le distribuzioni nel M-step. Usera':

- smoothing pseudocount minimo contro probabilita' nulle;
- massimo numero di iterazioni;
- tolleranza sulla variazione di log-likelihood;
- seed riproducibile;
- tre restart predefiniti, conservando il modello con likelihood finale maggiore.

La cronologia della likelihood sara' registrata. Una diminuzione superiore alla tolleranza numerica produrra' un errore interno; il raggiungimento del limite di iterazioni produrra' invece un risultato valido con warning di mancata convergenza.

## 7. Architettura

### Backend

Componenti principali:

- `hmm/model.py`: parametri, mapping dei simboli e validazione;
- `hmm/numerics.py`: `logsumexp` e utility numeriche;
- `hmm/forward_backward.py`;
- `hmm/viterbi.py`;
- `hmm/baum_welch.py`;
- `data/repository.py`: lettura FASTA, BED e manifest;
- `evaluation/metrics.py`;
- `api/`: endpoint e schemi Pydantic.

### Frontend

React con TypeScript e Mantine. Lo stato della sessione rimarra' nel browser: nessun modello verra' persistito sul server.

Componenti principali:

- stepper del percorso guidato;
- selettore dei segmenti;
- riepilogo del dataset;
- controlli del training;
- grafico di convergenza;
- tabelle delle matrici iniziali e apprese;
- tracce genomiche allineate;
- schede delle metriche e matrice di confusione;
- spiegazioni contestuali collegate alle slide.

## 8. API e flusso dati

### `GET /api/dataset/segments`

Restituisce metadati dei segmenti disponibili, split, coordinate, lunghezza, percentuale GC e una breve anteprima iniziale. La sequenza completa viene restituita solo per il segmento richiesto nell'analisi.

### `POST /api/models/train`

Input: segmenti di training, massimo numero di iterazioni, tolleranza, seed e numero di restart.  
Output: parametri appresi, cronologia della likelihood, convergenza, iterazioni e warning.

### `POST /api/models/analyze`

Input: parametri del modello e identificatore di un segmento di validation/test.  
Output: likelihood, posteriori GC-rich, percorso Viterbi, intervalli previsti, annotazioni di riferimento e metriche.

Il frontend conservera' i parametri restituiti dal training e li inviera' esplicitamente all'endpoint di analisi. Questo mantiene il backend stateless e rende il flusso facile da osservare.

## 9. Esperienza utente

Il layout approvato e' **A - Percorso guidato**.

### Passo 1: Dataset

- scelta di un segmento predefinito;
- coordinate, lunghezza, split e percentuale GC;
- anteprima della sequenza;
- distinzione visiva tra training e test.

### Passo 2: Training

- controlli essenziali con valori predefiniti sicuri;
- avvio di Baum-Welch;
- grafico della likelihood per iterazione;
- confronto tra parametri iniziali e finali;
- stato di convergenza e warning.

### Passo 3: Analisi

- likelihood totale e normalizzata;
- traccia delle posteriori Forward-Backward;
- traccia del percorso Viterbi;
- traccia delle annotazioni UCSC;
- precision, recall, F1 e matrice di confusione;
- spiegazioni concise del significato degli output.

## 10. Errori e limiti operativi

Saranno rifiutati con messaggi comprensibili:

- sequenze vuote;
- simboli diversi da `A/C/G/T`;
- distribuzioni non finite, negative o non normalizzate;
- segmenti o split inesistenti;
- parametri di training fuori dai limiti accettati;
- richieste di analisi troppo grandi per la visualizzazione.

Il training avra' limiti espliciti su lunghezza totale, iterazioni e restart per evitare richieste eccessive. L'applicazione distinguera' gli errori bloccanti dai warning di mancata convergenza.

## 11. Verifica e test

### Test matematici

- Esempio delle slide Hot/Cold: likelihood `0.026264`, percorso Viterbi `H-H-H` e posteriori attese.
- Confronto di Forward con enumerazione completa dei cammini per sequenze minuscole.
- Confronto di Viterbi con il massimo ottenuto per enumerazione.
- Verifica della relazione tra alpha, beta, gamma e likelihood.

### Test del learning

- matrici normalizzate dopo ogni M-step;
- likelihood non decrescente entro la tolleranza;
- riproducibilita' a seed fissato;
- recupero qualitativo di due regimi su sequenze sintetiche;
- scelta del restart con likelihood migliore.

### Test applicativi

- test degli endpoint FastAPI, inclusi input non validi;
- test dei componenti React principali;
- test end-to-end del percorso Dataset -> Training -> Analisi;
- verifica manuale del layout desktop e responsive.

## 12. Criteri di accettazione

Il progetto e' completo quando:

1. funziona offline con il dataset incluso;
2. implementa da zero i tre algoritmi richiesti;
3. riproduce i risultati numerici delle slide;
4. addestra un modello a due stati su dati GRCh38;
5. mostra likelihood, posteriori e percorso Viterbi nella UI;
6. confronta le regioni previste con annotazioni CpG senza usarle nel training;
7. gestisce input e mancata convergenza in modo esplicito;
8. supera i test backend, frontend ed end-to-end;
9. documenta avvio, modello, dataset e limiti biologici.

## 13. Limite interpretativo

Una HMM a due stati con emissioni sui singoli nucleotidi apprende soprattutto differenze di composizione GC. Non modella direttamente la frequenza dei dinucleotidi `CG` e non sostituisce i metodi bioinformatici specifici per le CpG island. Il confronto con le annotazioni UCSC serve come dimostrazione didattica e misura indicativa. Una futura estensione potrebbe usare una HMM a otto stati o emissioni basate sui dinucleotidi, ma non rientra in questo progetto.

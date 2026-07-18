import "katex/dist/katex.min.css";
import {
  Accordion,
  Alert,
  Anchor,
  Box,
  Code,
  Group,
  Paper,
  Stack,
  Text,
  Title,
  useMantineTheme,
} from "@mantine/core";
import { IconBook, IconInfoCircle } from "@tabler/icons-react";
import katex from "katex";
import type { ReactNode } from "react";

function inlineMath(latex: string): { __html: string } {
  return { __html: katex.renderToString(latex, { displayMode: false, throwOnError: false }) };
}

function displayMath(latex: string): { __html: string } {
  return { __html: katex.renderToString(latex, { displayMode: true, throwOnError: false }) };
}

function InlineMath({ math }: { math: string }) {
  return <span dangerouslySetInnerHTML={inlineMath(math)} />;
}

function DisplayMath({ math }: { math: string }) {
  return <div dangerouslySetInnerHTML={displayMath(math)} />;
}

type Block =
  | { t: "text"; v: string }
  | { t: "m"; v: string }
  | { t: "M"; v: string }
  | { t: "code"; v: string };

interface Section {
  sub?: string;
  body: Block[];
}

interface Chapter {
  id: string;
  label: string;
  title: string;
  sections: Section[];
}

function parseText(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const re = /\$(.+?)\$/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    parts.push(<InlineMath key={parts.length} math={m[1]} />);
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

const chapters: Chapter[] = [
  {
    id: "intro",
    label: "1. Cos'\u00e8 un HMM",
    title: "Hidden Markov Model \u2014 definizione formale",
    sections: [
      {
        sub: "La struttura",
        body: [
          { t: "text", v: "Un HMM discreto \u00e8 una tupla $\\lambda = (S, V, A, B, \\pi)$ dove:" },
          { t: "text", v: "$\\bullet$ $S = \\{s_1, \\dots, s_N\\}$ \u2014 insieme finito degli stati nascosti" },
          { t: "text", v: "$\\bullet$ $V = \\{v_1, \\dots, v_M\\}$ \u2014 alfabeto delle osservazioni" },
          { t: "text", v: "$\\bullet$ $A = [a_{ij}]$ \u2014 matrice di transizione $N \\times N$, $a_{ij} = P(Q_{t+1}=s_j \\mid Q_t=s_i)$" },
          { t: "text", v: "$\\bullet$ $B = [b_j(k)]$ \u2014 matrice di emissione $N \\times M$, $b_j(k) = P(O_t=v_k \\mid Q_t=s_j)$" },
          { t: "text", v: "$\\bullet$ $\\pi = (\\pi_i)$ \u2014 distribuzione iniziale, $\\pi_i = P(Q_1=s_i)$" },
        ],
      },
      {
        sub: "Le due assunzioni fondamentali",
        body: [
          { t: "text", v: "1. Propriet\u00e0 di Markov del 1\u00b0 ordine: $P(Q_t \\mid Q_{1:t-1}, O_{1:t-1}) = P(Q_t \\mid Q_{t-1})$" },
          { t: "text", v: "2. Output Independence: $P(O_t \\mid Q_{1:T}, O_{1:t-1}, O_{t+1:T}) = P(O_t \\mid Q_t)$" },
        ],
      },
      {
        sub: "Probabilit\u00e0 congiunta",
        body: [
          { t: "text", v: "La probabilit\u00e0 di una sequenza completa:" },
          { t: "M", v: "P(o, q \\mid \\lambda) = \\pi_{q_1} b_{q_1}(o_1) \\prod_{t=2}^{T} a_{q_{t-1},q_t} b_{q_t}(o_t)" },
        ],
      },
      {
        sub: "In questo progetto",
        body: [
          { t: "text", v: "Abbiamo $N=2$ stati (GC-rich e background) e $M=4$ simboli (A, C, G, T). Le 120 finestre di 5.000 basi dal cromosoma 22 umano (GRCh38/hg38) sono le sequenze osservate. Il modello impara a distinguere regioni a diversa composizione GC senza mai vedere etichette." },
        ],
      },
    ],
  },
  {
    id: "forward",
    label: "2. Forward",
    title: "Algoritmo Forward \u2014 Evaluation",
    sections: [
      {
        sub: "Problema",
        body: [
          { t: "text", v: "Dati $\\lambda$ e $o=(o_1,\\dots,o_T)$, calcolare $P(o \\mid \\lambda)$ \u2014 la likelihood dei dati sotto il modello." },
        ],
      },
      {
        sub: "Variabile forward",
        body: [
          { t: "M", v: "\\alpha_t(i) = P(o_1, \\dots, o_t, Q_t = s_i \\mid \\lambda)" },
          { t: "text", v: "Probabilit\u00e0 congiunta del prefisso e dello stato $s_i$ al tempo $t$." },
        ],
      },
      {
        sub: "Ricorsione",
        body: [
          { t: "text", v: "Inizializzazione: $\\alpha_1(i) = \\pi_i \\cdot b_i(o_1)$" },
          { t: "text", v: "Induzione: $\\alpha_{t+1}(j) = \\bigl[\\sum_i \\alpha_t(i) \\, a_{ij}\\bigr] \\, b_j(o_{t+1})$" },
          { t: "text", v: "Terminazione: $P(o \\mid \\lambda) = \\sum_i \\alpha_T(i)$" },
          { t: "text", v: "Complessit\u00e0 $O(N^2 T)$ \u2014 da esponenziale $O(N^T)$ a quadratico." },
        ],
      },
      {
        sub: "Implementazione (log-space)",
        body: [
          { t: "code", v: "# forward_backward.py:38-43\nlog_alpha[0] = log_pi + log_emission[:, encoded[0]]\nfor time in range(1, sequence_length):\n    log_alpha[time] = log_emission[:, encoded[time]] + logsumexp(\n        log_alpha[time - 1, :, np.newaxis] + log_transition, axis=0,\n    )\nlog_likelihood = float(logsumexp(log_alpha[-1]))" },
        ],
      },
      {
        sub: "Sul nostro dataset",
        body: [
          { t: "text", v: "Il Forward calcola la log-likelihood di 5.000 basi di DNA. La card \u201cLog-likelihood media per base\u201d normalizza per la lunghezza." },
        ],
      },
    ],
  },
  {
    id: "backward",
    label: "3. Backward",
    title: "Algoritmo Backward \u2014 il duale temporale",
    sections: [
      {
        sub: "Variabile backward",
        body: [
          { t: "M", v: "\\beta_t(i) = P(o_{t+1}, \\dots, o_T \\mid Q_t = s_i, \\lambda)" },
          { t: "text", v: "Probabilit\u00e0 del suffisso futuro dato lo stato $s_i$ al tempo $t$." },
        ],
      },
      {
        sub: "Ricorsione",
        body: [
          { t: "text", v: "Inizializzazione: $\\beta_T(i) = 1$" },
          { t: "text", v: "Induzione: $\\beta_t(i) = \\sum_j a_{ij} \\, b_j(o_{t+1}) \\, \\beta_{t+1}(j)$" },
          { t: "text", v: "Verifica: $P(o \\mid \\lambda) = \\sum_i \\pi_i \\, b_i(o_1) \\, \\beta_1(i)$ \u2014 stesso risultato del Forward." },
        ],
      },
      {
        sub: "Implementazione",
        body: [
          { t: "code", v: "# forward_backward.py:45-52\nlog_beta[-1] = 0.0\nfor time in range(sequence_length - 2, -1, -1):\n    log_beta[time] = logsumexp(\n        log_transition + log_emission[:, encoded[time + 1]][np.newaxis, :]\n        + log_beta[time + 1, np.newaxis, :], axis=1,\n    )" },
        ],
      },
      {
        sub: "Relazione fondamentale",
        body: [
          { t: "M", v: "\\alpha_t(i) \\, \\beta_t(i) = P(o, Q_t = s_i \\mid \\lambda)" },
          { t: "text", v: "Da cui si ricava $\\gamma_t(i) = P(Q_t = s_i \\mid o, \\lambda)$, la probabilit\u00e0 a posteriori di ogni stato, usata da Baum-Welch." },
        ],
      },
    ],
  },
  {
    id: "viterbi",
    label: "4. Viterbi",
    title: "Algoritmo di Viterbi \u2014 Decoding",
    sections: [
      {
        sub: "Problema",
        body: [
          { t: "text", v: "Trovare $q^* = \\arg\\max_q P(o, q \\mid \\lambda)$ \u2014 la sequenza di stati globalmente pi\u00f9 probabile." },
        ],
      },
      {
        sub: "Variabili",
        body: [
          { t: "text", v: "Viterbi: $\\delta_t(i) = \\max_{q_1\\dots q_{t-1}} P(q_1\\dots q_{t-1}, Q_t = s_i, o_1\\dots o_t \\mid \\lambda)$" },
          { t: "text", v: "Backpointer: $\\psi_t(i) = \\arg\\max_j \\delta_{t-1}(j) \\, a_{ji}$" },
        ],
      },
      {
        sub: "Ricorsione",
        body: [
          { t: "text", v: "Inizializzazione: $\\delta_1(i) = \\pi_i \\, b_i(o_1), \\; \\psi_1(i) = 0$" },
          { t: "text", v: "Induzione: $\\delta_{t+1}(i) = [\\max_j \\delta_t(j) \\, a_{ji}] \\, b_i(o_{t+1})$" },
          { t: "text", v: "Backtracking: $q^*_t = \\psi_{t+1}(q^*_{t+1})$" },
          { t: "text", v: "Complessit\u00e0 $O(N^2 T)$ \u2014 identica al Forward." },
        ],
      },
      {
        sub: "Implementazione",
        body: [
          { t: "code", v: "# viterbi.py:30-47\nlog_delta[0] = log_pi + log_emission[:, encoded[0]]\nbackpointers[0] = 0\nfor time in range(1, sequence_length):\n    predecessor_scores = log_delta[time - 1, :, np.newaxis] + log_transition\n    backpointers[time] = np.argmax(predecessor_scores, axis=0)\n    log_delta[time] = (predecessor_scores[backpointers[time], state_indices]\n                       + log_emission[:, encoded[time]])\nfinal_state = int(np.argmax(log_delta[-1]))\npath = [final_state]\nfor time in range(sequence_length - 1, 0, -1):\n    path.append(int(backpointers[time, path[-1]]))\npath.reverse()" },
        ],
      },
      {
        sub: "Sul nostro dataset",
        body: [
          { t: "text", v: "Viterbi decodifica, base per base, se il nucleotide \u00e8 GC-rich o background. L'app mostra la traccia a colori e gli intervalli GC-rich. Confronto con CpG island UCSC: precision, recall, $F_1$." },
        ],
      },
    ],
  },
  {
    id: "baumwelch",
    label: "5. Baum-Welch",
    title: "Algoritmo di Baum-Welch (EM) \u2014 Learning",
    sections: [
      {
        sub: "Problema",
        body: [
          { t: "text", v: "Stimare $\\lambda = (A, B, \\pi)$ che massimizza $\\prod_k P(o^{(k)} \\mid \\lambda)$. Non si risolve in forma chiusa (logaritmo di somma)." },
        ],
      },
      {
        sub: "Strategia EM",
        body: [
          { t: "text", v: "1. Inizializza $\\lambda^{(0)}$" },
          { t: "text", v: "2. E-step: calcola $\\gamma_t(i) = P(Q_t = s_i \\mid o, \\lambda)$ e $\\xi_t(i,j) = P(Q_t = s_i, Q_{t+1} = s_j \\mid o, \\lambda)$" },
          { t: "text", v: "3. M-step: aggiorna parametri con conteggi attesi" },
          { t: "text", v: "4. Itera finch\u00e9 $\\log P(o \\mid \\lambda)$ converge" },
        ],
      },
      {
        sub: "E-step",
        body: [
          { t: "M", v: "\\gamma_t(i) = \\frac{\\alpha_t(i) \\, \\beta_t(i)}{P(o \\mid \\lambda)}" },
          { t: "M", v: "\\xi_t(i,j) = \\frac{\\alpha_t(i) \\, a_{ij} \\, b_j(o_{t+1}) \\, \\beta_{t+1}(j)}{P(o \\mid \\lambda)}" },
        ],
      },
      {
        sub: "M-step",
        body: [
          { t: "M", v: "\\hat{\\pi}_i = \\gamma_1(i)" },
          { t: "M", v: "\\hat{a}_{ij} = \\frac{\\sum_t \\xi_t(i,j)}{\\sum_t \\gamma_t(i)}" },
          { t: "M", v: "\\hat{b}_j(k) = \\frac{\\sum_{t: o_t = v_k} \\gamma_t(j)}{\\sum_t \\gamma_t(j)}" },
        ],
      },
      {
        sub: "Implementazione",
        body: [
          { t: "code", v: "# baum_welch.py -- E-step (expectation_counts, righe 75-111)\n# Forward-Backward su ogni sequenza -> accumula gamma e xi\n\n# M-step (righe 146-151)\nmodel = DiscreteHMM(\n    pi=normalize(initial_counts),\n    transition=normalize(transition_counts, axis=1),\n    emission=normalize(emission_counts, axis=1),\n    symbols=model.symbols,\n)\n\n# Loop EM (righe 139-162)\nfor _ in range(max_iterations):\n    likelihood, init, trans, emis = expectation_counts(model, seqs)\n    model = DiscreteHMM(pi=normalize(...), transition=normalize(...), ...)\n    new_likelihood = total_log_likelihood(model, sequences)\n    if improvement < tolerance: converged" },
        ],
      },
      {
        sub: "Sul nostro dataset",
        body: [
          { t: "text", v: "Baum-Welch su 80 finestre (400k basi) da chr22. max_iterations 1-200, restart 1-5 con seed. Inizializzazione Dirichlet per mitigare massimi locali. Identifica stato GC-rich come $\\arg\\max_s [P_s(C) + P_s(G)]$." },
        ],
      },
    ],
  },
  {
    id: "logspace",
    label: "6. Log-space & logsumexp",
    title: "Numeri piccoli, spazio logaritmico",
    sections: [
      {
        sub: "Underflow",
        body: [
          { t: "text", v: "Le probabilit\u00e0 HMM sono prodotti di molti fattori $< 1$. Per $T = 5.000$, underflow in doppia precisione." },
        ],
      },
      {
        sub: "Log-space",
        body: [
          { t: "text", v: "I prodotti diventano somme: $\\log P(o, q \\mid \\lambda) = \\log \\pi + \\log b(o_1) + \\log a + \\cdots$" },
          { t: "text", v: "Ma serve sommare probabilit\u00e0 ($\\sum_i \\alpha_t(i) \\, a_{ij}$). Come? logsumexp." },
        ],
      },
      {
        sub: "logsumexp",
        body: [
          { t: "M", v: "\\log(e^a + e^b) = \\max(a,b) + \\log(1 + e^{-|a-b|})" },
          { t: "M", v: "\\log \\sum_i e^{x_i} = \\max(x) + \\log \\sum_i e^{x_i - \\max(x)}" },
        ],
      },
      {
        sub: "Implementazione",
        body: [
          { t: "code", v: "# numerics.py:9-22\ndef logsumexp(values, axis=None):\n    array = np.asarray(values, dtype=np.float64)\n    maximum = np.max(array, axis=axis, keepdims=True)\n    safe_maximum = np.where(np.isfinite(maximum), maximum, 0.0)\n    total = np.sum(np.exp(array - safe_maximum), axis=axis, keepdims=True)\n    result = np.log(total) + safe_maximum\n    ..." },
        ],
      },
    ],
  },
  {
    id: "numerical",
    label: "7. Regressioni numeriche",
    title: "Test: dalle slide al codice",
    sections: [
      {
        sub: "Esempio Hot/Cold",
        body: [
          { t: "M", v: "A = \\begin{pmatrix} 0.6 & 0.3 \\\\ 0.4 & 0.5 \\end{pmatrix},\\quad B = \\begin{pmatrix} 0.2 & 0.4 & 0.4 \\\\ 0.5 & 0.4 & 0.1 \\end{pmatrix},\\quad \\pi = (0.8, 0.2)" },
          { t: "text", v: "Forward $(3,1,3)$: $P(o \\mid \\lambda) = 0.026264$ (test_forward_backward.py)" },
          { t: "text", v: "Viterbi $(3,1,3)$: cammino (H,H,H), prob $0.009216$ (test_viterbi.py)" },
        ],
      },
      {
        sub: "Dalla teoria al DNA",
        body: [
          { t: "text", v: "Lo stesso codice dei test Hot/Cold analizza il DNA umano. Cambiano parametri e numero di stati \u2014 Forward, Viterbi e Baum-Welch sono identici. Tre pagine di pseudocodice diventano un laboratorio interattivo su dati genomici reali." },
        ],
      },
    ],
  },
];

function TheorySection({ section }: { section: Section }) {
  return (
    <Box mb="md">
      {section.sub && (
        <Text fw={650} size="0.75rem" tt="uppercase" c="#2f6fed" mb={6} style={{ letterSpacing: "0.08em" }}>
          {parseText(section.sub)}
        </Text>
      )}
      {section.body.map((block, i) => {
        switch (block.t) {
          case "code":
            return (
              <Code key={i} block style={{ fontSize: "0.78rem", lineHeight: 1.6, padding: "12px 16px", background: "#edf3ff", borderRadius: 6, border: "1px solid #dce7ff" }}>
                {block.v}
              </Code>
            );
          case "M":
            return (
              <Box key={i} my={8} style={{ overflowX: "auto" }}>
                <DisplayMath math={block.v} />
              </Box>
            );
          case "text":
          default:
            return (
              <Text key={i} size="0.875rem" lh={1.8} c="#25324a" mb={4}>
                {parseText(block.v)}
              </Text>
            );
        }
      })}
    </Box>
  );
}

export function TheoryLab() {
  const theme = useMantineTheme();

  return (
    <Box>
      <Paper
        withBorder
        bg="white"
        p={{ base: "md", sm: 32 }}
        mb={28}
        style={{ borderColor: "#dbe3f0", borderRadius: 8 }}
      >
        <Group gap="xs" mb="xs">
          <IconBook size={22} color={theme.colors.datasetBlue[5]} />
          <Title order={2} size="1.5rem">
            Theory Lab
          </Title>
        </Group>
        <Text c="#64718a" size="sm" lh={1.6}>
          Dalle dispense didattiche all'implementazione su DNA umano.
          Ogni sezione collega la teoria formale degli HMM al codice di GenomeHMM Explorer
          e ai risultati sul cromosoma 22.
        </Text>
      </Paper>

      <Accordion
        variant="separated"
        defaultValue="intro"
        styles={{
          item: {
            border: "1px solid #dbe3f0",
            borderRadius: "8px !important",
            marginBottom: 12,
            background: "#ffffff",
          },
          control: {
            padding: "18px 24px",
            borderRadius: 8,
            "&:hover": { background: "#f4f7fb" },
          },
          label: { fontWeight: 650, fontSize: "1.05rem" },
          content: { padding: "0 24px 20px" },
        }}
      >
        {chapters.map((chapter) => (
          <Accordion.Item key={chapter.id} value={chapter.id}>
            <Accordion.Control>{chapter.label}</Accordion.Control>
            <Accordion.Panel>
              <Title order={3} size="1.15rem" mb="md" c="#0b1739">
                {chapter.title}
              </Title>
              <Stack gap={0}>
                {chapter.sections.map((section, i) => (
                  <TheorySection key={i} section={section} />
                ))}
              </Stack>
            </Accordion.Panel>
          </Accordion.Item>
        ))}
      </Accordion>

      <Alert
        icon={<IconInfoCircle size={18} />}
        color="datasetBlue"
        variant="light"
        mt="lg"
      >
        <Text size="xs" c="#64718a">
          Riferimenti: dispense didattiche HMM (18 maggio 2026) \u2014{" "}
          <Anchor href="/hmm.pdf" target="_blank" size="xs">
            hmm.pdf
          </Anchor>
          {" \u00b7 "}Codice: <Code>backend/src/genomehmm/hmm/</Code>
          {" \u00b7 "}Dataset: GRCh38/hg38 chr22, 120 finestre da 5.000 basi.
        </Text>
      </Alert>
    </Box>
  );
}

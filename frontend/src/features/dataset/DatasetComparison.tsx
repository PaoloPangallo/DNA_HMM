import {
  Badge,
  Box,
  Button,
  Card,
  Divider,
  Group,
  Paper,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
  Tooltip,
  useMantineTheme,
} from "@mantine/core";
import {
  IconArrowRight,
  IconBook,
  IconHistory,
  IconIceCream,
  IconInfoCircle,
  IconSnowflake,
  IconSun,
} from "@tabler/icons-react";
import { useState } from "react";

// States for the Ice Cream HMM
type IceCreamState = "Hot" | "Cold";

interface TrellisStep {
  t: number;
  obs: number; // 1, 2, 3
  alphaHot: number;
  alphaCold: number;
  deltaHot: number;
  deltaCold: number;
  bpHot: IceCreamState;
  bpCold: IceCreamState;
}

interface SimulationResult {
  forwardProb: number;
  viterbiPath: IceCreamState[];
  viterbiProb: number;
  trellis: TrellisStep[];
}

// Fixed HMM parameters for Ice Cream (Eisner Hot/Cold example)
const PI = [0.8, 0.2]; // [Hot, Cold]
const A = [
  [0.7, 0.3], // Hot -> [Hot, Cold]
  [0.4, 0.6], // Cold -> [Hot, Cold]
];
const B = [
  [0.2, 0.4, 0.4], // Hot -> [1, 2, 3 gelati]
  [0.5, 0.4, 0.1], // Cold -> [1, 2, 3 gelati]
];

export function runIceCreamHMM(obs: number[]): SimulationResult {
  const T = obs.length;
  if (T === 0) {
    return { forwardProb: 0, viterbiPath: [], viterbiProb: 0, trellis: [] };
  }

  // Arrays to hold DP states
  const alpha: number[][] = Array.from({ length: T }, () => [0, 0]);
  const delta: number[][] = Array.from({ length: T }, () => [0, 0]);
  const bp: number[][] = Array.from({ length: T }, () => [0, 0]);

  // Initialization (t = 0)
  const o0 = obs[0] - 1; // 0-indexed for matrix lookup
  alpha[0][0] = PI[0] * B[0][o0];
  alpha[0][1] = PI[1] * B[1][o0];

  delta[0][0] = PI[0] * B[0][o0];
  delta[0][1] = PI[1] * B[1][o0];
  bp[0][0] = 0;
  bp[0][1] = 0;

  // Induction (t = 1 to T-1)
  for (let t = 1; t < T; t++) {
    const ot = obs[t] - 1;
    for (let j = 0; j < 2; j++) {
      // Forward
      alpha[t][j] =
        (alpha[t - 1][0] * A[0][j] + alpha[t - 1][1] * A[1][j]) * B[j][ot];

      // Viterbi
      let maxVal = -1;
      let maxIdx = 0;
      for (let i = 0; i < 2; i++) {
        const val = delta[t - 1][i] * A[i][j];
        if (val > maxVal) {
          maxVal = val;
          maxIdx = i;
        }
      }
      delta[t][j] = maxVal * B[j][ot];
      bp[t][j] = maxIdx;
    }
  }

  // Termination (t = T-1)
  const forwardProb = alpha[T - 1][0] + alpha[T - 1][1];

  let viterbiProb = -1;
  let finalState = 0;
  for (let i = 0; i < 2; i++) {
    if (delta[T - 1][i] > viterbiProb) {
      viterbiProb = delta[T - 1][i];
      finalState = i;
    }
  }

  // Backtracking
  const pathIdx: number[] = [finalState];
  for (let t = T - 1; t > 0; t--) {
    const prevState = bp[t][pathIdx[0]];
    pathIdx.unshift(prevState);
  }

  const stateNames: IceCreamState[] = ["Hot", "Cold"];
  const viterbiPath = pathIdx.map((idx) => stateNames[idx]);

  // Construct Trellis
  const trellis: TrellisStep[] = [];
  for (let t = 0; t < T; t++) {
    trellis.push({
      t: t + 1,
      obs: obs[t],
      alphaHot: alpha[t][0],
      alphaCold: alpha[t][1],
      deltaHot: delta[t][0],
      deltaCold: delta[t][1],
      bpHot: stateNames[bp[t][0]],
      bpCold: stateNames[bp[t][1]],
    });
  }

  return {
    forwardProb,
    viterbiPath,
    viterbiProb,
    trellis,
  };
}

export function DatasetComparison() {
  const theme = useMantineTheme();
  const [sequence, setSequence] = useState<number[]>([3, 1, 3]); // Default sequence from slides

  const result = runIceCreamHMM(sequence);

  const addObservation = (val: number) => {
    if (sequence.length >= 10) return; // Limit to 10 for layout constraints
    setSequence([...sequence, val]);
  };

  const removeLast = () => {
    if (sequence.length === 0) return;
    setSequence(sequence.slice(0, -1));
  };

  const clearAll = () => {
    setSequence([]);
  };

  const loadPreset = () => {
    setSequence([3, 1, 3]);
  };

  return (
    <Stack gap="xl" mt="xl">
      {/* Table Comparison Section */}
      <Paper
        withBorder
        p={{ base: "lg", sm: 32 }}
        bg="white"
        style={{ borderColor: "#dbe3f0", borderRadius: 8 }}
      >
        <Group gap="xs" mb="lg">
          <IconBook size={22} color={theme.colors.datasetBlue[5]} />
          <Title order={3} size="1.25rem" c="#0b1739">
            Confronto Didattico: Genome HMM vs. HMM del Gelato
          </Title>
        </Group>
        <Text size="sm" c="#53617a" mb="xl" lh={1.55}>
          Mentre il nostro laboratorio lavora su dati di sequenziamento del DNA umano reale (GRCh38),
          le dispense didattiche (<code style={{ color: "#2f6fed" }}>hmm.pdf</code>) usano come esempio
          introduttivo il celebre <strong>diario dei gelati di Jason Eisner</strong>. Entrambi i problemi
          sono modellati come HMM discreti a due stati, ma presentano caratteristiche strutturali differenti.
        </Text>

        <Box style={{ overflowX: "auto" }}>
          <Table verticalSpacing="md" withTableBorder withColumnBorders style={{ minWidth: 600 }}>
            <Table.Thead bg="#f8fafc">
              <Table.Tr>
                <Table.Th style={{ width: "20%" }}>Proprietà</Table.Th>
                <Table.Th style={{ width: "40%" }}>Dataset Genomico (UCSC chr22)</Table.Th>
                <Table.Th style={{ width: "40%" }}>Dataset Gelati (Eisner Hot/Cold)</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              <Table.Tr>
                <Table.Td fw={600} c="#25324a">
                  Contesto Reale
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  Rilevamento di regioni GC-rich (CpG islands) lungo la sequenza di DNA.
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  Ricostruzione della temperatura climatica giornaliera da un diario di consumi.
                </Table.Td>
              </Table.Tr>
              <Table.Tr>
                <Table.Td fw={600} c="#25324a">
                  Stati Nascosti
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <Badge color="trainingGreen" variant="light" size="sm" mr={6}>
                    GC-Rich
                  </Badge>
                  e
                  <Badge color="gray" variant="light" size="sm" ml={6}>
                    Background
                  </Badge>
                  (N = 2)
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <Badge color="red" variant="light" size="sm" mr={6}>
                    Caldo (H)
                  </Badge>
                  e
                  <Badge color="blue" variant="light" size="sm" ml={6}>
                    Freddo (C)
                  </Badge>
                  (N = 2)
                </Table.Td>
              </Table.Tr>
              <Table.Tr>
                <Table.Td fw={600} c="#25324a">
                  Osservazioni
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <Group gap={4}>
                    {["A", "C", "G", "T"].map((b) => (
                      <Badge key={b} variant="outline" color="gray" size="xs">
                        {b}
                      </Badge>
                    ))}
                    <Text size="xs" c="#64718a" span>
                      (M = 4 nucleotidi)
                    </Text>
                  </Group>
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <Group gap={4}>
                    {[1, 2, 3].map((g) => (
                      <Badge key={g} variant="outline" color="gray" size="xs">
                        {g} {g === 1 ? "gelato" : "gelati"}
                      </Badge>
                    ))}
                    <Text size="xs" c="#64718a" span>
                      (M = 3 conteggi)
                    </Text>
                  </Group>
                </Table.Td>
              </Table.Tr>
              <Table.Tr>
                <Table.Td fw={600} c="#25324a">
                  Lunghezza Sequenza
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  Finestre stabili da <strong>5.000 basi</strong> (400.000 bp complessive nel training set).
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  Sequenze molto brevi (tipicamente <strong>3-10 giorni</strong>).
                </Table.Td>
              </Table.Tr>
              <Table.Tr>
                <Table.Td fw={600} c="#25324a">
                  Dinamica e Parametri
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <strong>Appresi</strong> via Baum-Welch (EM) non supervisionato dal dataset.
                  Le transizioni self sono elevate (&asymp; 0.99), rispecchiando la contiguità del DNA.
                </Table.Td>
                <Table.Td size="sm" c="#425066">
                  <strong>Fissi</strong> e predefiniti a scopo didattico.
                  Transizione: P(H|H)=0.7, P(C|C)=0.6.
                  Iniziale: &pi; = [0.8, 0.2].
                </Table.Td>
              </Table.Tr>
            </Table.Tbody>
          </Table>
        </Box>
      </Paper>

      {/* Interactive Sandbox Section */}
      <Paper
        withBorder
        p={{ base: "lg", sm: 32 }}
        bg="#f8fafc"
        style={{ borderColor: "#dbe3f0", borderRadius: 8 }}
      >
        <Group gap="xs" mb="md">
          <IconIceCream size={22} color={theme.colors.analysisAmber[7]} />
          <Title order={3} size="1.25rem" c="#0b1739">
            Sandbox Interattiva: HMM dei Gelati
          </Title>
        </Group>

        <Text size="sm" c="#53617a" mb="xl" lh={1.55}>
          Utilizza i controlli sottostanti per comporre una sequenza di gelati consumati da Jason Eisner.
          Il sistema eseguirà istantaneamente gli algoritmi di <strong>Forward</strong> e <strong>Viterbi</strong>
          in locale per mostrare la verosimiglianza della sequenza e la ricostruzione meteo ottimale.
        </Text>

        <SimpleGrid cols={{ base: 1, md: 2 }} spacing="lg" mb="xl">
          {/* Controls & Current Sequence */}
          <Card withBorder p="md" bg="white" style={{ borderColor: "#e2e8f0" }}>
            <Text fw={700} size="sm" c="#25324a" mb="xs">
              Componi la Sequenza
            </Text>
            <Text size="xs" c="#64718a" mb="md">
              Aggiungi il consumo giornaliero (massimo 10 giorni) per osservare l'effetto sui calcoli.
            </Text>

            {/* Sequence Display */}
            <Box
              p="sm"
              mb="md"
              style={{
                background: "#f1f5f9",
                borderRadius: 6,
                minHeight: 58,
                display: "flex",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 8,
              }}
            >
              {sequence.length === 0 ? (
                <Text size="sm" c="#94a3b8" style={{ fontStyle: "italic" }}>
                  Nessun elemento inserito. Aggiungi gelati usando i pulsanti.
                </Text>
              ) : (
                sequence.map((obs, idx) => (
                  <Badge key={idx} color="analysisAmber" variant="filled" size="md">
                    Giorno {idx + 1}: {obs} {obs === 1 ? "gelato" : "gelati"}
                  </Badge>
                ))
              )}
            </Box>

            <Group gap="xs" mb="sm">
              <Button size="xs" color="datasetBlue" onClick={() => addObservation(1)} disabled={sequence.length >= 10}>
                +1 Gelato
              </Button>
              <Button size="xs" color="datasetBlue" onClick={() => addObservation(2)} disabled={sequence.length >= 10}>
                +2 Gelati
              </Button>
              <Button size="xs" color="datasetBlue" onClick={() => addObservation(3)} disabled={sequence.length >= 10}>
                +3 Gelati
              </Button>
            </Group>

            <Group justify="space-between" mt="md">
              <Button
                variant="subtle"
                color="gray"
                size="xs"
                leftSection={<IconHistory size={14} />}
                onClick={loadPreset}
              >
                Ripristina Esempio (3-1-3)
              </Button>
              <Group gap="xs">
                <Button variant="outline" color="red" size="xs" onClick={removeLast} disabled={sequence.length === 0}>
                  Rimuovi ultimo
                </Button>
                <Button variant="outline" color="red" size="xs" onClick={clearAll} disabled={sequence.length === 0}>
                  Azzera tutto
                </Button>
              </Group>
            </Group>
          </Card>

          {/* Results Summary */}
          <Card withBorder p="md" bg="white" style={{ borderColor: "#e2e8f0" }}>
            <Text fw={700} size="sm" c="#25324a" mb="md">
              Risultati Elaborazione
            </Text>

            {sequence.length === 0 ? (
              <Stack align="center" justify="center" h="100%" gap="xs" pb="lg">
                <IconInfoCircle size={24} color="#94a3b8" />
                <Text size="xs" c="#64718a">
                  Inserisci una sequenza per visualizzare i risultati.
                </Text>
              </Stack>
            ) : (
              <Stack gap="md">
                {/* Forward Likelihood */}
                <Box>
                  <Text size="xs" fw={700} c="#64718a" tt="uppercase" style={{ letterSpacing: "0.05em" }}>
                    Verosimiglianza Forward P(O|&lambda;)
                  </Text>
                  <Group gap="xs" align="baseline" mt={4}>
                    <Text size="xl" fw={700} c="datasetBlue">
                      {(result.forwardProb * 100).toFixed(4)}%
                    </Text>
                    <Text size="xs" c="#64718a">
                      ({result.forwardProb.toExponential(6)})
                    </Text>
                  </Group>
                  <Text size="xs" c="#64718a" mt={2}>
                    Probabilità complessiva della sequenza considerando tutte le traiettorie meteo possibili.
                  </Text>
                </Box>

                <Divider style={{ borderColor: "#f1f5f9" }} />

                {/* Viterbi Decoding */}
                <Box>
                  <Text size="xs" fw={700} c="#64718a" tt="uppercase" style={{ letterSpacing: "0.05em" }}>
                    Cammino di Viterbi Ottimale
                  </Text>
                  <Group gap={6} mt="xs" wrap="wrap">
                    {result.viterbiPath.map((state, idx) => (
                      <Group key={idx} gap={2}>
                        {idx > 0 && <IconArrowRight size={12} color="#94a3b8" />}
                        <Badge
                          color={state === "Hot" ? "red" : "blue"}
                          variant="light"
                          leftSection={
                            state === "Hot" ? <IconSun size={12} /> : <IconSnowflake size={12} />
                          }
                        >
                          {state === "Hot" ? "Caldo" : "Freddo"}
                        </Badge>
                      </Group>
                    ))}
                  </Group>
                  <Group gap="xs" align="baseline" mt="xs">
                    <Text size="xs" fw={600} c="#25324a">
                      Probabilità del cammino:
                    </Text>
                    <Text size="xs" fw={700} c="trainingGreen">
                      {(result.viterbiProb * 100).toFixed(4)}%
                    </Text>
                    <Text size="xs" c="#64718a">
                      ({result.viterbiProb.toExponential(6)})
                    </Text>
                  </Group>
                </Box>
              </Stack>
            )}
          </Card>
        </SimpleGrid>

        {/* Trellis Details */}
        {sequence.length > 0 && (
          <Card withBorder p="md" bg="white" style={{ borderColor: "#e2e8f0" }}>
            <Text fw={700} size="sm" c="#25324a" mb="sm">
              Trellis di Calcolo per Passi (t)
            </Text>
            <Text size="xs" c="#64718a" mb="md">
              Mostra i calcoli intermedi eseguiti sul reticolo (trellis). Notare l'accumulo Forward rispetto alla massimizzazione locale di Viterbi.
            </Text>

            <Box style={{ overflowX: "auto" }}>
              <Table striped verticalSpacing="xs">
                <Table.Thead bg="#f8fafc">
                  <Table.Tr>
                    <Table.Th style={{ width: "10%" }}>Giorno (t)</Table.Th>
                    <Table.Th style={{ width: "15%" }}>Osservazione</Table.Th>
                    <Table.Th style={{ width: "37%" }}>Forward (&alpha;_t)</Table.Th>
                    <Table.Th style={{ width: "38%" }}>Viterbi (&delta;_t &amp; Backpointer)</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {result.trellis.map((step) => (
                    <Table.Tr key={step.t}>
                      <Table.Td fw={700}>#{step.t}</Table.Td>
                      <Table.Td>
                        <Badge variant="outline" color="gray" size="sm">
                          🍦 {step.obs} {step.obs === 1 ? "gelato" : "gelati"}
                        </Badge>
                      </Table.Td>
                      <Table.Td>
                        <Stack gap={2}>
                          <Text size="xs" c="#25324a">
                            <span style={{ fontWeight: 600, color: "#e03131" }}>Caldo (H):</span>{" "}
                            {step.alphaHot.toFixed(6)}
                          </Text>
                          <Text size="xs" c="#25324a">
                            <span style={{ fontWeight: 600, color: "#1971c2" }}>Freddo (C):</span>{" "}
                            {step.alphaCold.toFixed(6)}
                          </Text>
                        </Stack>
                      </Table.Td>
                      <Table.Td>
                        <Stack gap={2}>
                          <Text size="xs" c="#25324a">
                            <span style={{ fontWeight: 600, color: "#e03131" }}>Caldo (H):</span>{" "}
                            {step.deltaHot.toFixed(6)}{" "}
                            {step.t > 1 && (
                              <Tooltip label="Transizione ottimale dallo stato precedente">
                                <Text span size="10px" c="#64718a" style={{ fontStyle: "italic" }}>
                                  (da {step.bpHot === "Hot" ? "Caldo" : "Freddo"})
                                </Text>
                              </Tooltip>
                            )}
                          </Text>
                          <Text size="xs" c="#25324a">
                            <span style={{ fontWeight: 600, color: "#1971c2" }}>Freddo (C):</span>{" "}
                            {step.deltaCold.toFixed(6)}{" "}
                            {step.t > 1 && (
                              <Tooltip label="Transizione ottimale dallo stato precedente">
                                <Text span size="10px" c="#64718a" style={{ fontStyle: "italic" }}>
                                  (da {step.bpCold === "Hot" ? "Caldo" : "Freddo"})
                                </Text>
                              </Tooltip>
                            )}
                          </Text>
                        </Stack>
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Box>
          </Card>
        )}
      </Paper>
    </Stack>
  );
}

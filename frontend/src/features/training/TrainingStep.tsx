import { Alert, Badge, Box, Button, Group, NumberInput, Paper, SimpleGrid, Stack, Table, Text, Title } from "@mantine/core";
import { LineChart } from "@mantine/charts";
import { IconAlertCircle, IconCheck, IconFlask2 } from "@tabler/icons-react";
import { useEffect, useRef, useState } from "react";
import { getTrainingStatus, startTraining } from "../../api/client";
import type { TrainProgress, TrainRequest, TrainResponse } from "../../api/types";
import { ParameterTable } from "../../components/ParameterTable";
import { trainingGreenText } from "../../theme";

interface TrainingStepProps {
  onTrainingComplete: (response: TrainResponse) => void;
  onTrainingReset?: () => void;
}

type NumberValue = number | string;
const finiteNumber = (value: NumberValue): number | null => {
  if (typeof value === "string" && value.trim() === "") return null;
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const italianDecimal = (value: number) => value.toFixed(4).replace(".", ",");

const isAbortError = (value: unknown) => value instanceof Error && value.name === "AbortError";
export function TrainingStep({ onTrainingComplete, onTrainingReset }: TrainingStepProps) {
  const [maxIterations, setMaxIterations] = useState<NumberValue>(15);
  const [tolerance, setTolerance] = useState<NumberValue>(0.000001);
  const [restarts, setRestarts] = useState<NumberValue>(1);
  const [seed, setSeed] = useState<NumberValue>(42);
  const [result, setResult] = useState<TrainResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<TrainProgress | null>(null);
  const requestControllerRef = useRef<AbortController | null>(null);
  const requestGenerationRef = useRef(0);

  useEffect(() => () => {
    requestGenerationRef.current += 1;
    requestControllerRef.current?.abort();
  }, []);

  const iterationValue = finiteNumber(maxIterations);
  const toleranceValue = finiteNumber(tolerance);
  const restartValue = finiteNumber(restarts);
  const seedValue = finiteNumber(seed);
  const seedMissing = typeof seed === "string" && seed.trim() === "";
  const controlsValid =
    iterationValue !== null && Number.isInteger(iterationValue) && iterationValue >= 1 && iterationValue <= 200 &&
    toleranceValue !== null && toleranceValue >= 1e-9 && toleranceValue <= 1e-2 &&
    restartValue !== null && Number.isInteger(restartValue) && restartValue >= 1 && restartValue <= 5 &&
    seedValue !== null && Number.isInteger(seedValue) && seedValue >= 0;
  const controlError = seedMissing
    ? "Inserisci un seed intero non negativo: il campo non pu\u00f2 essere vuoto."
    : controlsValid
      ? null
      : "Correggi i valori fuori intervallo prima di avviare il training.";

  async function train(): Promise<void> {
    if (!controlsValid || iterationValue === null || toleranceValue === null || restartValue === null || seedValue === null) return;
    requestControllerRef.current?.abort();
    const controller = new AbortController();
    requestControllerRef.current = controller;
    const generation = ++requestGenerationRef.current;
    setLoading(true);
    setProgress(null);
    setError(null);
    setResult(null);
    onTrainingReset?.();
    const request: Required<TrainRequest> = {
      segment_ids: [],
      max_iterations: iterationValue,
      tolerance: toleranceValue,
      restarts: restartValue,
      seed: seedValue,
    };
    try {
      console.log("[Training] Starting HMM training with configuration:", request);
      const { task_id } = await startTraining(request, controller.signal);
      console.log("[Training] Task created successfully. Task ID:", task_id);
      if (controller.signal.aborted || generation !== requestGenerationRef.current) return;

      while (true) {
        await new Promise((r) => setTimeout(r, 1000));
        if (controller.signal.aborted || generation !== requestGenerationRef.current) return;
        
        console.log(`[Training] Polling status for task ${task_id}...`);
        const status = await getTrainingStatus(task_id, controller.signal);
        if (controller.signal.aborted || generation !== requestGenerationRef.current) return;

        console.log(
          `[Training] Task ${task_id} status: ${status.status}`,
          status.progress
            ? `| Progress: Restart ${status.progress.restart + 1}/${status.progress.total_restarts}, Iteration ${status.progress.iteration + 1}/${status.progress.total_iterations}`
            : ""
        );

        if (status.progress) setProgress(status.progress);

        if (status.status === "completed" && status.result) {
          console.log("[Training] Training completed successfully. Result:", status.result);
          setResult(status.result);
          onTrainingComplete(status.result);
          return;
        }
        if (status.status === "error") {
          console.error("[Training] Training task failed with error:", status.error);
          setError(status.error ?? "Errore durante il training");
          onTrainingReset?.();
          return;
        }
      }
    } catch (caught) {
      if (controller.signal.aborted || generation !== requestGenerationRef.current || isAbortError(caught)) return;
      console.error("[Training] Error occurred during training request:", caught);
      setResult(null);
      setError(caught instanceof Error ? caught.message : "Errore inatteso");
      onTrainingReset?.();
    } finally {
      if (generation === requestGenerationRef.current) setLoading(false);
    }
  }

  const numericalError = error?.toLowerCase().includes("numerical");
  const chartData = result?.history.map((likelihood, index) => ({ iteration: index, likelihood })) ?? [];

  return (
    <Paper component="section" aria-labelledby="training-title" radius="md" p={{ base: "lg", sm: 36 }} bg="white" style={{ border: "1px solid #dbe3f0" }}>
      <Group align="flex-start" justify="space-between" gap="xl">
        <Box maw={720}>
          <Text size="xs" fw={700} tt="uppercase" c={trainingGreenText} style={{ letterSpacing: "0.12em" }}>Passaggio 2 {"\u00b7"} Training</Text>
          <Title id="training-title" order={2} mt={8} c="#0b1739">Apprendi i parametri con Baum-Welch</Title>
          <Text mt="sm" c="#53617a" lh={1.55}>Confronta il modello casuale con quello appreso su tutte le 80 finestre di training. La likelihood deve crescere verso un valore meno negativo.</Text>
        </Box>
        <IconFlask2 aria-hidden="true" size={38} stroke={1.5} color="#1c9a77" />
      </Group>

      <Box component="fieldset" disabled={loading} mt={32} p={0} m={0} style={{ border: 0 }}>
        <Text component="legend" fw={700} c="#25324a" mb="md">Configurazione dell'esperimento</Text>
        <SimpleGrid cols={{ base: 1, xs: 2, md: 4 }} spacing="md">
          <NumberInput label="Iterazioni massime" description="Da 1 a 200" min={1} max={200} step={1} allowDecimal={false} value={maxIterations} onChange={setMaxIterations} disabled={loading} />
          <NumberInput label="Tolleranza" description="Da 0,000000001 a 0,01" min={1e-9} max={1e-2} step={1e-6} decimalScale={9} value={tolerance} onChange={setTolerance} disabled={loading} />
          <NumberInput label="Restart" description="Da 1 a 5" min={1} max={5} step={1} allowDecimal={false} value={restarts} onChange={setRestarts} disabled={loading} />
          <NumberInput label="Seed" description="Intero non negativo" min={0} step={1} allowDecimal={false} value={seed} onChange={setSeed} disabled={loading} />
        </SimpleGrid>
        {controlError && <Text role="alert" c="red.7" size="sm" mt="sm">{controlError}</Text>}
        <Group mt="xl" align="center">
          <Button color={trainingGreenText} size="md" onClick={() => void train()} loading={loading} disabled={!controlsValid || loading} loaderProps={{ type: "dots" }}>{loading ? "Addestramento in corso" : "Addestra con Baum-Welch"}</Button>
          <Text size="sm" c="#64718a">{loading && progress ? `Restart ${progress.restart + 1}/${progress.total_restarts} \u00b7 Iterazione ${progress.iteration + 1}/${progress.total_iterations}` : loading ? "Avvio del training..." : "80 segmenti \u00b7 400.000 basi \u00b7 dati di training soltanto"}</Text>
        </Group>
      </Box>

      {error && <Alert role="alert" mt="xl" color="red" icon={<IconAlertCircle aria-hidden="true" />} title={numericalError ? "Il calcolo numerico non \u00e8 riuscito" : "Training non completato"}>
        {numericalError ? "Riduci iterazioni o restart e riprova. Nessun modello \u00e8 stato memorizzato." : "Controlla i parametri e la disponibilit\u00e0 del servizio, poi riprova."} <Text component="span" inherit fw={600}>Dettaglio: {error}</Text>
      </Alert>}

      {result && <Stack gap={32} mt={32}>
        <Box style={{ borderTop: "1px solid #cdd9d3", paddingTop: 24 }}>
          <Group justify="space-between" align="center" gap="md">
            <Box>
              <Text size="xs" fw={700} tt="uppercase" c={trainingGreenText}>Esito del miglior restart</Text>
              <Title order={3} size="1.25rem" mt={4} c="#0b1739">{result.converged ? "Training completato" : "Training completato con avvertenze"}</Title>
            </Box>
            <Badge color={result.converged ? "trainingGreen" : "analysisAmber"} variant="light" size="lg" radius="sm" leftSection={result.converged ? <IconCheck size={14} /> : undefined}>{result.converged ? "Convergenza raggiunta" : "Non convergente"}</Badge>
          </Group>
          {!result.converged && <Alert role="alert" mt="lg" color="analysisAmber" icon={<IconAlertCircle aria-hidden="true" />} title="Il modello non ha raggiunto la convergenza">
            Puoi proseguire con Analisi, ma interpreta il risultato con cautela. {result.warnings.join("; ") || "Limite di iterazioni raggiunto."}
          </Alert>}
        </Box>

        <Box component="figure" m={0} p={{ base: "md", sm: "xl" }} bg="#f4faf7" style={{ border: "1px solid #cfe4dc", borderRadius: 6 }}>
          <Group justify="space-between" mb="md"><Box><Title order={3} size="1.1rem" c="#0b1739">Curva di likelihood</Title><Text size="sm" c="#52617a">Miglior restart {"\u00b7"} {result.iterations} iterazioni</Text></Box><Text ff="monospace" fw={700} c={trainingGreenText}>{italianDecimal(result.history.at(-1) ?? 0)}</Text></Group>
          <Box role="img" aria-label="Andamento della log-likelihood del miglior restart"><LineChart h={300} data={chartData} dataKey="iteration" series={[{ name: "likelihood", color: "trainingGreen.5" }]} curveType="linear" withLegend={false} withDots={chartData.length <= 30} gridAxis="xy" yAxisProps={{ width: 82 }} /></Box>
          <Text component="figcaption" size="xs" c="#64718a" mt="sm">Asse x: iterazione EM {"\u00b7"} asse y: log-likelihood totale</Text>
        </Box>

        <Box><Title order={3} size="1.1rem" c="#0b1739">Confronto prima / dopo</Title><Text size="sm" c="#52617a" mt={4}>I valori sono arrotondati a quattro decimali solo per la lettura; il modello conserva la precisione completa.</Text>
          <SimpleGrid cols={{ base: 1, lg: 2 }} spacing={{ base: "xl", lg: 36 }} mt="lg"><ParameterTable title="Parametri iniziali" parameters={result.initial_parameters} /><ParameterTable title="Parametri appresi" parameters={result.parameters} accent /></SimpleGrid>
        </Box>

        <Box style={{ overflowX: "auto" }}><Title order={3} size="1.1rem" c="#0b1739" mb="md">Confronto dei restart</Title>
          <Table striped withTableBorder withColumnBorders aria-label="Riepilogo dei restart" miw={560}>
            <Table.Thead><Table.Tr><Table.Th>Restart</Table.Th><Table.Th>Likelihood finale</Table.Th><Table.Th>Iterazioni</Table.Th><Table.Th>Esito</Table.Th></Table.Tr></Table.Thead>
            <Table.Tbody>{result.runs.map((run) => <Table.Tr key={run.run}><Table.Th scope="row">{run.run + 1}</Table.Th><Table.Td ff="monospace">{italianDecimal(run.final_log_likelihood)}</Table.Td><Table.Td ff="monospace">{run.iterations}</Table.Td><Table.Td><Badge color={run.converged ? "trainingGreen" : "analysisAmber"} variant="light" tt="none">{run.converged ? "Convergente" : "Non convergente"}</Badge></Table.Td></Table.Tr>)}</Table.Tbody>
          </Table>
        </Box>
      </Stack>}
    </Paper>
  );
}

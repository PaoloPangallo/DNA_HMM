import {
  Alert,
  Badge,
  Box,
  Group,
  Paper,
  SimpleGrid,
  Skeleton,
  Stack,
  Table,
  Text,
  Title,
} from "@mantine/core";
import { IconAlertCircle, IconBinaryTree2, IconInfoCircle } from "@tabler/icons-react";
import { useEffect, useRef, useState } from "react";

import { analyzeSegment } from "../../api/client";
import type {
  AnalyzeResponse,
  HMMParameters,
  IntervalResponse,
  MetricsResponse,
  SegmentDetail,
} from "../../api/types";
import { GenomeTracks } from "../../components/GenomeTracks";

interface AnalysisStepProps {
  segment: SegmentDetail;
  parameters: HMMParameters;
}

const ANALYSIS_AMBER_TEXT = "#985b18";

function isAbortError(value: unknown): boolean {
  return value instanceof Error && value.name === "AbortError";
}

function intervalsAreValid(intervals: IntervalResponse[], length: number): boolean {
  return intervals.every(
    ({ start, end }) =>
      Number.isInteger(start) &&
      Number.isInteger(end) &&
      start >= 0 &&
      start < end &&
      end <= length,
  );
}

function metricsAreValid(metrics: MetricsResponse | null, length: number): boolean {
  if (metrics === null) return true;
  const counts = [metrics.tp, metrics.fp, metrics.tn, metrics.fn];
  const ratios = [metrics.precision, metrics.recall, metrics.f1];
  return (
    counts.every((value) => Number.isInteger(value) && value >= 0) &&
    counts.reduce((sum, value) => sum + value, 0) === length &&
    ratios.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
  );
}

function responseIsValid(response: AnalyzeResponse, length: number): boolean {
  return (
    Number.isInteger(length) &&
    length > 0 &&
    response.sequence.length === length &&
    response.posterior_gc_rich.length === length &&
    response.viterbi_path.length === length &&
    Number.isFinite(response.log_likelihood) &&
    Number.isFinite(response.mean_log_likelihood) &&
    Number.isFinite(response.viterbi_log_probability) &&
    (response.gc_rich_state === 0 || response.gc_rich_state === 1) &&
    response.posterior_gc_rich.every(
      (value) => Number.isFinite(value) && value >= 0 && value <= 1,
    ) &&
    response.viterbi_path.every((value) => value === 0 || value === 1) &&
    intervalsAreValid(response.viterbi_intervals, length) &&
    intervalsAreValid(response.reference_intervals, length) &&
    metricsAreValid(response.metrics, length)
  );
}

function decimal(value: number): string {
  const [whole, fraction] = Math.abs(value).toFixed(4).split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  const sign = value < 0 ? "-" : "";
  return `${sign}${grouped},${fraction}`;
}

function integer(value: number): string {
  return value.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

function percentage(value: number): string {
  return `${(value * 100).toFixed(1).replace(".", ",")}%`;
}

function Measure({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note: string;
}) {
  return (
    <Box
      p="lg"
      bg="#f8fafc"
      style={{ border: "1px solid #dbe3ec", borderRadius: 6 }}
    >
      <Text size="xs" fw={700} tt="uppercase" c="#53617a">
        {label}
      </Text>
      <Text ff="monospace" fw={700} size="lg" c="#0b1739" mt={5}>
        {value}
      </Text>
      <Text size="xs" c="#64718a" mt={4}>
        {note}
      </Text>
    </Box>
  );
}

function ConfusionTable({ metrics }: { metrics: MetricsResponse }) {
  return (
    <Box style={{ minWidth: 0 }}>
      <Table
        withTableBorder
        withColumnBorders
        aria-label="Matrice di confusione"
      >
        <Table.Caption>Confronto per base con gli intervalli UCSC CpG</Table.Caption>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Riferimento</Table.Th>
            <Table.Th>Predetto GC-rich</Table.Th>
            <Table.Th>Predetto non GC-rich</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          <Table.Tr>
            <Table.Th scope="row">Dentro UCSC CpG</Table.Th>
            <Table.Td><Text component="span" fw={700}>TP</Text> {integer(metrics.tp)}</Table.Td>
            <Table.Td><Text component="span" fw={700}>FN</Text> {integer(metrics.fn)}</Table.Td>
          </Table.Tr>
          <Table.Tr>
            <Table.Th scope="row">Fuori UCSC CpG</Table.Th>
            <Table.Td><Text component="span" fw={700}>FP</Text> {integer(metrics.fp)}</Table.Td>
            <Table.Td><Text component="span" fw={700}>TN</Text> {integer(metrics.tn)}</Table.Td>
          </Table.Tr>
        </Table.Tbody>
      </Table>
    </Box>
  );
}

export function AnalysisStep({ segment, parameters }: AnalysisStepProps) {
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const requestControllerRef = useRef<AbortController | null>(null);
  const requestGenerationRef = useRef(0);

  useEffect(() => {
    requestControllerRef.current?.abort();
    const controller = new AbortController();
    requestControllerRef.current = controller;
    const generation = ++requestGenerationRef.current;
    setLoading(true);
    setError(null);
    setResult(null);

    async function analyze(): Promise<void> {
      try {
        if (
          !Number.isInteger(segment.length) ||
          segment.length <= 0 ||
          segment.sequence.length !== segment.length
        ) {
          throw new Error("Il segmento selezionato ha una lunghezza non valida.");
        }
        const response = await analyzeSegment(
          { segment_id: segment.id, parameters },
          controller.signal,
        );
        if (controller.signal.aborted || generation !== requestGenerationRef.current) return;
        if (!responseIsValid(response, segment.length)) {
          throw new Error("La risposta dell'analisi e incoerente con il segmento selezionato.");
        }
        setResult(response);
      } catch (caught) {
        if (
          controller.signal.aborted ||
          generation !== requestGenerationRef.current ||
          isAbortError(caught)
        ) return;
        setResult(null);
        setError(caught instanceof Error ? caught.message : "Errore inatteso");
      } finally {
        if (generation === requestGenerationRef.current) setLoading(false);
      }
    }

    void analyze();
    return () => {
      requestGenerationRef.current += 1;
      controller.abort();
    };
  }, [parameters, segment.id, segment.length]);

  return (
    <Paper
      component="section"
      aria-labelledby="analysis-title"
      radius="md"
      p={{ base: "lg", sm: 36 }}
      bg="white"
      style={{ border: "1px solid #dbe3f0", minWidth: 0 }}
    >
      <Group align="flex-start" justify="space-between" gap="xl" wrap="nowrap">
        <Box maw={720}>
          <Text size="xs" fw={700} tt="uppercase" c={ANALYSIS_AMBER_TEXT} style={{ letterSpacing: "0.12em" }}>
            Passaggio 3 {"\u00b7"} Analisi
          </Text>
          <Title id="analysis-title" order={2} mt={8} c="#0b1739">
            Interpreta il segmento {segment.chrom}
          </Title>
          <Text mt="sm" c="#53617a" lh={1.55}>
            Confronta tre domande diverse sullo stesso tratto: quanto sono probabili
            gli stati, quale cammino vince e dove cade il riferimento UCSC.
          </Text>
        </Box>
        <IconBinaryTree2 aria-hidden="true" size={38} stroke={1.5} color="#d9922e" />
      </Group>

      {loading && (
        <Stack role="status" aria-label="Analisi del segmento in corso" mt={32} gap="sm">
          <Skeleton h={86} />
          <Skeleton h={230} />
          <Text size="sm" c="#64718a">Forward, posterior e Viterbi in calcolo...</Text>
        </Stack>
      )}

      {error && (
        <Alert role="alert" mt={32} color="red" icon={<IconAlertCircle aria-hidden="true" />} title="Analisi non completata">
          Controlla il segmento, il modello e la disponibilita del servizio.{" "}
          <Text component="span" inherit fw={600}>Dettaglio: {error}</Text>
        </Alert>
      )}

      {result && (
        <Stack gap={32} mt={32}>
          <Box>
            <Group justify="space-between" align="center" mb="md">
              <Title order={3} size="1.1rem" c="#0b1739">Punteggi del segmento</Title>
              <Badge color="analysisAmber" variant="light" c={ANALYSIS_AMBER_TEXT} tt="none">
                Stato GC-rich: {result.gc_rich_state}
              </Badge>
            </Group>
            <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="md">
              <Measure label="Likelihood Forward totale" value={decimal(result.log_likelihood)} note="Somma su tutti i cammini" />
              <Measure label="Likelihood Forward media" value={decimal(result.mean_log_likelihood)} note="Per base del segmento" />
              <Measure label="Log-probabilita Viterbi" value={decimal(result.viterbi_log_probability)} note="Cammino globale migliore" />
            </SimpleGrid>
          </Box>

          <GenomeTracks posterior={result.posterior_gc_rich}
            predictedIntervals={result.viterbi_intervals}
            referenceIntervals={result.reference_intervals}
            length={segment.length} />

          {result.metrics ? (
            <Box>
              <Title order={3} size="1.1rem" c="#0b1739">Confronto con UCSC CpG</Title>
              <Text size="sm" c="#52617a" mt={4}>
                Le metriche trattano UCSC CpG come riferimento per base.
              </Text>
              <SimpleGrid cols={{ base: 1, xs: 3 }} spacing="md" mt="lg" mb="lg">
                <Measure label="Precisione" value={percentage(result.metrics.precision)} note="Quante predizioni sono nel riferimento" />
                <Measure label="Recall" value={percentage(result.metrics.recall)} note="Quanto riferimento viene recuperato" />
                <Measure label="F1" value={percentage(result.metrics.f1)} note="Equilibrio tra precisione e recall" />
              </SimpleGrid>
              <ConfusionTable metrics={result.metrics} />
            </Box>
          ) : (
            <Alert color="analysisAmber" icon={<IconInfoCircle aria-hidden="true" />} title="Riferimento non disponibile">
              Il segmento non contiene annotazioni UCSC CpG confrontabili; posterior e Viterbi restano validi.
            </Alert>
          )}

          <SimpleGrid cols={{ base: 1, md: 3 }} spacing="md">
            <Text size="sm" lh={1.6}>Forward somma la massa di tutti i cammini e produce la likelihood.</Text>
            <Text size="sm" lh={1.6}>Forward-Backward combina passato e futuro per stimare la probabilita locale degli stati.</Text>
            <Text size="sm" lh={1.6}>Viterbi usa il massimo e restituisce un unico cammino globale.</Text>
          </SimpleGrid>

          <Alert role="alert" color="analysisAmber" icon={<IconInfoCircle aria-hidden="true" />} title="Limite del modello">
            GC-rich non equivale a CpG: il modello a due stati rileva la composizione
            ricca in GC e non modella direttamente CG dinucleotidi.
          </Alert>
        </Stack>
      )}
    </Paper>
  );
}

import { Alert, Box, Group, Paper, Text, Title } from "@mantine/core";
import { useId, useMemo } from "react";

import type { IntervalResponse } from "../api/types";

const VIEWBOX_WIDTH = 1_000;
const MAX_POSTERIOR_POINTS = 800;
const POSTERIOR_TOP = 15;
const POSTERIOR_HEIGHT = 48;
const REFERENCE_AMBER = "#985b18";

interface GenomeTracksProps {
  posterior: number[];
  predictedIntervals: IntervalResponse[];
  referenceIntervals: IntervalResponse[];
  length: number;
}

interface DownsamplePoint {
  value: number;
  center: number;
}

function downsamplePoints(values: number[], maxPoints: number): DownsamplePoint[] {
  if (maxPoints < 1 || values.length === 0) return [];

  const chunkSize = Math.max(1, Math.ceil(values.length / maxPoints));
  const points: DownsamplePoint[] = [];
  for (let start = 0; start < values.length; start += chunkSize) {
    const end = Math.min(start + chunkSize, values.length);
    const chunk = values.slice(start, end);
    points.push({
      value: chunk.reduce((total, value) => total + value, 0) / chunk.length,
      center: (start + end) / 2,
    });
  }
  return points;
}

export function downsample(values: number[], maxPoints: number): number[] {
  return downsamplePoints(values, maxPoints).map(({ value }) => value);
}

function intervalGeometry(interval: IntervalResponse, length: number) {
  return {
    x: (interval.start / length) * VIEWBOX_WIDTH,
    width: ((interval.end - interval.start) / length) * VIEWBOX_WIDTH,
  };
}

function uniqueIntervals(intervals: IntervalResponse[]): IntervalResponse[] {
  const unique = new Map<string, IntervalResponse>();
  for (const interval of intervals) {
    const coordinateKey = `${interval.start}:${interval.end}`;
    if (!unique.has(coordinateKey)) unique.set(coordinateKey, interval);
  }
  return [...unique.values()];
}

function intervalIsDrawable(interval: IntervalResponse, length: number): boolean {
  return (
    Number.isInteger(interval.start) &&
    Number.isInteger(interval.end) &&
    interval.start >= 0 &&
    interval.start < interval.end &&
    interval.end <= length
  );
}

function trackDataIsValid({
  posterior,
  predictedIntervals,
  referenceIntervals,
  length,
}: GenomeTracksProps): boolean {
  return (
    Number.isInteger(length) &&
    length > 0 &&
    posterior.length === length &&
    posterior.every(
      (value) => Number.isFinite(value) && value >= 0 && value <= 1,
    ) &&
    predictedIntervals.every((interval) => intervalIsDrawable(interval, length)) &&
    referenceIntervals.every((interval) => intervalIsDrawable(interval, length))
  );
}

function LegendItem({
  color,
  label,
  line = false,
}: {
  color: string;
  label: string;
  line?: boolean;
}) {
  return (
    <Group gap={7} wrap="nowrap">
      <Box
        aria-hidden="true"
        w={18}
        h={line ? 3 : 9}
        bg={color}
        style={{ borderRadius: line ? 2 : 1, flex: "0 0 auto" }}
      />
      <Text size="xs" fw={650} c="#394967">
        {label}
      </Text>
    </Group>
  );
}

export function GenomeTracks({
  posterior,
  predictedIntervals,
  referenceIntervals,
  length,
}: GenomeTracksProps) {
  const titleId = useId();
  const descriptionId = useId();
  const reducedPosterior = useMemo(
    () => downsamplePoints(posterior, MAX_POSTERIOR_POINTS),
    [posterior],
  );
  const validData = trackDataIsValid({
    posterior,
    predictedIntervals,
    referenceIntervals,
    length,
  });

  if (!validData) {
    return (
      <Alert role="alert" color="red" title="Tracce non disponibili">
        I dati genomici hanno lunghezza o intervalli non validi. Nessuna
        traccia e stata disegnata.
      </Alert>
    );
  }
  const uniquePredictedIntervals = uniqueIntervals(predictedIntervals);
  const uniqueReferenceIntervals = uniqueIntervals(referenceIntervals);
  const points = reducedPosterior
    .map(({ value, center }) => {
      const x = (center / posterior.length) * VIEWBOX_WIDTH;
      const y = POSTERIOR_TOP + (1 - value) * POSTERIOR_HEIGHT;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");

  return (
    <Paper
      component="figure"
      m={0}
      p={{ base: "md", sm: "xl" }}
      radius="sm"
      style={{ border: "1px solid #d8e0ea" }}
    >
      <Box mb="md">
        <Title order={3} size="1.1rem" c="#0b1739">
          Genome ribbon
        </Title>
        <Text size="sm" c="#52617a" mt={3}>
          Le tre tracce condividono la stessa scala lungo il segmento.
        </Text>
      </Box>

      <Group gap="lg" mb="md" wrap="wrap" aria-label="Legenda delle tracce">
        <LegendItem color="#2f6fed" label="Posterior GC-rich" line />
        <LegendItem color="#168566" label="Viterbi" />
        <LegendItem color={REFERENCE_AMBER} label="UCSC CpG" />
      </Group>

      <Box style={{ overflowX: "auto" }} pb={4}>
        <svg
          role="img"
          aria-labelledby={`${titleId} ${descriptionId}`}
          viewBox="0 0 1000 140"
          preserveAspectRatio="none"
          style={{ display: "block", minWidth: 760, width: "100%", height: 188 }}
        >
          <title id={titleId}>Confronto genomico tra posterior, Viterbi e UCSC CpG</title>
          <desc id={descriptionId}>
            Probabilita posteriori GC-rich in blu, intervalli Viterbi in verde
            e intervalli CpG di riferimento UCSC in ambra, allineati su una scala comune.
          </desc>
          <rect x={0} y={8} width={VIEWBOX_WIDTH} height={61} fill="#f7f9fd" />
          <line x1={0} y1={POSTERIOR_TOP + POSTERIOR_HEIGHT} x2={VIEWBOX_WIDTH} y2={POSTERIOR_TOP + POSTERIOR_HEIGHT} stroke="#c8d3e2" />
          <polyline points={points} fill="none" stroke="#2f6fed" strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
          <line x1={0} y1={83} x2={VIEWBOX_WIDTH} y2={83} stroke="#dbe3ec" />
          {uniquePredictedIntervals.map((interval) => {
            const geometry = intervalGeometry(interval, length);
            return <rect key={`v-${interval.start}:${interval.end}`} data-track="viterbi" x={geometry.x} y={78} width={geometry.width} height={20} rx={2} fill="#168566" />;
          })}
          <line x1={0} y1={119} x2={VIEWBOX_WIDTH} y2={119} stroke="#dbe3ec" />
          {uniqueReferenceIntervals.map((interval) => {
            const geometry = intervalGeometry(interval, length);
            return <rect key={`r-${interval.start}:${interval.end}`} data-track="reference" x={geometry.x} y={114} width={geometry.width} height={20} rx={2} fill={REFERENCE_AMBER} />;
          })}
        </svg>
      </Box>
      <Text component="figcaption" size="xs" c="#64718a" mt="xs">
        Coordinate relative 0-based, intervalli semiaperti [start, end).
      </Text>
    </Paper>
  );
}

import {
  Alert,
  Badge,
  Box,
  Code,
  Group,
  Paper,
  Select,
  SimpleGrid,
  Skeleton,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import { IconAlertCircle, IconDna2 } from "@tabler/icons-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { getSegment, listSegments } from "../../api/client";
import { DatasetComparison } from "./DatasetComparison";
import type {
  SegmentDetail,
  SegmentSummary,
  Split,
} from "../../api/types";
import { trainingGreenText } from "../../theme";

interface DatasetStepProps {
  onSegmentSelected: (segment: SegmentDetail | null) => void;
  onDatasetLoad?: (loaded: boolean) => void;
}

const baseColors: Record<string, string> = {
  A: "#afc8ff",
  C: "#8fe0c5",
  G: "#f4c36a",
  T: "#f4f7fb",
};

function italianInteger(value: number): string {
  return value.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

function gcPercentage(value: number): string {
  return `${(value * 100).toFixed(1).replace(".", ",")}% GC`;
}

function splitLabel(split: Split): string {
  return split === "validation" ? "Validation" : "Test";
}
function isAbortError(value: unknown): boolean {
  return value instanceof Error && value.name === "AbortError";
}


export function DatasetStep({
  onSegmentSelected,
  onDatasetLoad,
}: DatasetStepProps) {
  const [segments, setSegments] = useState<SegmentSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<SegmentDetail | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isLoadingDetail, setIsLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isEmpty, setIsEmpty] = useState(false);
  const detailControllerRef = useRef<AbortController | null>(null);
  const selectionVersionRef = useRef(0);

  useEffect(() => {
    const controller = new AbortController();

    async function load(): Promise<void> {
      try {
        const result = await listSegments(controller.signal);
        setSegments(result);
        if (result.length === 0) {
          setIsEmpty(true);
          onDatasetLoad?.(false);
          return;
        }
        setIsEmpty(false);
        onDatasetLoad?.(true);
      } catch (caught) {
        if (controller.signal.aborted) return;
        const message =
          caught instanceof Error ? caught.message : "Errore inatteso";
        setError(message);
        onDatasetLoad?.(false);
      } finally {
        if (!controller.signal.aborted) setIsLoading(false);
      }
    }

    void load();
    return () => controller.abort();
  }, [onDatasetLoad]);
  useEffect(
    () => () => {
      selectionVersionRef.current += 1;
      detailControllerRef.current?.abort();
    },
    [],
  );



  const evaluationGroups = useMemo(
    () =>
      (["validation", "test"] as const).map((split) => ({
        group: splitLabel(split),
        items: segments
          .filter((segment) => segment.split === split)
          .map((segment) => ({
            value: segment.id,
            label: `${segment.id} \u00b7 ${segment.chrom}:${italianInteger(segment.start)}`,
          })),
      })),
    [segments],
  );

  async function selectSegment(value: string | null): Promise<void> {
    const selectionVersion = ++selectionVersionRef.current;
    detailControllerRef.current?.abort();
    setSelectedId(value);
    setDetail(null);
    setError(null);
    onSegmentSelected(null);

    if (!value) {
      setIsLoadingDetail(false);
      return;
    }

    const controller = new AbortController();
    detailControllerRef.current = controller;
    setIsLoadingDetail(true);

    try {
      const selected = await getSegment(value, controller.signal);
      if (
        controller.signal.aborted ||
        selectionVersion !== selectionVersionRef.current
      ) {
        return;
      }
      setDetail(selected);
      onSegmentSelected(selected);
    } catch (caught) {
      if (
        controller.signal.aborted ||
        selectionVersion !== selectionVersionRef.current ||
        isAbortError(caught)
      ) {
        return;
      }
      const message =
        caught instanceof Error ? caught.message : "Errore inatteso";
      setError(message);
    } finally {
      if (selectionVersion === selectionVersionRef.current) {
        setIsLoadingDetail(false);
      }
    }
  }

  return (
    <Stack gap="xl">
      <Paper
        component="section"
        aria-labelledby="dataset-title"
        radius="md"
        p={{ base: "lg", sm: 36 }}
        bg="white"
        style={{
          border: "1px solid #dbe3f0",
        }}
      >
      <Group align="flex-start" justify="space-between" gap="xl">
        <Box maw={680}>
          <Text
            size="xs"
            fw={700}
            tt="uppercase"
            c="#2f6fed"
            style={{ letterSpacing: "0.12em" }}
          >
            Passaggio 1 {"\u00b7"} Dataset
          </Text>
          <Title id="dataset-title" order={2} mt={8} c="#0b1739">
            Scegli un segmento di chr22
          </Title>
          <Text mt="sm" c="#53617a" lh={1.55}>
            Il modello impara da finestre separate. Qui scegli una finestra
            tenuta da parte per valutarlo senza contaminare il training.
          </Text>
        </Box>
        <IconDna2
          aria-hidden="true"
          size={38}
          stroke={1.5}
          color="#2f6fed"
        />
      </Group>

      <SimpleGrid cols={{ base: 1, md: 2 }} spacing={{ base: "xl", md: 40 }} mt={32}>
        <Stack gap="lg">
          <Box>
            <Text fw={700} c="#25324a">
              Origine del training
            </Text>
            <Text size="sm" c="#64718a" mt={4}>
              Finestre non sovrapposte, riservate all'apprendimento.
            </Text>
            <Group mt="md" gap="xs">
              <Badge
                color="trainingGreen"
                variant="light"
                radius="sm"
                tt="none"
                size="lg"
              >
                80 segmenti
              </Badge>
              <Badge
                color={trainingGreenText}
                variant="outline"
                radius="sm"
                tt="none"
                size="lg"
              >
                400.000 basi
              </Badge>
            </Group>
            <Text size="xs" c="#64718a" mt="xs">
              split di training {"\u00b7"} 5.000 bp per finestra
            </Text>
          </Box>

          {isLoading ? (
            <Stack gap="xs" aria-label="Caricamento segmenti">
              <Skeleton h={16} w={190} />
              <Skeleton h={42} radius="sm" />
              <Skeleton h={14} w="74%" />
            </Stack>
          ) : isEmpty ? (
            <Alert
              role="alert"
              color="datasetBlue"
              icon={<IconAlertCircle aria-hidden="true" />}
              title="Nessun segmento disponibile"
            >
              Il dataset non contiene finestre di validation o test. Verifica
              il caricamento dei dati prima di proseguire.
            </Alert>
          ) : (
            <Select
              label="Segmento di valutazione"
              description="Raggruppato per split di validation e test"
              placeholder="Scegli una finestra"
              data={evaluationGroups}
              value={selectedId}
              onChange={(value) => void selectSegment(value)}
              searchable
              nothingFoundMessage="Nessun segmento trovato"
              comboboxProps={{ withinPortal: false }}
            />
          )}

          {error && (
            <Alert
              role="alert"
              color="red"
              icon={<IconAlertCircle aria-hidden="true" />}
              title="Impossibile caricare il dataset"
            >
              {error}
            </Alert>
          )}
        </Stack>

        <Box
          bg="#f7f9fd"
          p={{ base: "md", sm: "lg" }}
          style={{ border: "1px solid #e0e7f2", borderRadius: 6 }}
        >
          {isLoadingDetail ? (
            <Stack aria-label="Caricamento sequenza">
              <Skeleton h={24} w="72%" />
              <Skeleton h={18} w="48%" />
              <Skeleton h={124} mt="sm" />
            </Stack>
          ) : detail ? (
            <SequencePreview segment={detail} />
          ) : (
            <Stack justify="center" mih={210} align="center" gap="xs">
              <IconDna2
                aria-hidden="true"
                size={34}
                stroke={1.4}
                color="#8ca0c4"
              />
              <Text fw={700} c="#394967" ta="center">
                {isEmpty ? "Dataset senza finestre" : "Anteprima della finestra"}
              </Text>
              <Text size="sm" c="#52617a" ta="center" maw={330}>
                {isEmpty
                  ? "Controlla che il backend abbia caricato i segmenti di evaluation."
                  : "Seleziona un segmento per controllare coordinate, split e prime 80 basi prima del training."}
              </Text>
            </Stack>
          )}
        </Box>
      </SimpleGrid>
    </Paper>
    <DatasetComparison />
  </Stack>
  );
}

function SequencePreview({ segment }: { segment: SegmentDetail }) {
  const preview = segment.sequence.slice(0, 80);
  const previewEnd = segment.start + preview.length - 1;

  return (
    <Stack gap="md">
      <Box>
        <Text size="xs" fw={700} tt="uppercase" c="#64718a">
          Regione selezionata
        </Text>
        <Title order={3} size="1.15rem" mt={4} c="#0b1739">
          {`${segment.chrom}:${italianInteger(segment.start)}\u2013${italianInteger(segment.end)}`}
        </Title>
      </Box>

      <Group gap="xs">
        <Badge color="datasetBlue" variant="filled" radius="sm" tt="none">
          {segment.split}
        </Badge>
        <Badge color="gray" variant="outline" radius="sm" tt="none">
          {`${italianInteger(segment.length)} bp`}
        </Badge>
        <Badge color="gray" variant="outline" radius="sm" tt="none">
          {gcPercentage(segment.gc_fraction)}
        </Badge>
      </Group>

      <Box>
        <Group justify="space-between" gap="xs" mb={6}>
          <Text size="xs" fw={700} c="#53617a">
            Prime 80 basi
          </Text>
          <Text size="xs" c="#52617a">
            coordinate genomiche
          </Text>
        </Group>
        <Code
          block
          aria-label={`Prime 80 basi del segmento ${segment.id}`}
          style={{
            overflowX: "auto",
            padding: 14,
            background: "#0b1739",
            color: "#f4f7fb",
            borderRadius: 5,
          }}
        >
          <span
            style={{
              display: "flex",
              justifyContent: "space-between",
              minWidth: "66ch",
              color: "#9dafd1",
              fontSize: "0.72rem",
              marginBottom: 7,
            }}
          >
            <span>{italianInteger(segment.start)}</span>
            <span aria-hidden="true">|.........|.........|.........|</span>
            <span>{italianInteger(previewEnd)}</span>
          </span>
          <span
            style={{
              position: "absolute",
              width: 1,
              height: 1,
              padding: 0,
              margin: -1,
              overflow: "hidden",
              clip: "rect(0, 0, 0, 0)",
              whiteSpace: "nowrap",
              border: 0,
            }}
          >
            {preview}
          </span>
          <span aria-hidden="true" style={{ minWidth: "80ch", letterSpacing: "0.04em" }}>
            {Array.from(preview).map((base, index) => (
              <span key={index} style={{ color: baseColors[base] ?? "#f4f7fb" }}>
                {base}
              </span>
            ))}
          </span>
        </Code>
      </Box>

      <Text size="xs" c="#64718a" lh={1.5}>
        Coordinate 0-based, intervallo genomico semiaperto [start, end). La
        sequenza serve come osservazione; lo split definisce quando puo essere
        usata.
      </Text>
    </Stack>
  );
}

import {
  AppShell,
  Box,
  Button,
  Container,
  Group,
  SegmentedControl,
  Skeleton,
  Stack,
  Stepper,
  Text,
  Title,
} from "@mantine/core";
import { lazy, Suspense, useState } from "react";

import type { HMMParameters, SegmentDetail, TrainResponse } from "./api/types";
import { DatasetStep } from "./features/dataset/DatasetStep";
import { TheoryLab } from "./features/theory/TheoryLab";

const TrainingStep = lazy(async () => {
  const module = await import("./features/training/TrainingStep");
  return { default: module.TrainingStep };
});
const AnalysisStep = lazy(async () => {
  const module = await import("./features/analysis/AnalysisStep");
  return { default: module.AnalysisStep };
});

function TrainingStepFallback() {
  return (
    <Box role="status" aria-label="Caricamento del laboratorio di training" bg="white" p={{ base: "lg", sm: 36 }} style={{ border: "1px solid #dbe3f0", borderRadius: 8 }}>
      <Text fw={700} c="#116b53">Caricamento del laboratorio di training</Text>
      <Stack gap="sm" mt="lg" aria-hidden="true">
        <Skeleton h={22} w="48%" />
        <Skeleton h={14} w="72%" />
        <Skeleton h={88} mt="sm" />
      </Stack>
    </Box>
  );
}

function AnalysisStepFallback() {
  return (
    <Box role="status" aria-label="Caricamento del laboratorio di analisi" bg="white" p={{ base: "lg", sm: 36 }} style={{ border: "1px solid #dbe3f0", borderRadius: 8 }}>
      <Text fw={700} c="#985b18">Caricamento del laboratorio di analisi</Text>
      <Stack gap="sm" mt="lg" aria-hidden="true">
        <Skeleton h={22} w="44%" />
        <Skeleton h={14} w="76%" />
        <Skeleton h={148} mt="sm" />
      </Stack>
    </Box>
  );
}

function probabilityRowIsValid(
  row: readonly number[],
  expectedLength: number,
): boolean {
  const sum = row.reduce((total, value) => total + value, 0);
  return (
    row.length === expectedLength &&
    row.every(
      (value) => Number.isFinite(value) && value >= 0 && value <= 1,
    ) &&
    Math.abs(sum - 1) < 1e-6
  );
}

function modelIsValid(parameters: HMMParameters | undefined): parameters is HMMParameters {
  return Boolean(
    parameters &&
    probabilityRowIsValid(parameters.pi, 2) &&
    parameters.transition.length === 2 &&
    parameters.transition.every((row) => probabilityRowIsValid(row, 2)) &&
    parameters.emission.length === 2 &&
    parameters.emission.every((row) => probabilityRowIsValid(row, 4)),
  );
}

function isEvaluationSegment(segment: SegmentDetail | null): segment is SegmentDetail {
  return Boolean(
    segment && (segment.split === "validation" || segment.split === "test") &&
    Number.isInteger(segment.length) &&
    segment.length > 0 &&
    segment.sequence.length === segment.length,
  );
}

const globalStyles = `
  :root {
    color: #25324a;
    background: #f4f7fb;
  }

  * {
    box-sizing: border-box;
  }

  body {
    margin: 0;
    min-width: 320px;
    background: #f4f7fb;
  }

  ::selection {
    color: #ffffff;
    background: #2f6fed;
  }

  :focus-visible {
    outline: 3px solid #1d4ed8;
    outline-offset: 3px;
    box-shadow: 0 0 0 2px #ffffff;
  }

  @media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
      scroll-behavior: auto !important;
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
    }
  }
`;

export default function App() {
  const [activeStep, setActiveStep] = useState(0);
  const [datasetLoaded, setDatasetLoaded] = useState(false);
  const [selectedSegment, setSelectedSegment] =
    useState<SegmentDetail | null>(null);
  const [trainingResult, setTrainingResult] =
    useState<TrainResponse | null>(null);
  const [theoryLab, setTheoryLab] = useState(false);
  const analysisReady =
    isEvaluationSegment(selectedSegment) &&
    modelIsValid(trainingResult?.parameters);

  return (
    <>
      <style>{globalStyles}</style>
      <AppShell
        header={{ height: { base: 76, sm: 84 } }}
        padding={0}
        styles={{ main: { background: "#f4f7fb" } }}
      >
        <AppShell.Header
          withBorder={false}
          style={{ background: "#0b1739", color: "#ffffff" }}
        >
          <Container size="lg" h="100%">
            <Group h="100%" justify="space-between" wrap="nowrap">
              <Box>
                <Text
                  size="xs"
                  fw={700}
                  tt="uppercase"
                  c="#9bb8ff"
                  style={{ letterSpacing: "0.13em" }}
                >
                  Laboratorio didattico {"\u00b7"} chr22
                </Text>
                <Title order={1} size="1.65rem">
                  GenomeHMM Explorer
                </Title>
              </Box>
              <Group visibleFrom="sm" gap="sm" wrap="nowrap">
                <SegmentedControl
                  value={theoryLab ? "theory" : "guided"}
                  onChange={(v) => setTheoryLab(v === "theory")}
                  data={[
                    { value: "guided", label: "Modalità guidata" },
                    { value: "theory", label: "Theory Lab" },
                  ]}
                  size="xs"
                  color="datasetBlue"
                  styles={{
                    root: { background: "#13204a", border: "1px solid #2a4680" },
                    label: { color: "#c9d5ef" },
                    indicator: { background: "#2f6fed" },
                  }}
                />
                <Text size="sm" c="#c9d5ef" maw={240} ta="right" lh={1.4}>
                  Dalla sequenza alle regioni ricche in GC, un passaggio alla
                  volta.
                </Text>
              </Group>
            </Group>
          </Container>
        </AppShell.Header>

        <AppShell.Main>
          <Container size="lg" py={{ base: 28, sm: 44 }}>
            <Box
              component="nav"
              aria-label="Avanzamento dell'esplorazione"
              mb={{ base: 28, sm: 36 }}
            >
              <Stepper
                active={activeStep}
                onStepClick={setActiveStep}
                color="datasetBlue"
                iconSize={32}
                size="sm"
              >
                <Stepper.Step
                  label="Dataset"
                  description="Scegli il segmento"
                  allowStepSelect
                />
                <Stepper.Step
                  label="Training"
                  description="Apprendi il modello"
                  color="trainingGreen"
                  disabled={!datasetLoaded}
                  aria-disabled={!datasetLoaded}
                  allowStepSelect={datasetLoaded}
                />
                <Stepper.Step
                  label="Analisi"
                  description="Interpreta il risultato"
                  color="analysisAmber"
                  disabled={!analysisReady}
                  aria-disabled={!analysisReady}
                  allowStepSelect={analysisReady}
                />
              </Stepper>
            </Box>

            {theoryLab ? (
              <TheoryLab />
            ) : (
              <>
                {activeStep === 0 && (
                  <DatasetStep
                    onDatasetLoad={setDatasetLoaded}
                    onSegmentSelected={setSelectedSegment}
                  />
                )}

                {activeStep === 1 && datasetLoaded && (
                  <Suspense fallback={<TrainingStepFallback />}>
                    <TrainingStep
                      onTrainingComplete={setTrainingResult}
                      onTrainingReset={() => setTrainingResult(null)}
                    />
                  </Suspense>
                )}

                {activeStep === 2 && analysisReady && (
                  <Suspense fallback={<AnalysisStepFallback />}>
                    <AnalysisStep
                      segment={selectedSegment}
                      parameters={trainingResult.parameters}
                    />
                  </Suspense>
                )}

                <Text
                  component="footer"
                  mt={32}
                  pt="md"
                  size="xs"
                  c="#64718a"
                  style={{ borderTop: "1px solid #dbe3f0" }}
                >
                  Strumento a scopo didattico: le regioni stimate dal modello non
                  costituiscono un'annotazione biologica o clinica.
                </Text>
              </>
            )}
          </Container>
        </AppShell.Main>
      </AppShell>
    </>
  );
}

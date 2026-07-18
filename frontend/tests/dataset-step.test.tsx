import { MantineProvider } from "@mantine/core";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";

import { DatasetStep } from "../src/features/dataset/DatasetStep";
import { theme } from "../src/theme";
import { delay, http, HttpResponse } from "msw";

import { server } from "../src/test/setup";
import {
  testSummary,
  validationSummary,
} from "../src/test/handlers";

function detailResponse(
  summary: typeof validationSummary | typeof testSummary,
) {
  return {
    id: summary.id,
    chrom: summary.chrom,
    start: summary.start,
    end: summary.end,
    split: summary.split,
    length: summary.length,
    gc_fraction: summary.gc_fraction,
    sequence: summary.sequence_preview.repeat(63).slice(0, 5_000),
  };
}

it("carica i segmenti e presenta il riepilogo fisso del training", async () => {
  render(
    <MantineProvider theme={theme}>
      <DatasetStep onSegmentSelected={() => undefined} />
    </MantineProvider>,
  );

  expect(
    await screen.findByRole("combobox", { name: /Segmento di valutazione/i }),
  ).toBeTruthy();
  expect(screen.getByText(/80 segmenti/i)).toBeTruthy();
  expect(screen.getByText(/400[.\s]000 basi/i)).toBeTruthy();
  expect(screen.getByText(/split di training/i)).toBeTruthy();
});

it("seleziona un segmento di validation e mostra provenienza e sequenza", async () => {
  const user = userEvent.setup();
  const onSegmentSelected = vi.fn();

  render(
    <MantineProvider theme={theme}>
      <DatasetStep onSegmentSelected={onSegmentSelected} />
    </MantineProvider>,
  );

  const selector = await screen.findByRole("combobox", {
    name: /Segmento di valutazione/i,
  });
  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");

  expect(
    await screen.findByText("chr22:18.000.000\u201318.005.000"),
  ).toBeTruthy();
  expect(screen.getByText("validation")).toBeTruthy();
  expect(screen.getByText("5.000 bp")).toBeTruthy();
  expect(screen.getByText("56,0% GC")).toBeTruthy();
  expect(screen.getByText(/ACGTGCGTACATGCGT/)).toBeTruthy();
  expect(screen.getByText("18.000.000")).toBeTruthy();
  expect(screen.getByText("18.000.079")).toBeTruthy();
  expect(onSegmentSelected).toHaveBeenCalledWith(
    expect.objectContaining({
      id: "validation-a-0001",
      split: "validation",
      sequence: expect.any(String),
    }),
  );
});
it("ignora la risposta dettaglio obsoleta dopo una nuova selezione", async () => {
  const user = userEvent.setup();
  const onSegmentSelected = vi.fn();
  const requests: string[] = [];
  let releaseValidation = (): void => undefined;
  let validationResponded = false;
  const validationGate = new Promise<void>((resolve) => {
    releaseValidation = resolve;
  });

  server.use(
    http.get("/api/dataset/segments/:segmentId", async ({ params }) => {
      const segmentId = String(params.segmentId);
      requests.push(segmentId);
      if (segmentId === validationSummary.id) {
        await validationGate;
        validationResponded = true;
        return HttpResponse.json(detailResponse(validationSummary));
      }
      return HttpResponse.json(detailResponse(testSummary));
    }),
  );

  render(
    <MantineProvider theme={theme}>
      <DatasetStep onSegmentSelected={onSegmentSelected} />
    </MantineProvider>,
  );

  const selector = await screen.findByRole("combobox", {
    name: /Segmento di valutazione/i,
  });
  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");
  await waitFor(() => expect(requests).toContain(validationSummary.id));

  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");

  expect(
    await screen.findByText("chr22:25.000.000\u201325.005.000"),
  ).toBeTruthy();
  releaseValidation();
  await waitFor(() => expect(validationResponded).toBe(true));
  await delay(20);

  expect(screen.getByText("chr22:25.000.000\u201325.005.000")).toBeTruthy();
  const selectedIds = onSegmentSelected.mock.calls
    .map(([segment]) => segment?.id)
    .filter(Boolean);
  expect(selectedIds).toEqual([testSummary.id]);
});

it("tratta una lista vuota come dataset non pronto", async () => {
  const onDatasetLoad = vi.fn();
  server.use(
    http.get("/api/dataset/segments", () => HttpResponse.json([])),
  );

  render(
    <MantineProvider theme={theme}>
      <DatasetStep
        onDatasetLoad={onDatasetLoad}
        onSegmentSelected={() => undefined}
      />
    </MantineProvider>,
  );

  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toContain("Nessun segmento disponibile");
  expect(screen.queryByRole("combobox")).toBeNull();
  expect(onDatasetLoad).toHaveBeenCalledWith(false);
  expect(onDatasetLoad).not.toHaveBeenCalledWith(true);
});

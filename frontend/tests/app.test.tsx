import { MantineProvider } from "@mantine/core";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";

import { waitFor } from "@testing-library/react";

import App from "../src/App";
import {
  analyzeSegment,
  ApiError,
  getSegment,
  getTrainingStatus,
  listSegments,
  startTraining,
} from "../src/api/client";
import { theme } from "../src/theme";
import { server } from "../src/test/setup";
import { validationSummary } from "../src/test/handlers";

function disabledState(element: HTMLElement): string | null {
  return (
    element.getAttribute("data-disabled") ??
    element.getAttribute("aria-disabled") ??
    (element instanceof HTMLButtonElement && element.disabled ? "true" : null)
  );
}

describe("App guidata", () => {
  it("mostra i tre passaggi in ordine e blocca il training prima del dataset", async () => {
    server.use(
      http.get("/api/dataset/segments", async () => {
        await delay(100);
        return HttpResponse.json([validationSummary]);
      }),
    );

    render(
      <MantineProvider theme={theme}>
        <App />
      </MantineProvider>,
    );

    const dataset = screen.getByRole("button", { name: /Dataset/i });
    const training = screen.getByRole("button", { name: /Training/i });
    const analysis = screen.getByRole("button", { name: /Analisi/i });

    expect(
      dataset.compareDocumentPosition(training) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      training.compareDocumentPosition(analysis) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(disabledState(training)).toBeTruthy();
    expect(disabledState(analysis)).toBeTruthy();

    await screen.findByRole("combobox", {
      name: /Segmento di valutazione/i,
    });
  });

  it("mantiene il training bloccato se il dataset non viene caricato", async () => {
    server.use(
      http.get("/api/dataset/segments", () =>
        HttpResponse.json(
          { detail: "dataset unavailable" },
          { status: 503 },
        ),
      ),
    );

    render(
      <MantineProvider theme={theme}>
        <App />
      </MantineProvider>,
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("dataset unavailable");
    const training = screen.getByRole("button", { name: /Training/i });
    expect(disabledState(training)).toBeTruthy();
  });
  it("mantiene il training bloccato quando la lista segmenti e vuota", async () => {
    server.use(
      http.get("/api/dataset/segments", () => HttpResponse.json([])),
    );

    render(
      <MantineProvider theme={theme}>
        <App />
      </MantineProvider>,
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Nessun segmento disponibile");
    expect(screen.queryByRole("combobox")).toBeNull();
    const training = screen.getByRole("button", { name: /Training/i });
    expect(disabledState(training)).toBeTruthy();
  });

  it("mantiene shell e navigazione disponibili mentre carica Training", async () => {
    const user = userEvent.setup();
    render(
      <MantineProvider theme={theme}>
        <App />
      </MantineProvider>,
    );

    await screen.findByRole("combobox", { name: /Segmento di valutazione/i });
    expect(screen.getByRole("heading", { name: "GenomeHMM Explorer" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Dataset/i })).toBeTruthy();

    await user.click(screen.getByRole("button", { name: /Training/i }));

    expect(
      screen.getByRole("status", {
        name: /Caricamento del laboratorio di training/i,
      }),
    ).toBeTruthy();
    expect(screen.getByRole("heading", { name: "GenomeHMM Explorer" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Dataset/i })).toBeTruthy();
    expect(
      await screen.findByRole(
        "button",
        { name: /Addestra con Baum-Welch/i },
        { timeout: 10_000 },
      ),
    ).toBeTruthy();
  }, 15_000);

  it("usa il verde testuale accessibile nel riepilogo e nello step Training", async () => {
    const user = userEvent.setup();

    render(
      <MantineProvider theme={theme}>
        <App />
      </MantineProvider>,
    );

    const badgeLabel = await screen.findByText(/400[.\s]000 basi/i);
    const badge = badgeLabel.closest<HTMLElement>(".mantine-Badge-root");
    expect(badge).not.toBeNull();
    expect(badge!.style.getPropertyValue("--badge-color")).toBe("#116b53");

    await user.click(screen.getByRole("button", { name: /Training/i }));
    expect(getComputedStyle(await screen.findByText(/Passaggio 2/i, {}, { timeout: 10_000 })).color).toBe(
      "rgb(17, 107, 83)",
    );
  });
});

describe("client API tipizzato", () => {
  it("legge i contratti completi di dataset, training e analisi", async () => {
    const segments = await listSegments();
    const segment = await getSegment("validation-a-0001");
    const { task_id } = await startTraining({
      segment_ids: ["train-a-0001"],
      max_iterations: 1,
      tolerance: 1e-6,
      restarts: 1,
      seed: 42,
    });
    const trained = await waitFor(async () => {
      const status = await getTrainingStatus(task_id);
      if (status.status === "completed" && status.result) return status.result;
      throw new Error("not completed");
    });
    const analyzed = await analyzeSegment({
      segment_id: "validation-a-0001",
      parameters: trained.parameters,
    });

    expect(segments[0]?.sequence_preview).toHaveLength(80);
    expect(segment.sequence).toHaveLength(5_000);
    expect(trained.runs[0]).toEqual({
      run: 0,
      final_log_likelihood: -6_210.5,
      converged: true,
      iterations: 1,
    });
    expect(analyzed.metrics?.tp).toBe(50);
  });

  it("estrae detail dagli errori FastAPI", async () => {
    server.use(
      http.get("/api/dataset/segments", () =>
        HttpResponse.json(
          { detail: "servizio non disponibile" },
          { status: 503 },
        ),
      ),
    );

    await expect(listSegments()).rejects.toEqual(
      new ApiError(503, "servizio non disponibile"),
    );
  });
  it.each([
    [
      {
        detail: [
          {
            type: "missing",
            loc: ["body", "segment_id"],
            msg: "Campo obbligatorio",
          },
        ],
      },
      "Campo obbligatorio",
    ],
    [{ detail: { msg: "Parametri non validi" } }, "Parametri non validi"],
    [
      { detail: { reason: "parametri incoerenti" } },
      '{"reason":"parametri incoerenti"}',
    ],
  ])("rende leggibile detail FastAPI strutturato", async (payload, expected) => {
    server.use(
      http.get("/api/dataset/segments", () =>
        HttpResponse.json(payload, { status: 422 }),
      ),
    );

    await expect(listSegments()).rejects.toEqual(
      new ApiError(422, expected),
    );
  });

  it("inoltra AbortSignal alla richiesta", async () => {
    const controller = new AbortController();
    controller.abort();

    await expect(listSegments(controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
  });
});

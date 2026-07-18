import { MantineProvider } from "@mantine/core";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { expect, it } from "vitest";

import App from "../src/App";
import type { AnalyzeResponse, HMMParameters, SegmentDetail } from "../src/api/types";
import { GenomeTracks, downsample } from "../src/components/GenomeTracks";
import { AnalysisStep } from "../src/features/analysis/AnalysisStep";
import { server } from "../src/test/setup";
import { validationSummary } from "../src/test/handlers";
import { theme } from "../src/theme";

const parameters: HMMParameters = {
  pi: [0.8, 0.2],
  transition: [[0.995, 0.005], [0.01, 0.99]],
  emission: [[0.35, 0.15, 0.15, 0.35], [0.1, 0.4, 0.4, 0.1]],
};

const segment: SegmentDetail = {
  id: "validation-a-0001", chrom: "chr22", start: 18_000_000, end: 18_005_000,
  split: "validation", length: 5_000, gc_fraction: 0.56, sequence: "ACGT".repeat(1_250),
};

const analysisResponse: AnalyzeResponse = {
  sequence: segment.sequence,
  log_likelihood: -6_250.5,
  mean_log_likelihood: -1.2501,
  posterior_gc_rich: Array.from({ length: 5_000 }, (_, index) =>
    index >= 1_000 && index < 2_500 ? 0.84 : 0.18),
  viterbi_path: Array.from({ length: 5_000 }, (_, index) =>
    index >= 1_000 && index < 2_500 ? 1 : 0),
  viterbi_log_probability: -6_420.75,
  viterbi_intervals: [{ start: 1_000, end: 2_500 }],
  reference_intervals: [{ start: 1_200, end: 2_200 }],
  metrics: { tp: 1_000, fp: 500, tn: 3_000, fn: 500, precision: 2 / 3, recall: 2 / 3, f1: 2 / 3 },
  gc_rich_state: 1,
};
const trainingResponse = {
  initial_parameters: parameters,
  parameters,
  history: [-6_900.25, -6_210.5],
  runs: [{
    run: 0,
    final_log_likelihood: -6_210.5,
    converged: true,
    iterations: 1,
  }],
  converged: true,
  iterations: 1,
  gc_rich_state: 1,
  warnings: [],
};
function relativeLuminance(hex: string): number {
  const channels = hex
    .slice(1)
    .match(/.{2}/g)!
    .map((channel) => Number.parseInt(channel, 16) / 255)
    .map((channel) =>
      channel <= 0.04045
        ? channel / 12.92
        : ((channel + 0.055) / 1.055) ** 2.4,
    );
  return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
}

function contrastRatio(foreground: string, background: string): number {
  const lighter = Math.max(relativeLuminance(foreground), relativeLuminance(background));
  const darker = Math.min(relativeLuminance(foreground), relativeLuminance(background));
  return (lighter + 0.05) / (darker + 0.05);
}


function renderAnalysis(currentSegment = segment) {
  return render(
    <MantineProvider theme={theme}>
      <AnalysisStep segment={currentSegment} parameters={parameters} />
    </MantineProvider>,
  );
}

it("riduce il posterior a non piu di 800 medie preservando un segnale costante", () => {
  const reduced = downsample(Array.from({ length: 5_000 }, () => 0.375), 800);
  expect(reduced.length).toBeLessThanOrEqual(800);
  expect(reduced.length).toBeGreaterThan(1);
  expect(reduced.every((value) => Math.abs(value - 0.375) < 1e-12)).toBe(true);
});

it("mostra likelihood, stato, metriche, confusione e copy didattico", async () => {
  let requestBody: unknown;
  server.use(http.post("/api/models/analyze", async ({ request }) => {
    requestBody = await request.json();
    return HttpResponse.json(analysisResponse);
  }));
  renderAnalysis();

  expect(screen.getByRole("status", { name: /Analisi del segmento in corso/i })).toBeTruthy();
  expect(await screen.findByText("-6.250,5000")).toBeTruthy();
  expect(screen.getByText("-1,2501")).toBeTruthy();
  expect(screen.getByText("-6.420,7500")).toBeTruthy();
  expect(screen.getByText(/Stato GC-rich: 1/i)).toBeTruthy();
  expect(screen.getAllByText("66,7%")).toHaveLength(3);

  const confusion = screen.getByRole("table", { name: /Matrice di confusione/i });
  expect(within(confusion).getByText("1.000")).toBeTruthy();
  expect(within(confusion).getByText("3.000")).toBeTruthy();
  expect(within(confusion).getAllByText("500")).toHaveLength(2);
  expect(screen.getByText("Forward somma la massa di tutti i cammini e produce la likelihood.")).toBeTruthy();
  expect(screen.getByText("Forward-Backward combina passato e futuro per stimare la probabilita locale degli stati.")).toBeTruthy();
  expect(screen.getByText("Viterbi usa il massimo e restituisce un unico cammino globale.")).toBeTruthy();
  expect(screen.getByRole("alert").textContent).toMatch(/GC-rich.*non.*CG dinucleotidi/i);
  await waitFor(() => expect(requestBody).toEqual({ segment_id: segment.id, parameters }));
});

it("disegna un solo posterior e intervalli con coordinate esatte sulla scala comune", () => {
  const { container } = render(
    <MantineProvider theme={theme}>
      <GenomeTracks posterior={analysisResponse.posterior_gc_rich}
        predictedIntervals={analysisResponse.viterbi_intervals}
        referenceIntervals={analysisResponse.reference_intervals} length={5_000} />
    </MantineProvider>,
  );
  expect(screen.getByText("Posterior GC-rich")).toBeTruthy();
  expect(screen.getByText("Viterbi")).toBeTruthy();
  expect(screen.getByText("UCSC CpG")).toBeTruthy();
  const graphic = screen.getByRole("img", { name: /Confronto genomico/i });
  expect(graphic.getAttribute("viewBox")).toBe("0 0 1000 140");
  expect(graphic.querySelector("title")).toBeTruthy();
  expect(graphic.querySelector("desc")).toBeTruthy();
  const lines = container.querySelectorAll("polyline");
  expect(lines).toHaveLength(1);
  expect(lines[0]?.getAttribute("points")?.trim().split(/\s+/).length).toBeLessThanOrEqual(800);
  const predicted = container.querySelector('rect[data-track="viterbi"]');
  const reference = container.querySelector('rect[data-track="reference"]');
  const renderedPoints = lines[0]?.getAttribute("points")?.trim().split(/\s+/) ?? [];
  expect(renderedPoints.at(-2)?.split(",")[0]).toBe("998.90");
  expect(renderedPoints.at(-1)?.split(",")[0]).toBe("999.80");
  expect(renderedPoints.at(-1)?.split(",")[0]).not.toBe("1000.00");
  const referenceColor = "#985b18";
  const referenceLabel = screen.getByText("UCSC CpG");
  const referenceSwatch = referenceLabel.parentElement?.querySelector<HTMLElement>(
    '[aria-hidden="true"]',
  );
  expect(reference?.getAttribute("fill")).toBe(referenceColor);
  expect(referenceSwatch?.style.background).toBe("rgb(152, 91, 24)");
  expect(contrastRatio(referenceColor, "#ffffff")).toBeGreaterThanOrEqual(3);
  expect(predicted?.getAttribute("x")).toBe("200");
  expect(predicted?.getAttribute("width")).toBe("300");
  expect(reference?.getAttribute("x")).toBe("240");
  expect(reference?.getAttribute("width")).toBe("200");
});

it("rimuove l'output precedente e ignora una risposta obsoleta dopo un errore", async () => {
  let requests = 0;
  let releaseFirst = (): void => undefined;
  const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve; });
  server.use(http.post("/api/models/analyze", async () => {
    requests += 1;
    if (requests === 1) {
      await firstGate;
      return HttpResponse.json(analysisResponse);
    }
    return HttpResponse.json({ detail: "analysis service unavailable" }, { status: 503 });
  }));

  const view = renderAnalysis();
  await waitFor(() => expect(requests).toBe(1));
  view.rerender(
    <MantineProvider theme={theme}>
      <AnalysisStep segment={{ ...segment, id: "test-a-0001", split: "test" }} parameters={parameters} />
    </MantineProvider>,
  );
  expect((await screen.findByRole("alert")).textContent).toContain("analysis service unavailable");
  releaseFirst();
  await delay(30);
  expect(screen.queryByText("-6.250,5000")).toBeNull();
});

it("rifiuta una risposta impossibile senza mostrare risultati parziali", async () => {
  server.use(http.post("/api/models/analyze", () => HttpResponse.json({
    ...analysisResponse,
    posterior_gc_rich: analysisResponse.posterior_gc_rich.slice(1),
  })));
  renderAnalysis();
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toMatch(/risposta.*incoerente/i);

  expect(screen.queryByText("-6.250,5000")).toBeNull();
  expect(screen.queryByRole("table", { name: /Matrice di confusione/i })).toBeNull();
});

const malformedModels: Array<[string, unknown]> = [
  ["pi vuoto", { ...parameters, pi: [] }],
  ["pi con un solo stato", { ...parameters, pi: [1] }],
  ["transizione vuota", { ...parameters, transition: [] }],
  ["transizione con una sola riga", { ...parameters, transition: [[0.5, 0.5]] }],
  ["transizione ragged", { ...parameters, transition: [[0.5, 0.5], [1]] }],
  ["emissione ragged", {
    ...parameters,
    emission: [[0.35, 0.15, 0.15, 0.35], [0.2, 0.3, 0.5]],
  }],
  ["emissione vuota", { ...parameters, emission: [] }],
];

it.each(malformedModels)(
  "mantiene Analisi disabilitata con modello %s",
  async (_caseName, malformedParameters) => {
    const user = userEvent.setup();
    const result = { ...trainingResponse, parameters: malformedParameters };
    server.use(
      http.post("/api/models/train", () => HttpResponse.json({ task_id: "test-malformed" })),
      http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "completed", progress: null, result })),
    );
    render(<MantineProvider theme={theme}><App /></MantineProvider>);

    const selector = await screen.findByRole("combobox", { name: /Segmento di valutazione/i });
    await user.click(selector);
    await user.keyboard("{ArrowDown}{Enter}");
    await screen.findByText("chr22:18.000.000\u201318.005.000");
    await user.click(screen.getByRole("button", { name: /Training/i }));
    await user.click(await screen.findByRole(
      "button",
      { name: /Addestra con Baum-Welch/i },
      { timeout: 10_000 },
    ));
    await waitFor(() => expect(screen.getByText("Convergenza raggiunta")).toBeTruthy(), { timeout: 5000 });

    expect((screen.getByRole("button", { name: /Analisi/i }) as HTMLButtonElement).disabled).toBe(true);
  },
  15_000,
);

it("abilita Analisi soltanto dopo segmento di evaluation e modello valido", async () => {
  const user = userEvent.setup();
  render(<MantineProvider theme={theme}><App /></MantineProvider>);

  const analysis = screen.getByRole("button", { name: /Analisi/i }) as HTMLButtonElement;
  expect(analysis.disabled).toBe(true);
  const selector = await screen.findByRole("combobox", { name: /Segmento di valutazione/i });
  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");
  await screen.findByText("chr22:18.000.000\u201318.005.000");
  expect(analysis.disabled).toBe(true);

  await user.click(screen.getByRole("button", { name: /Training/i }));
  await user.click(await screen.findByRole("button", { name: /Addestra con Baum-Welch/i }, { timeout: 10_000 }));
  await waitFor(() => expect(screen.getByText("Convergenza raggiunta")).toBeTruthy(), { timeout: 5000 });
  expect(analysis.disabled).toBe(false);
  await user.click(analysis);
  expect(await screen.findByRole("heading", { name: /Interpreta il segmento/i }, { timeout: 10_000 })).toBeTruthy();
}, 15_000);

it("non abilita Analisi per un segmento di lunghezza zero", async () => {
  const user = userEvent.setup();
  server.use(http.get("/api/dataset/segments/:segmentId", () => HttpResponse.json({
    ...validationSummary,
    end: validationSummary.start,
    length: 0,
    sequence: "",
  })));
  render(<MantineProvider theme={theme}><App /></MantineProvider>);

  const analysis = screen.getByRole("button", { name: /Analisi/i }) as HTMLButtonElement;
  const selector = await screen.findByRole("combobox", { name: /Segmento di valutazione/i });
  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");
  await screen.findByText("0 bp");
  await user.click(screen.getByRole("button", { name: /Training/i }));
  await user.click(await screen.findByRole(
    "button",
    { name: /Addestra con Baum-Welch/i },
    { timeout: 10_000 },
  ));
  await waitFor(() => expect(screen.getByText("Convergenza raggiunta")).toBeTruthy(), { timeout: 5000 });

  expect(analysis.disabled).toBe(true);
}, 15_000);

it("rifiuta un segmento vuoto prima di chiamare il servizio di analisi", async () => {
  let requests = 0;
  server.use(http.post("/api/models/analyze", () => {
    requests += 1;
    return HttpResponse.json({
      ...analysisResponse,
      sequence: "",
      posterior_gc_rich: [],
      viterbi_path: [],
      viterbi_intervals: [],
      reference_intervals: [],
      metrics: null,
    });
  }));

  renderAnalysis({
    ...segment,
    end: segment.start,
    length: 0,
    sequence: "",
  });

  expect(await screen.findByText(/lunghezza.*non valida/i)).toBeTruthy();
  expect(requests).toBe(0);
  expect(screen.queryByRole("img", { name: /Confronto genomico/i })).toBeNull();
});

const invalidIntervalResponses: Array<[string, Partial<AnalyzeResponse>]> = [
  ["intervallo vuoto", { viterbi_intervals: [{ start: 100, end: 100 }] }],
  ["intervallo invertito", { reference_intervals: [{ start: 200, end: 150 }] }],
  ["coordinata non finita", { viterbi_intervals: [{ start: Number.NaN, end: 10 }] }],
  ["intervallo fuori limite", { reference_intervals: [{ start: 0, end: 5_001 }] }],
];

it.each(invalidIntervalResponses)(
  "rifiuta la risposta con %s prima del rendering",
  async (_caseName, override) => {
    server.use(http.post("/api/models/analyze", () => HttpResponse.json({
      ...analysisResponse,
      ...override,
    })));
    renderAnalysis();

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/risposta.*incoerente/i);
    expect(screen.queryByRole("img", { name: /Confronto genomico/i })).toBeNull();
    expect(screen.queryByText("-6.250,5000")).toBeNull();
  },
);

const invalidTrackInputs = [
  {
    posterior: [],
    predictedIntervals: [],
    referenceIntervals: [],
    length: 0,
  },
  {
    posterior: Array.from({ length: 10 }, () => 0.5),
    predictedIntervals: [{ start: 4, end: 4 }],
    referenceIntervals: [{ start: 0, end: 11 }],
    length: 10,
  },
];

it.each(invalidTrackInputs)(
  "non disegna coordinate non valide quando GenomeTracks e chiamato direttamente",
  (props) => {
    const { container } = render(
      <MantineProvider theme={theme}><GenomeTracks {...props} /></MantineProvider>,
    );

    expect(screen.getByRole("alert").textContent).toMatch(/tracce.*non disponibili/i);
    expect(container.querySelector("svg")).toBeNull();
    expect(container.innerHTML).not.toMatch(/NaN|Infinity/);
  },
);

it("deduplica intervalli uguali prima di creare rettangoli con key coordinate", () => {
  const duplicate = { start: 2, end: 7 };
  const { container } = render(
    <MantineProvider theme={theme}>
      <GenomeTracks
        posterior={Array.from({ length: 10 }, () => 0.5)}
        predictedIntervals={[duplicate, { ...duplicate }]}
        referenceIntervals={[duplicate, { ...duplicate }]}
        length={10}
      />
    </MantineProvider>,
  );

  expect(container.querySelectorAll('rect[data-track="viterbi"]')).toHaveLength(1);
  expect(container.querySelectorAll('rect[data-track="reference"]')).toHaveLength(1);
});

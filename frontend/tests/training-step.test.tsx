import { MantineProvider } from "@mantine/core";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { expect, it, vi } from "vitest";
import App from "../src/App";
import type { TrainResponse } from "../src/api/types";
import { TrainingStep } from "../src/features/training/TrainingStep";
import { server } from "../src/test/setup";
import { theme } from "../src/theme";

const response: TrainResponse = {
  initial_parameters: { pi: [0.812345, 0.187655], transition: [[0.9654321, 0.0345679], [0.0712345, 0.9287655]], emission: [[0.321111, 0.178889, 0.179999, 0.319999], [0.101234, 0.398766, 0.401234, 0.098766]] },
  parameters: { pi: [0.745678, 0.254322], transition: [[0.9876543, 0.0123457], [0.0234567, 0.9765433]], emission: [[0.361111, 0.138889, 0.141111, 0.358889], [0.081234, 0.418766, 0.421234, 0.078766]] },
  history: [-6950.125, -6512.75, -6204.5],
  runs: [{ run: 0, final_log_likelihood: -6204.5, converged: true, iterations: 2 }, { run: 1, final_log_likelihood: -6220.25, converged: false, iterations: 20 }],
  converged: true, iterations: 2, gc_rich_state: 1, warnings: [],
};
const wrap = (callback = vi.fn()) => {
  render(<MantineProvider theme={theme}><TrainingStep onTrainingComplete={callback} /></MantineProvider>);
  return callback;
};
async function setNumber(name: RegExp, value: string) {
  const input = screen.getByRole("textbox", { name });
  fireEvent.change(input, { target: { value } });
}

it("invia i controlli e mostra grafico, matrici e ogni restart", async () => {
  const user = userEvent.setup(); const callback = vi.fn(); let body: unknown;
  const taskId = "test-001";
  server.use(
    http.post("/api/models/train", async ({ request }) => { body = await request.json(); return HttpResponse.json({ task_id: taskId }); }),
    http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "completed", progress: null, result: response })),
  );
  wrap(callback);
  await setNumber(/Iterazioni massime/i, "20"); await setNumber(/Tolleranza/i, "0.000001");
  await setNumber(/Restart/i, "2"); await setNumber(/Seed/i, "42");
  await user.click(screen.getByRole("button", { name: /Addestra con Baum-Welch/i }));
  await waitFor(() => expect(body).toEqual({ segment_ids: [], max_iterations: 20, tolerance: 0.000001, restarts: 2, seed: 42 }));
  expect((screen.getByRole("button", { name: /Addestramento in corso/i }) as HTMLButtonElement).disabled).toBe(true);
  expect((screen.getByRole("textbox", { name: /Iterazioni massime/i }) as HTMLInputElement).disabled).toBe(true);
  await waitFor(() => expect(screen.getByText("Convergenza raggiunta")).toBeTruthy(), { timeout: 5000 });
  expect(screen.getByRole("img", { name: /Andamento della log-likelihood/i })).toBeTruthy();
  expect(screen.getByRole("heading", { name: "Parametri iniziali" })).toBeTruthy();
  expect(screen.getByRole("heading", { name: "Parametri appresi" })).toBeTruthy();
  expect(screen.getByText("0.8123")).toBeTruthy(); expect(screen.getByText("0.7457")).toBeTruthy();
  const table = screen.getByRole("table", { name: /Riepilogo dei restart/i });
  expect(within(table).getByText("-6204,5000")).toBeTruthy(); expect(within(table).getByText("-6220,2500")).toBeTruthy();
  expect(callback).toHaveBeenCalledWith(response);
}, 10_000);

it("accetta la mancata convergenza e mostra il warning", async () => {
  const user = userEvent.setup(); const callback = wrap();
  const result = { ...response, converged: false, iterations: 20, warnings: ["maximum iterations reached"] };
  server.use(
    http.post("/api/models/train", () => HttpResponse.json({ task_id: "test-002" })),
    http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "completed", progress: null, result })),
  );
  await user.click(screen.getByRole("button", { name: /Addestra con Baum-Welch/i }));
  const alert = await screen.findByRole("alert", {}, { timeout: 5000 });
  expect(alert.textContent).toContain("Il modello non ha raggiunto la convergenza");
  expect(alert.textContent).toContain("maximum iterations reached"); expect(callback).toHaveBeenCalledWith(result);
});

it("preserva i controlli e scarta il modello dopo un errore numerico", async () => {
  const user = userEvent.setup(); const callback = wrap();
  server.use(
    http.post("/api/models/train", () => HttpResponse.json({ task_id: "test-003" })),
    http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "error", progress: null, error: "training failed numerical validation" })),
  );
  await setNumber(/Iterazioni massime/i, "20");
  await user.click(screen.getByRole("button", { name: /Addestra con Baum-Welch/i }));
  const alert = await screen.findByRole("alert", {}, { timeout: 5000 });
  expect(alert.textContent).toContain("training failed numerical validation");
  expect((screen.getByRole("textbox", { name: /Iterazioni massime/i }) as HTMLInputElement).value).toBe("20");
  expect(callback).not.toHaveBeenCalled(); expect(screen.queryByRole("heading", { name: "Parametri appresi" })).toBeNull();
});

it("abilita Analisi anche dopo un training non convergente", async () => {
  const user = userEvent.setup();
  const result = { ...response, converged: false, warnings: ["maximum iterations reached"] };
  server.use(
    http.post("/api/models/train", () => HttpResponse.json({ task_id: "test-004" })),
    http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "completed", progress: null, result })),
  );
  render(<MantineProvider theme={theme}><App /></MantineProvider>);
  const selector = await screen.findByRole("combobox", { name: /Segmento di valutazione/i });
  await user.click(selector);
  await user.keyboard("{ArrowDown}{Enter}");
  await screen.findByText("chr22:18.000.000\u201318.005.000");
  await user.click(await screen.findByRole("button", { name: /Training/i }));
  await user.click(await screen.findByRole("button", { name: /Addestra con Baum-Welch/i }, { timeout: 10_000 }));
  await waitFor(() => expect(screen.getByText("Training completato con avvertenze")).toBeTruthy(), { timeout: 5000 });
  const analysis = screen.getByRole("button", { name: /Analisi/i });
  expect((analysis as HTMLButtonElement).disabled).toBe(false); expect(analysis.getAttribute("aria-disabled")).not.toBe("true");
}, 10_000);

it("ignora una richiesta stale dopo unmount e mantiene Analisi disabilitata", async () => {
  const user = userEvent.setup();
  let postCount = 0;
  server.use(
    http.post("/api/models/train", async () => {
      postCount += 1;
      return HttpResponse.json({ task_id: `test-stale-${postCount}` });
    }),
    http.get("/api/models/train/:taskId", async ({ params }) => {
      if (params.taskId === "test-stale-2") {
        return HttpResponse.json({ status: "error", progress: null, error: "training service unavailable" });
      }
      await delay(30_000);
      return HttpResponse.json({ status: "completed", progress: null, result: response });
    }),
  );

  render(<MantineProvider theme={theme}><App /></MantineProvider>);
  const training = await screen.findByRole("button", { name: /Training/i });
  await user.click(training);
  await user.click(await screen.findByRole("button", { name: /Addestra con Baum-Welch/i }, { timeout: 10_000 }));
  await waitFor(() => expect(postCount).toBe(1));

  await user.click(screen.getByRole("button", { name: /Dataset/i }));
  await user.click(await screen.findByRole("button", { name: /Training/i }));
  await user.click(await screen.findByRole("button", { name: /Addestra con Baum-Welch/i }, { timeout: 10_000 }));
  const alert = await screen.findByRole("alert", {}, { timeout: 10_000 });
  expect(alert.textContent).toContain("training service unavailable");

  expect((screen.getByRole("button", { name: /Analisi/i }) as HTMLButtonElement).disabled).toBe(true);
  expect(screen.queryByText("Convergenza raggiunta")).toBeNull();
}, 10_000);

it("rifiuta un seed vuoto senza convertirlo in zero", async () => {
  const user = userEvent.setup();
  let postCount = 0;
  server.use(
    http.post("/api/models/train", () => {
      postCount += 1;
      return HttpResponse.json({ task_id: "test-seed" });
    }),
    http.get("/api/models/train/:taskId", () => HttpResponse.json({ status: "completed", progress: null, result: response })),
  );
  wrap();

  fireEvent.change(screen.getByRole("textbox", { name: /Seed/i }), { target: { value: "" } });

  const alert = screen.getByRole("alert");
  expect(alert.textContent).toContain("seed");
  expect(alert.textContent).toContain("non pu\u00f2 essere vuoto");
  const submit = screen.getByRole("button", { name: /Addestra con Baum-Welch/i }) as HTMLButtonElement;
  expect(submit.disabled).toBe(true);
  await user.click(submit);
  await delay(20);
  expect(postCount).toBe(0);
});

import { expect, test, type Page, type Response } from "@playwright/test";

type SegmentSummary = {
  id: string;
  split: "train" | "validation" | "test";
};

const isSuccessfulApiResponse =
  (pathname: string, method: "GET" | "POST") =>
  (response: Response): boolean => {
    const url = new URL(response.url());
    return (
      url.pathname === pathname &&
      response.request().method() === method &&
      response.status() === 200
    );
  };

async function openStep(page: Page, name: "Dataset" | "Training" | "Analisi") {
  await page.getByRole("button", { name: new RegExp(`^${name}\\b`) }).click();
}

test("percorso guidato completo dal dataset all'analisi", async ({ page }) => {
  test.setTimeout(120_000);

  const segmentsResponsePromise = page.waitForResponse(
    isSuccessfulApiResponse("/api/dataset/segments", "GET"),
  );
  await page.goto("/");

  await expect(
    page.getByRole("heading", { name: "GenomeHMM Explorer" }),
  ).toBeVisible();

  const segmentsResponse = await segmentsResponsePromise;
  const segments = (await segmentsResponse.json()) as SegmentSummary[];
  expect(segments.filter(({ split }) => split === "train")).toHaveLength(80);
  expect(segments.filter(({ split }) => split !== "train")).toHaveLength(40);
  await expect(page.getByText("80 segmenti", { exact: true })).toBeVisible();

  const evaluationSelect = page.getByLabel("Segmento di valutazione");
  await evaluationSelect.click();
  await expect(page.getByRole("option")).toHaveCount(40);
  await page.keyboard.press("Escape");

  await openStep(page, "Training");
  await expect(
    page.getByRole("heading", { name: "Apprendi i parametri con Baum-Welch" }),
  ).toBeVisible();

  await page.getByLabel("Iterazioni massime").fill("3");
  await page.getByLabel("Restart").fill("1");
  await page.getByLabel("Seed").fill("42");

  const trainingResponsePromise = page.waitForResponse(
    isSuccessfulApiResponse("/api/models/train", "POST"),
  );
  await page.getByRole("button", { name: "Addestra con Baum-Welch" }).click();
  const trainingResponse = await trainingResponsePromise;
  expect(trainingResponse.request().postDataJSON()).toMatchObject({
    max_iterations: 3,
    restarts: 1,
    seed: 42,
  });

  await expect(
    page.getByRole("img", {
      name: "Andamento della log-likelihood del miglior restart",
    }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Parametri iniziali" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Parametri appresi" }),
  ).toBeVisible();
  await expect(page.getByLabel(/matrice di transizione/i)).toHaveCount(2);
  await expect(page.getByLabel(/matrice di emissione/i)).toHaveCount(2);
  await expect(page.getByRole("table", { name: "Riepilogo dei restart" })).toBeVisible();

  await openStep(page, "Dataset");
  const testSegmentResponsePromise = page.waitForResponse(
    isSuccessfulApiResponse("/api/dataset/segments/test-a-0001", "GET"),
  );
  await evaluationSelect.click();
  await evaluationSelect.fill("test-a-0001");
  await page.getByRole("option", { name: /^test-a-0001\b/ }).click();
  await testSegmentResponsePromise;
  await expect(page.getByText("test", { exact: true })).toBeVisible();

  const analysisResponsePromise = page.waitForResponse(
    isSuccessfulApiResponse("/api/models/analyze", "POST"),
  );
  await openStep(page, "Analisi");
  const analysisResponse = await analysisResponsePromise;
  expect(analysisResponse.request().postDataJSON()).toMatchObject({
    segment_id: "test-a-0001",
  });

  const trackLegend = page.getByLabel("Legenda delle tracce");
  await expect(trackLegend.getByText("Posterior GC-rich", { exact: true })).toBeVisible();
  await expect(trackLegend.getByText("Viterbi", { exact: true })).toBeVisible();
  await expect(trackLegend.getByText("UCSC CpG", { exact: true })).toBeVisible();
  await expect(page.getByText("F1", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("img", {
      name: /Confronto genomico tra posterior, Viterbi e UCSC CpG/,
    }),
  ).toBeVisible();

  await page.screenshot({
    path: "test-results/genomehmm-final.png",
    fullPage: true,
  });
});

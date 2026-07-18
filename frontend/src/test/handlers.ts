import { http, HttpResponse } from "msw";

const preview =
  "ACGTGCGTACATGCGTACGTACATGCGTACGTACATGCGTACGTACATGCGTACGTACATGCGTACGTACATGCGT".repeat(2).slice(
    0,
    80,
  );

export const validationSummary = {
  id: "validation-a-0001",
  chrom: "chr22",
  start: 18_000_000,
  end: 18_005_000,
  split: "validation",
  length: 5_000,
  gc_fraction: 0.56,
  sequence_preview: preview,
} as const;

export const testSummary = {
  id: "test-a-0001",
  chrom: "chr22",
  start: 25_000_000,
  end: 25_005_000,
  split: "test",
  length: 5_000,
  gc_fraction: 0.48,
  sequence_preview: preview,
} as const;

export const trainSummary = {
  id: "train-a-0001",
  chrom: "chr22",
  start: 10_000_000,
  end: 10_005_000,
  split: "train",
  length: 5_000,
  gc_fraction: 0.51,
  sequence_preview: preview,
} as const;

const parameters = {
  pi: [0.8, 0.2],
  transition: [
    [0.995, 0.005],
    [0.01, 0.99],
  ],
  emission: [
    [0.35, 0.15, 0.15, 0.35],
    [0.1, 0.4, 0.4, 0.1],
  ],
};

export const handlers = [
  http.get("/api/dataset/segments", () =>
    HttpResponse.json([trainSummary, validationSummary, testSummary]),
  ),
  http.get("/api/dataset/segments/:segmentId", ({ params }) => {
    const summary = [validationSummary, testSummary].find(
      (item) => item.id === params.segmentId,
    );
    if (!summary) {
      return HttpResponse.json({ detail: "segment not found" }, { status: 404 });
    }
    return HttpResponse.json({
      id: summary.id,
      chrom: summary.chrom,
      start: summary.start,
      end: summary.end,
      split: summary.split,
      length: summary.length,
      gc_fraction: summary.gc_fraction,
      sequence: preview.repeat(63).slice(0, 5_000),
    });
  }),
  http.post("/api/models/train", () =>
    HttpResponse.json({ task_id: "test-task-001" }),
  ),
  http.get("/api/models/train/:taskId", () =>
    HttpResponse.json({
      status: "completed",
      progress: null,
      result: {
        initial_parameters: parameters,
        parameters,
        history: [-6_900.25, -6_210.5],
        runs: [
          {
            run: 0,
            final_log_likelihood: -6_210.5,
            converged: true,
            iterations: 1,
          },
        ],
        converged: true,
        iterations: 1,
        gc_rich_state: 1,
        warnings: [],
      },
    }),
  ),
  http.post("/api/models/analyze", () =>
    HttpResponse.json({
      sequence: preview,
      log_likelihood: -105.2,
      mean_log_likelihood: -1.315,
      posterior_gc_rich: Array.from({ length: 80 }, () => 0.72),
      viterbi_path: Array.from({ length: 80 }, () => 1),
      viterbi_log_probability: -108.4,
      viterbi_intervals: [{ start: 0, end: 80 }],
      reference_intervals: [{ start: 12, end: 62 }],
      metrics: {
        tp: 50,
        fp: 30,
        tn: 0,
        fn: 0,
        precision: 0.625,
        recall: 1,
        f1: 0.7692307692307693,
      },
      gc_rich_state: 1,
    }),
  ),
];

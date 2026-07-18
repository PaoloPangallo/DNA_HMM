import { describe, expect, it } from "vitest";
import { runIceCreamHMM } from "../src/features/dataset/DatasetComparison";

describe("Ice Cream HMM (Eisner Hot/Cold Example)", () => {
  it("should return empty result for empty observations", () => {
    const result = runIceCreamHMM([]);
    expect(result.forwardProb).toBe(0);
    expect(result.viterbiPath).toEqual([]);
    expect(result.viterbiProb).toBe(0);
    expect(result.trellis).toEqual([]);
  });

  it("should correctly compute the PDF slides example (3, 1, 3)", () => {
    // 3, 1, 3 gelati
    const result = runIceCreamHMM([3, 1, 3]);

    // Forward probability should match 0.026264
    expect(result.forwardProb).toBeCloseTo(0.026264, 6);

    // Viterbi path should be Hot, Hot, Hot (0, 0, 0)
    expect(result.viterbiPath).toEqual(["Hot", "Hot", "Hot"]);

    // Viterbi path probability should match 0.012544
    expect(result.viterbiProb).toBeCloseTo(0.012544, 6);

    // Trellis should have 3 steps
    expect(result.trellis.length).toBe(3);

    // Check trellis values at step 1 (t=1, obs=3)
    // alpha_1(H) = 0.8 * 0.4 = 0.32
    // alpha_1(C) = 0.2 * 0.1 = 0.02
    expect(result.trellis[0].alphaHot).toBeCloseTo(0.32, 6);
    expect(result.trellis[0].alphaCold).toBeCloseTo(0.02, 6);
    expect(result.trellis[0].deltaHot).toBeCloseTo(0.32, 6);
    expect(result.trellis[0].deltaCold).toBeCloseTo(0.02, 6);

    // Check trellis values at step 2 (t=2, obs=1)
    // alpha_2(H) = (0.32 * 0.7 + 0.02 * 0.4) * 0.2 = 0.0464
    // alpha_2(C) = (0.32 * 0.3 + 0.02 * 0.6) * 0.5 = 0.054
    // delta_2(H) = max(0.32*0.7, 0.02*0.4) * 0.2 = 0.0448 (bp: Hot)
    // delta_2(C) = max(0.32*0.3, 0.02*0.6) * 0.5 = 0.048 (bp: Hot)
    expect(result.trellis[1].alphaHot).toBeCloseTo(0.0464, 6);
    expect(result.trellis[1].alphaCold).toBeCloseTo(0.054, 6);
    expect(result.trellis[1].deltaHot).toBeCloseTo(0.0448, 6);
    expect(result.trellis[1].deltaCold).toBeCloseTo(0.048, 6);
    expect(result.trellis[1].bpHot).toBe("Hot");
    expect(result.trellis[1].bpCold).toBe("Hot");

    // Check trellis values at step 3 (t=3, obs=3)
    // alpha_3(H) = (0.0464 * 0.7 + 0.054 * 0.4) * 0.4 = 0.021632
    // alpha_3(C) = (0.0464 * 0.3 + 0.054 * 0.6) * 0.1 = 0.004632
    // delta_3(H) = max(0.0448*0.7, 0.048*0.4) * 0.4 = 0.012544 (bp: Hot)
    // delta_3(C) = max(0.0448*0.3, 0.048*0.6) * 0.1 = 0.00288 (bp: Cold)
    expect(result.trellis[2].alphaHot).toBeCloseTo(0.021632, 6);
    expect(result.trellis[2].alphaCold).toBeCloseTo(0.004632, 6);
    expect(result.trellis[2].deltaHot).toBeCloseTo(0.012544, 6);
    expect(result.trellis[2].deltaCold).toBeCloseTo(0.00288, 6);
    expect(result.trellis[2].bpHot).toBe("Hot");
    expect(result.trellis[2].bpCold).toBe("Cold");
  });
});

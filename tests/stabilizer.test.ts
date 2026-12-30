import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { NUM_LANDMARKS } from "../src/tracker/landmarks";
import { loadGeometryFromNpz } from "../src/tracker/npzLoader";
import {
  buildRegionMasks,
  LandmarkStabilizer,
  OneEuroFilter,
  projectRotmatsSO3,
  REGION_SPECS,
} from "../src/tracker/stabilizer";

function buildSyntheticTrust(): Float32Array {
  const counts: Record<string, number> = {
    eyes: 34,
    iris: 16,
    lips_inner: 26,
    lips_outer: 46,
    eye_surround: 86,
    mouth_inner: 66,
    ears: 30,
    face_base: 425,
  };
  const trust = new Float32Array(NUM_LANDMARKS);
  let cursor = 0;
  for (const spec of REGION_SPECS) {
    const count = counts[spec.id];
    for (let i = 0; i < count; i += 1) {
      trust[cursor] = spec.trustValue;
      cursor += 1;
    }
  }
  return trust;
}

describe("stabilizer", () => {
  it("partitions the 729 landmarks across all 8 trust tiers (sum = 729)", () => {
    const trust = buildSyntheticTrust();
    const masks = buildRegionMasks(trust);
    const expectedCounts: Record<string, number> = {
      eyes: 34,
      iris: 16,
      lips_inner: 26,
      lips_outer: 46,
      eye_surround: 86,
      mouth_inner: 66,
      ears: 30,
      face_base: 425,
    };

    let total = 0;
    for (const spec of REGION_SPECS) {
      let sum = 0;
      for (let i = 0; i < NUM_LANDMARKS; i += 1) {
        sum += masks[spec.id][i];
      }
      expect(sum).toBe(expectedCounts[spec.id]);
      total += sum;
    }
    expect(total).toBe(729);
  });

  it("attenuates critical-point jitter while keeping non-critical points bit-for-bit identical", () => {
    const trust = buildSyntheticTrust();
    const stabilizer = new LandmarkStabilizer(trust); // default 122 critical pts
    expect(stabilizer.criticalIndices.length).toBe(122);

    const rotmats = new Float32Array([
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
    ]);
    const trans = new Float32Array([0, 0, 0.5]);

    const criticalDiffs: number[] = [];
    for (let frame = 0; frame < 30; frame += 1) {
      const pts = new Float32Array(NUM_LANDMARKS * 2);
      const jitter = frame % 2 === 0 ? 4.0 : -4.0;
      for (let i = 0; i < NUM_LANDMARKS; i += 1) {
        pts[i * 2] = 200 + i * 0.1 + jitter;
        pts[i * 2 + 1] = 150 + i * 0.05 - jitter;
      }
      const out = stabilizer.apply(pts, rotmats, trans, frame / 30);

      for (let i = 0; i < NUM_LANDMARKS; i += 1) {
        if (stabilizer.mask[i] === 0) {
          expect(out.points[i * 2]).toBe(pts[i * 2]);
          expect(out.points[i * 2 + 1]).toBe(pts[i * 2 + 1]);
        } else if (i === 0 && frame >= 5) {
          criticalDiffs.push(Math.abs(out.points[0] - 200));
        }
      }
    }

    const avgDeviation =
      criticalDiffs.reduce((a, b) => a + b, 0) / criticalDiffs.length;
    expect(avgDeviation).toBeLessThan(2.5); // attenuated well below +/-4.0 jitter
  });

  it("clamps dt to [1e-4, 1.0] and maintains OneEuroFilter monotonicity on a step", () => {
    const f1 = new OneEuroFilter(1.5, 0.02, 1.0);
    const f2 = new OneEuroFilter(1.5, 0.02, 1.0);
    f1.filter(new Float32Array([0]), 1 / 30);
    f2.filter(new Float32Array([0]), 1 / 30);

    // Negative / zero dt clamps to 1e-4
    const outNeg = f1.filter(new Float32Array([10]), -5.0);
    const outMin = f2.filter(new Float32Array([10]), 1e-4);
    expect(outNeg[0]).toBeCloseTo(outMin[0], 6);

    // Huge dt clamps to 1.0
    const outHuge = f1.filter(new Float32Array([10]), 999.0);
    const outMax = f2.filter(new Float32Array([10]), 1.0);
    expect(outHuge[0]).toBeCloseTo(outMax[0], 6);

    // Monotone step response
    const stepFilter = new OneEuroFilter(1.5, 0.0, 1.0);
    let prev = stepFilter.filter(new Float32Array([0]), 1 / 30)[0];
    for (let k = 0; k < 20; k += 1) {
      const next = stepFilter.filter(new Float32Array([100]), 1 / 30)[0];
      expect(next).toBeGreaterThanOrEqual(prev);
      expect(next).toBeLessThanOrEqual(100);
      prev = next;
    }
  });

  it("projects stabilized rotation matrices onto SO(3) with R^T R = I and det = +1", () => {
    const trust = buildSyntheticTrust();
    const stabilizer = new LandmarkStabilizer(trust, { stabilize_pose: true });
    const pts = new Float32Array(NUM_LANDMARKS * 2);
    const trans = new Float32Array([0, 0, 0.5]);

    const angleA = 0.2;
    const angleB = 0.65;
    const rotA = new Float32Array([
      Math.cos(angleA), -Math.sin(angleA), 0,
      Math.sin(angleA), Math.cos(angleA), 0,
      0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
    ]);
    const rotB = new Float32Array([
      Math.cos(angleB), -Math.sin(angleB), 0,
      Math.sin(angleB), Math.cos(angleB), 0,
      0, 0, 1,
      1, 0, 0, 0, Math.cos(0.3), -Math.sin(0.3), 0, Math.sin(0.3), Math.cos(0.3),
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
    ]);

    stabilizer.apply(pts, rotA, trans, 0.0);
    const out = stabilizer.apply(pts, rotB, trans, 1 / 30);

    for (let j = 0; j < 4; j += 1) {
      const m = out.rotmats.subarray(j * 9, j * 9 + 9);
      for (let r = 0; r < 3; r += 1) {
        for (let c = 0; c < 3; c += 1) {
          const dot = m[0 * 3 + r] * m[0 * 3 + c] + m[1 * 3 + r] * m[1 * 3 + c] + m[2 * 3 + r] * m[2 * 3 + c];
          expect(Math.abs(dot - (r === c ? 1 : 0))).toBeLessThan(1e-5);
        }
      }
      const det =
        m[0] * (m[4] * m[8] - m[5] * m[7]) -
        m[1] * (m[3] * m[8] - m[5] * m[6]) +
        m[2] * (m[3] * m[7] - m[4] * m[6]);
      expect(Math.abs(det - 1)).toBeLessThan(1e-5);
    }

    // Reflection matrix flips smallest singular value to enforce det = +1
    const reflected = projectRotmatsSO3(new Float32Array([-1, 0, 0, 0, 1, 0, 0, 0, 1]));
    const detRefl =
      reflected[0] * (reflected[4] * reflected[8] - reflected[5] * reflected[7]) -
      reflected[1] * (reflected[3] * reflected[8] - reflected[5] * reflected[6]) +
      reflected[2] * (reflected[3] * reflected[7] - reflected[4] * reflected[6]);
    expect(Math.abs(detRefl - 1)).toBeLessThan(1e-5);
  });

  const realNpzPath = path.resolve(process.cwd(), "geometry.npz");
  const maybeRealIt = fs.existsSync(realNpzPath) ? it : it.skip;

  maybeRealIt("verifies exact region counts against local geometry.npz", async () => {
    const geom = await loadGeometryFromNpz(new Uint8Array(fs.readFileSync(realNpzPath)));
    const stabilizer = new LandmarkStabilizer(geom.trust);
    const meta = stabilizer.getRegionMetadata();
    const counts = Object.fromEntries(meta.map((m) => [m.id, m.count]));
    expect(counts).toEqual({
      eyes: 34,
      iris: 16,
      lips_inner: 26,
      lips_outer: 46,
      eye_surround: 86,
      mouth_inner: 66,
      ears: 30,
      face_base: 425,
    });
  });
});

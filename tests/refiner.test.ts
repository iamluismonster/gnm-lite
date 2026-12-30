import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { NUM_LANDMARKS } from "../src/tracker/landmarks";
import { loadGeometryFromNpz } from "../src/tracker/npzLoader";
import {
  ACTIVE_MODES,
  IRIS_INDICES,
  Refiner,
  rodrigues,
  solveLinearSystem,
  type RawParamsEstimate,
} from "../src/tracker/refiner";
import type { GeometryData } from "../src/tracker/types";
import golden from "./fixtures/golden_example.json";

function makeSyntheticGeometry(): GeometryData {
  const landmark_indices = new Int32Array(NUM_LANDMARKS);
  const trust = new Float32Array(NUM_LANDMARKS).fill(1.0);
  const template = new Float32Array(NUM_LANDMARKS * 3);
  for (let n = 0; n < NUM_LANDMARKS; n += 1) {
    landmark_indices[n] = n;
    const angle = (n / NUM_LANDMARKS) * Math.PI * 2;
    template[n * 3 + 0] = 0.06 * Math.cos(angle);
    template[n * 3 + 1] = 0.08 * Math.sin(angle);
    template[n * 3 + 2] = 0.02 * Math.sin(angle * 2);
  }
  const joints = new Float32Array([
    0, 0, 0,
    0, 0.02, 0,
    -0.03, 0.03, 0.02,
    0.03, 0.03, 0.02,
  ]);
  const joint_basis = new Float32Array(253 * 12);
  const weights = new Float32Array(NUM_LANDMARKS * 4);
  for (let n = 0; n < NUM_LANDMARKS; n += 1) {
    weights[n * 4 + 1] = 1.0; // bound to head joint
  }
  const identity_basis = new Float32Array(253 * 2187);
  const expression_basis = new Float32Array(383 * 2187);
  for (let n = 0; n < NUM_LANDMARKS; n += 1) {
    expression_basis[0 * 2187 + n * 3 + 1] = 0.001;
  }
  return {
    landmark_indices,
    trust,
    template,
    joints,
    joint_basis,
    weights,
    identity_basis,
    expression_basis,
  };
}

function flatten3x3List(mats: number[][][]): Float32Array {
  const out = new Float32Array(mats.length * 9);
  for (let i = 0; i < mats.length; i += 1) {
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        out[i * 9 + r * 3 + c] = mats[i][r][c];
      }
    }
  }
  return out;
}

function flattenPoints(pts: number[][]): Float32Array {
  const out = new Float32Array(pts.length * 2);
  for (let i = 0; i < pts.length; i += 1) {
    out[i * 2] = pts[i][0];
    out[i * 2 + 1] = pts[i][1];
  }
  return out;
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let max = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
  }
  return max;
}

describe("Refiner", () => {
  it("defines 100 active modes, 8 iris vertices per eye, valid Rodrigues, and linear solve", () => {
    expect(ACTIVE_MODES.length).toBe(100);
    expect(IRIS_INDICES[0].length).toBe(8);
    expect(IRIS_INDICES[1].length).toBe(8);

    const r = rodrigues(0.12, -0.08, 0.05);
    // R^T R = I
    for (let i = 0; i < 3; i += 1) {
      for (let j = 0; j < 3; j += 1) {
        const dot = r[0 * 3 + i] * r[0 * 3 + j] + r[1 * 3 + i] * r[1 * 3 + j] + r[2 * 3 + i] * r[2 * 3 + j];
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 5);
      }
    }

    const rSmall = rodrigues(1e-10, -2e-10, 3e-10);
    expect(rSmall[0]).toBeCloseTo(1, 6);

    const a = new Float64Array([
      4, 1, 0,
      1, 3, 1,
      0, 1, 2,
    ]);
    const b = new Float64Array([5, 6, 4]);
    const x = solveLinearSystem(a, b, 3);
    expect(x[0]).toBeCloseTo(17 / 18, 5);
    expect(x[1]).toBeCloseTo(22 / 18, 5);
    expect(x[2]).toBeCloseTo(25 / 18, 5);
  });

  it("rejects min(verts[:,2]) < 0.03 and post-IRLS errors > 0.055 * max(ptp) without corrupting state", () => {
    const geom = makeSyntheticGeometry();
    const refiner = new Refiner(geom);
    const camera = new Float32Array([500, 0, 320, 0, 500, 240, 0, 0, 1]);
    const inside = new Uint8Array(NUM_LANDMARKS).fill(1);
    const sigma = new Float32Array(NUM_LANDMARKS).fill(0.003);

    const identityRot = new Float32Array([
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
      1, 0, 0, 0, 1, 0, 0, 0, 1,
    ]);

    // 1) Depth < 0.03 rejection
    const tooClose: RawParamsEstimate = {
      expression: new Float32Array(383),
      identity: new Float32Array(253),
      rotations: identityRot,
      translation: new Float32Array([0, 0, 0.01]),
    };
    const dummyPoints = new Float32Array(NUM_LANDMARKS * 2);
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      dummyPoints[i * 2] = 320 + (i % 20);
      dummyPoints[i * 2 + 1] = 240 + Math.floor(i / 20);
    }
    expect(refiner.refine(tooClose, dummyPoints, sigma, inside, camera)).toBeNull();
    expect(refiner.previous).toBeNull();

    // 2) Residual > 0.055 * max(ptp) rejection
    const farWrongPoints = new Float32Array(NUM_LANDMARKS * 2);
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      farWrongPoints[i * 2] = 50 + (i % 10);
      farWrongPoints[i * 2 + 1] = 50 + Math.floor(i / 73);
    }
    const normalDepth: RawParamsEstimate = {
      expression: new Float32Array(383),
      identity: new Float32Array(253),
      rotations: identityRot,
      translation: new Float32Array([0, 0, 0.5]),
    };
    expect(refiner.refine(normalDepth, farWrongPoints, sigma, inside, camera)).toBeNull();
    expect(refiner.previous).toBeNull();
  });

  const realNpzPath = path.resolve(process.cwd(), "geometry.npz");
  const maybeRealIt = fs.existsSync(realNpzPath) ? it : it.skip;

  maybeRealIt("matches golden_example.json Refiner outputs (< 1e-4 params/rot, < 1e-2 px points)", async () => {
    const geom = await loadGeometryFromNpz(new Uint8Array(fs.readFileSync(realNpzPath)));
    const refiner = new Refiner(geom);

    const points = flattenPoints(golden.points);
    const sigma = new Float32Array(golden.sigma);
    const inside = Uint8Array.from(golden.inside);
    const camera = new Float32Array(golden.camera_to_image.flat());

    const rawEstimate: RawParamsEstimate = {
      expression: new Float32Array(golden.raw_params.expression),
      identity: new Float32Array(golden.raw_params.identity),
      rotations: flatten3x3List(golden.raw_params.rotmats),
      translation: new Float32Array(golden.raw_params.translation),
    };

    // Frame 1 (no previous temporal damping) -> exact parity with golden_example.json
    const out1 = refiner.refine(rawEstimate, points, sigma, inside, camera);
    expect(out1).not.toBeNull();
    expect(refiner.previous).not.toBeNull();

    expect(maxAbsDiff(out1!.expression, golden.refined_frame1.expression)).toBeLessThan(1e-4);
    expect(maxAbsDiff(out1!.identity, golden.refined_frame1.identity)).toBeLessThan(1e-4);
    expect(maxAbsDiff(out1!.rotations, flatten3x3List(golden.refined_frame1.rotmats))).toBeLessThan(1e-4);
    expect(maxAbsDiff(out1!.translation, golden.refined_frame1.translation)).toBeLessThan(1e-4);

    // Reprojected 3D skinned landmarks parity (< 1e-2 px)
    const { verts: tsVerts } = refiner.skin(out1!.expression, out1!.rotations, out1!.translation);
    const goldRefiner = new Refiner(geom);
    goldRefiner.updateIdentity(new Float32Array(golden.refined_frame1.identity), true);
    const { verts: goldVerts } = goldRefiner.skin(
      new Float32Array(golden.refined_frame1.expression),
      flatten3x3List(golden.refined_frame1.rotmats),
      new Float32Array(golden.refined_frame1.translation)
    );

    const f = camera[0];
    const cx = camera[2];
    const cy = camera[5];
    let maxPxDiff = 0;
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      const tx = (tsVerts[i * 3] / tsVerts[i * 3 + 2]) * f + cx;
      const ty = (tsVerts[i * 3 + 1] / tsVerts[i * 3 + 2]) * f + cy;
      const gx = (goldVerts[i * 3] / goldVerts[i * 3 + 2]) * f + cx;
      const gy = (goldVerts[i * 3 + 1] / goldVerts[i * 3 + 2]) * f + cy;
      const dist = Math.hypot(tx - gx, ty - gy);
      if (dist > maxPxDiff) maxPxDiff = dist;
    }
    expect(maxPxDiff).toBeLessThan(1e-2);

    // Frame 2 applies 2.75 * (previous - expression[ACTIVE]) temporal damping
    const out2 = refiner.refine(rawEstimate, points, sigma, inside, camera);
    expect(out2).not.toBeNull();
    const diffWithPrevious = maxAbsDiff(out2!.expression, out1!.expression);
    expect(diffWithPrevious).toBeGreaterThan(0.01);
    expect(diffWithPrevious).toBeLessThan(0.5);
  });
});

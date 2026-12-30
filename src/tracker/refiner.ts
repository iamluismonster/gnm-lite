import { computeMedian, NUM_LANDMARKS } from "./landmarks";
import type { GeometryData } from "./types";

export const ACTIVE_MODES: readonly number[] = (() => {
  const modes: number[] = [];
  for (let i = 0; i < 20; i += 1) modes.push(i);
  for (let i = 100; i < 120; i += 1) modes.push(i);
  for (let i = 200; i < 252; i += 1) modes.push(i);
  for (let i = 350; i < 358; i += 1) modes.push(i);
  return modes;
})();

export const IRIS_INDICES: readonly [readonly number[], readonly number[]] = [
  [291, 292, 293, 294, 295, 296, 297, 298],
  [647, 648, 649, 650, 651, 652, 653, 654],
];

const NUM_IDENTITY = 253;
const NUM_EXPRESSION = 383;
const NUM_ACTIVE = ACTIVE_MODES.length; // 100
const NUM_UNKNOWNS = NUM_ACTIVE + 6; // 106
const MIN_DEPTH_METERS = 0.03;
const MAX_ERROR_PTP_RATIO = 0.055;

export interface RawParamsEstimate {
  expression: Float32Array;
  identity: Float32Array;
  rotations: Float32Array;
  translation: Float32Array;
}

export function rodrigues(
  rx: number,
  ry: number,
  rz: number,
  out = new Float32Array(9)
): Float32Array {
  const theta = Math.hypot(rx, ry, rz);
  if (theta < 1e-8) {
    out[0] = 1;
    out[1] = -rz;
    out[2] = ry;
    out[3] = rz;
    out[4] = 1;
    out[5] = -rx;
    out[6] = -ry;
    out[7] = rx;
    out[8] = 1;
    return out;
  }

  const invTheta = 1 / theta;
  const kx = rx * invTheta;
  const ky = ry * invTheta;
  const kz = rz * invTheta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const oneMinusC = 1 - c;

  out[0] = c + kx * kx * oneMinusC;
  out[1] = kx * ky * oneMinusC - kz * s;
  out[2] = kx * kz * oneMinusC + ky * s;
  out[3] = ky * kx * oneMinusC + kz * s;
  out[4] = c + ky * ky * oneMinusC;
  out[5] = ky * kz * oneMinusC - kx * s;
  out[6] = kz * kx * oneMinusC - ky * s;
  out[7] = kz * ky * oneMinusC + kx * s;
  out[8] = c + kz * kz * oneMinusC;
  return out;
}

export function solveLinearSystem(
  matrix: Float64Array,
  rhs: Float64Array,
  n: number
): Float64Array {
  const a = new Float64Array(matrix);
  const b = new Float64Array(rhs);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let pivotAbs = Math.abs(a[col * n + col]);
    for (let row = col + 1; row < n; row += 1) {
      const val = Math.abs(a[row * n + col]);
      if (val > pivotAbs) {
        pivotAbs = val;
        pivotRow = row;
      }
    }

    if (pivotRow !== col) {
      const rowA = col * n;
      const rowB = pivotRow * n;
      for (let k = col; k < n; k += 1) {
        const tmp = a[rowA + k];
        a[rowA + k] = a[rowB + k];
        a[rowB + k] = tmp;
      }
      const tmpB = b[col];
      b[col] = b[pivotRow];
      b[pivotRow] = tmpB;
    }

    const diag = a[col * n + col];
    if (Math.abs(diag) < 1e-15) {
      continue;
    }

    const invDiag = 1 / diag;
    for (let row = col + 1; row < n; row += 1) {
      const factor = a[row * n + col] * invDiag;
      if (factor === 0) {
        continue;
      }
      const rowBase = row * n;
      const colBase = col * n;
      a[rowBase + col] = 0;
      for (let k = col + 1; k < n; k += 1) {
        a[rowBase + k] -= factor * a[colBase + k];
      }
      b[row] -= factor * b[col];
    }
  }

  const x = new Float64Array(n);
  for (let row = n - 1; row >= 0; row -= 1) {
    let sum = b[row];
    const rowBase = row * n;
    for (let k = row + 1; k < n; k += 1) {
      sum -= a[rowBase + k] * x[k];
    }
    const diag = a[rowBase + row];
    x[row] = Math.abs(diag) < 1e-15 ? 0 : sum / diag;
  }
  return x;
}

function mulMat3(
  a: ArrayLike<number>,
  aOffset: number,
  b: ArrayLike<number>,
  bOffset: number,
  out: Float32Array,
  outOffset: number
): void {
  const a00 = a[aOffset];
  const a01 = a[aOffset + 1];
  const a02 = a[aOffset + 2];
  const a10 = a[aOffset + 3];
  const a11 = a[aOffset + 4];
  const a12 = a[aOffset + 5];
  const a20 = a[aOffset + 6];
  const a21 = a[aOffset + 7];
  const a22 = a[aOffset + 8];

  const b00 = b[bOffset];
  const b01 = b[bOffset + 1];
  const b02 = b[bOffset + 2];
  const b10 = b[bOffset + 3];
  const b11 = b[bOffset + 4];
  const b12 = b[bOffset + 5];
  const b20 = b[bOffset + 6];
  const b21 = b[bOffset + 7];
  const b22 = b[bOffset + 8];

  out[outOffset] = a00 * b00 + a01 * b10 + a02 * b20;
  out[outOffset + 1] = a00 * b01 + a01 * b11 + a02 * b21;
  out[outOffset + 2] = a00 * b02 + a01 * b12 + a02 * b22;
  out[outOffset + 3] = a10 * b00 + a11 * b10 + a12 * b20;
  out[outOffset + 4] = a10 * b01 + a11 * b11 + a12 * b21;
  out[outOffset + 5] = a10 * b02 + a11 * b12 + a12 * b22;
  out[outOffset + 6] = a20 * b00 + a21 * b10 + a22 * b20;
  out[outOffset + 7] = a20 * b01 + a21 * b11 + a22 * b21;
  out[outOffset + 8] = a20 * b02 + a21 * b12 + a22 * b22;
}

function medianLengthInside(
  vec2: Float32Array,
  inside: Uint8Array,
  insideCount: number
): number {
  if (insideCount === 0) {
    return 0;
  }
  const lengths = new Float64Array(insideCount);
  let k = 0;
  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    if (inside[i]) {
      lengths[k] = Math.hypot(vec2[i * 2], vec2[i * 2 + 1]);
      k += 1;
    }
  }
  return computeMedian(lengths);
}

function maxPtp2D(points: Float32Array): number {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    const x = points[i * 2];
    const y = points[i * 2 + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return Math.max(maxX - minX, maxY - minY);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export class Refiner {
  readonly geometry: GeometryData;
  /** Contiguous (729 * 3 * 100) basis in millimetres: index = (n * 3 + c) * 100 + m */
  private readonly basis: Float32Array;
  private readonly stiffness: Float64Array;

  identity: Float32Array | null = null;
  previous: Float32Array | null = null;
  count = 0;
  neutral = new Float32Array(NUM_LANDMARKS * 3);
  joints = new Float32Array(4 * 3);

  // Reusable scratch buffers to minimize GC churn per frame.
  private readonly design = new Float64Array(NUM_LANDMARKS * 2 * NUM_UNKNOWNS);
  private readonly target = new Float64Array(NUM_LANDMARKS * 2);
  private readonly rest = new Float64Array(NUM_LANDMARKS * 2);
  private readonly system = new Float64Array(NUM_UNKNOWNS * NUM_UNKNOWNS);
  private readonly rhs = new Float64Array(NUM_UNKNOWNS);
  private readonly pull = new Float64Array(NUM_UNKNOWNS);
  private readonly weight = new Float64Array(NUM_LANDMARKS);
  private readonly xy = new Float32Array(NUM_LANDMARKS * 2);
  private readonly error = new Float32Array(NUM_LANDMARKS * 2);
  private readonly refined = new Float32Array(NUM_LANDMARKS * 3);

  constructor(geometry: GeometryData) {
    this.geometry = geometry;
    this.basis = new Float32Array(NUM_LANDMARKS * 3 * NUM_ACTIVE);
    const exprBasis = geometry.expression_basis;
    const stride = NUM_LANDMARKS * 3;
    for (let m = 0; m < NUM_ACTIVE; m += 1) {
      const modeOffset = ACTIVE_MODES[m] * stride;
      for (let vc = 0; vc < stride; vc += 1) {
        this.basis[vc * NUM_ACTIVE + m] = exprBasis[modeOffset + vc] * 1000.0;
      }
    }

    this.stiffness = new Float64Array(NUM_UNKNOWNS);
    this.stiffness.fill(9.0, 0, NUM_ACTIVE);
    this.stiffness[NUM_ACTIVE + 0] = 6.0;
    this.stiffness[NUM_ACTIVE + 1] = 6.0;
    this.stiffness[NUM_ACTIVE + 2] = 1.0;
    this.stiffness[NUM_ACTIVE + 3] = 2.0;
    this.stiffness[NUM_ACTIVE + 4] = 2.0;
    this.stiffness[NUM_ACTIVE + 5] = 2.0;

    this.reset();
  }

  reset(): void {
    this.identity = null;
    this.previous = null;
    this.count = 0;
    this.neutral.set(this.geometry.template);
    this.joints.set(this.geometry.joints);
  }

  updateIdentity(identity: Float32Array, whole: boolean): void {
    if (this.identity !== null && !whole) {
      return;
    }
    let sqSum = 0;
    for (let i = 0; i < NUM_IDENTITY; i += 1) {
      const v = identity[i];
      sqSum += v * v;
    }
    const rms = Math.sqrt(sqSum / NUM_IDENTITY);
    const invNorm = 1.0 / Math.max(1.0, rms / 1.5);

    this.count += 1;
    const share = Math.max(1.0 / this.count, 0.0025);
    if (this.identity === null) {
      this.identity = new Float32Array(NUM_IDENTITY);
      for (let i = 0; i < NUM_IDENTITY; i += 1) {
        this.identity[i] = identity[i] * invNorm;
      }
    } else {
      for (let i = 0; i < NUM_IDENTITY; i += 1) {
        const scaled = identity[i] * invNorm;
        this.identity[i] += share * (scaled - this.identity[i]);
      }
    }

    const g = this.geometry;
    this.neutral.set(g.template);
    const idStride = NUM_LANDMARKS * 3;
    for (let m = 0; m < NUM_IDENTITY; m += 1) {
      const coeff = this.identity[m];
      if (coeff === 0) continue;
      const base = m * idStride;
      for (let k = 0; k < idStride; k += 1) {
        this.neutral[k] += coeff * g.identity_basis[base + k];
      }
    }

    this.joints.set(g.joints);
    for (let m = 0; m < NUM_IDENTITY; m += 1) {
      const coeff = this.identity[m];
      if (coeff === 0) continue;
      const base = m * 12;
      for (let k = 0; k < 12; k += 1) {
        this.joints[k] += coeff * g.joint_basis[base + k];
      }
    }
  }

  skin(
    expression: Float32Array,
    rotations: Float32Array,
    translation: Float32Array
  ): {
    verts: Float32Array;
    turn: Float32Array;
    pose: Float32Array;
    world: Float32Array;
  } {
    const g = this.geometry;
    const stride = NUM_LANDMARKS * 3;
    const local = new Float32Array(this.neutral);
    for (let m = 0; m < NUM_EXPRESSION; m += 1) {
      const coeff = expression[m];
      if (coeff === 0) continue;
      const base = m * stride;
      for (let k = 0; k < stride; k += 1) {
        local[k] += coeff * g.expression_basis[base + k];
      }
    }

    const pose = new Float32Array(rotations);
    const world = new Float32Array(this.joints);
    world[0] += translation[0];
    world[1] += translation[1];
    world[2] += translation[2];

    const tmpPose = new Float32Array(9);
    const links: readonly [number, number][] = [
      [1, 0],
      [2, 1],
      [3, 1],
    ];
    for (const [joint, parent] of links) {
      const pPoseOff = parent * 9;
      const jPoseOff = joint * 9;
      mulMat3(pose, pPoseOff, pose, jPoseOff, tmpPose, 0);
      pose.set(tmpPose, jPoseOff);

      const jOff = joint * 3;
      const pOff = parent * 3;
      const dx = this.joints[jOff] - this.joints[pOff];
      const dy = this.joints[jOff + 1] - this.joints[pOff + 1];
      const dz = this.joints[jOff + 2] - this.joints[pOff + 2];

      world[jOff] =
        world[pOff] +
        pose[pPoseOff] * dx +
        pose[pPoseOff + 1] * dy +
        pose[pPoseOff + 2] * dz;
      world[jOff + 1] =
        world[pOff + 1] +
        pose[pPoseOff + 3] * dx +
        pose[pPoseOff + 4] * dy +
        pose[pPoseOff + 5] * dz;
      world[jOff + 2] =
        world[pOff + 2] +
        pose[pPoseOff + 6] * dx +
        pose[pPoseOff + 7] * dy +
        pose[pPoseOff + 8] * dz;
    }

    const shift = new Float32Array(12);
    for (let j = 0; j < 4; j += 1) {
      const pOff = j * 9;
      const jOff = j * 3;
      const jx = this.joints[jOff];
      const jy = this.joints[jOff + 1];
      const jz = this.joints[jOff + 2];
      shift[jOff] =
        world[jOff] -
        (pose[pOff] * jx + pose[pOff + 1] * jy + pose[pOff + 2] * jz);
      shift[jOff + 1] =
        world[jOff + 1] -
        (pose[pOff + 3] * jx + pose[pOff + 4] * jy + pose[pOff + 5] * jz);
      shift[jOff + 2] =
        world[jOff + 2] -
        (pose[pOff + 6] * jx + pose[pOff + 7] * jy + pose[pOff + 8] * jz);
    }

    const turn = new Float32Array(NUM_LANDMARKS * 9);
    const verts = new Float32Array(NUM_LANDMARKS * 3);
    const weights = g.weights;

    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      const wOff = n * 4;
      const w0 = weights[wOff];
      const w1 = weights[wOff + 1];
      const w2 = weights[wOff + 2];
      const w3 = weights[wOff + 3];

      const tOff = n * 9;
      for (let k = 0; k < 9; k += 1) {
        turn[tOff + k] =
          w0 * pose[k] +
          w1 * pose[9 + k] +
          w2 * pose[18 + k] +
          w3 * pose[27 + k];
      }

      const vOff = n * 3;
      const lx = local[vOff];
      const ly = local[vOff + 1];
      const lz = local[vOff + 2];

      const sx = w0 * shift[0] + w1 * shift[3] + w2 * shift[6] + w3 * shift[9];
      const sy = w0 * shift[1] + w1 * shift[4] + w2 * shift[7] + w3 * shift[10];
      const sz = w0 * shift[2] + w1 * shift[5] + w2 * shift[8] + w3 * shift[11];

      verts[vOff] =
        turn[tOff] * lx + turn[tOff + 1] * ly + turn[tOff + 2] * lz + sx;
      verts[vOff + 1] =
        turn[tOff + 3] * lx + turn[tOff + 4] * ly + turn[tOff + 5] * lz + sy;
      verts[vOff + 2] =
        turn[tOff + 6] * lx + turn[tOff + 7] * ly + turn[tOff + 8] * lz + sz;
    }

    return { verts, turn, pose, world };
  }

  refine(
    estimate: RawParamsEstimate,
    points: Float32Array,
    sigma: Float32Array,
    inside: Uint8Array,
    camera: Float32Array
  ): RawParamsEstimate | null {
    let insideCount = 0;
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      if (inside[i]) insideCount += 1;
    }
    this.updateIdentity(estimate.identity, insideCount / NUM_LANDMARKS >= 0.9);

    const expression = new Float32Array(estimate.expression);
    const rotations = new Float32Array(estimate.rotations);
    const g = this.geometry;

    // Anchor head joint to the network's shape placement.
    const own = new Float32Array(g.joints);
    for (let m = 0; m < NUM_IDENTITY; m += 1) {
      const coeff = estimate.identity[m];
      if (coeff === 0) continue;
      const base = m * 12;
      for (let k = 0; k < 12; k += 1) {
        own[k] += coeff * g.joint_basis[base + k];
      }
    }

    const odx = own[3] - own[0];
    const ody = own[4] - own[1];
    const odz = own[5] - own[2];
    const cx =
      own[0] +
      estimate.translation[0] +
      rotations[0] * odx +
      rotations[1] * ody +
      rotations[2] * odz;
    const cy =
      own[1] +
      estimate.translation[1] +
      rotations[3] * odx +
      rotations[4] * ody +
      rotations[5] * odz;
    const cz =
      own[2] +
      estimate.translation[2] +
      rotations[6] * odx +
      rotations[7] * ody +
      rotations[8] * odz;

    const adx = this.joints[3] - this.joints[0];
    const ady = this.joints[4] - this.joints[1];
    const adz = this.joints[5] - this.joints[2];
    const translation = new Float32Array([
      cx - (rotations[0] * adx + rotations[1] * ady + rotations[2] * adz) - this.joints[0],
      cy - (rotations[3] * adx + rotations[4] * ady + rotations[5] * adz) - this.joints[1],
      cz - (rotations[6] * adx + rotations[7] * ady + rotations[8] * adz) - this.joints[2],
    ]);

    const { verts, turn, pose, world } = this.skin(expression, rotations, translation);

    let minZ = Infinity;
    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      const z = verts[n * 3 + 2];
      if (z < minZ) minZ = z;
    }
    if (!Number.isFinite(minZ) || minZ < MIN_DEPTH_METERS) {
      return null;
    }

    const f = camera[0];
    const midX = camera[2];
    const midY = camera[5];

    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      const vOff = n * 3;
      const n2 = n * 2;
      const z = verts[vOff + 2];
      const u = verts[vOff] / z;
      const v = verts[vOff + 1] / z;
      this.xy[n2] = u;
      this.xy[n2 + 1] = v;
      if (inside[n]) {
        this.error[n2] = points[n2] - (u * f + midX);
        this.error[n2 + 1] = points[n2 + 1] - (v * f + midY);
      } else {
        this.error[n2] = 0;
        this.error[n2 + 1] = 0;
      }
    }

    const before = medianLengthInside(this.error, inside, insideCount);

    // Build 729 x 2 x 106 design matrix and target vector.
    const zToMm = 1000.0 / f;
    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      const vOff = n * 3;
      const n2 = n * 2;
      const z = verts[vOff + 2];
      const u = this.xy[n2];
      const v = this.xy[n2 + 1];

      const scaleZ = z * zToMm;
      this.target[n2] = this.error[n2] * scaleZ;
      this.target[n2 + 1] = this.error[n2 + 1] * scaleZ;

      const tOff = n * 9;
      const pt00 = turn[tOff] - u * turn[tOff + 6];
      const pt01 = turn[tOff + 1] - u * turn[tOff + 7];
      const pt02 = turn[tOff + 2] - u * turn[tOff + 8];
      const pt10 = turn[tOff + 3] - v * turn[tOff + 6];
      const pt11 = turn[tOff + 4] - v * turn[tOff + 7];
      const pt12 = turn[tOff + 5] - v * turn[tOff + 8];

      const dRow0 = n2 * NUM_UNKNOWNS;
      const dRow1 = (n2 + 1) * NUM_UNKNOWNS;
      const b0 = vOff * NUM_ACTIVE;
      const b1 = (vOff + 1) * NUM_ACTIVE;
      const b2 = (vOff + 2) * NUM_ACTIVE;

      for (let m = 0; m < NUM_ACTIVE; m += 1) {
        const bx = this.basis[b0 + m];
        const by = this.basis[b1 + m];
        const bz = this.basis[b2 + m];
        this.design[dRow0 + m] = pt00 * bx + pt01 * by + pt02 * bz;
        this.design[dRow1 + m] = pt10 * bx + pt11 * by + pt12 * bz;
      }

      const rx = (verts[vOff] - cx) * 10.0;
      const ry = (verts[vOff + 1] - cy) * 10.0;
      const rz = (verts[vOff + 2] - cz) * 10.0;

      this.design[dRow0 + 100] = 1.0;
      this.design[dRow0 + 101] = 0.0;
      this.design[dRow0 + 102] = -u;
      this.design[dRow0 + 103] = -u * ry;
      this.design[dRow0 + 104] = rz + u * rx;
      this.design[dRow0 + 105] = -ry;

      this.design[dRow1 + 100] = 0.0;
      this.design[dRow1 + 101] = 1.0;
      this.design[dRow1 + 102] = -v;
      this.design[dRow1 + 103] = -rz - v * ry;
      this.design[dRow1 + 104] = v * rx;
      this.design[dRow1 + 105] = rx;
    }

    const insideSigmas = new Float64Array(insideCount);
    let sk = 0;
    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      if (inside[n]) {
        insideSigmas[sk] = sigma[n];
        sk += 1;
      }
    }
    const sigmaScale = Math.max(computeMedian(insideSigmas), 1e-6);

    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      if (!inside[n]) {
        this.weight[n] = 0;
      } else {
        const ratio = sigma[n] / sigmaScale;
        this.weight[n] = (g.trust[n] * 2.0) / (1.0 + ratio * ratio);
      }
    }

    this.pull.fill(0);
    if (this.previous !== null) {
      for (let m = 0; m < NUM_ACTIVE; m += 1) {
        this.pull[m] = 2.75 * (this.previous[m] - expression[ACTIVE_MODES[m]]);
      }
    }

    this.rest.set(this.target);
    let step: Float64Array = new Float64Array(NUM_UNKNOWNS);

    for (let pass = 0; pass < 2; pass += 1) {
      this.system.fill(0);
      this.rhs.set(this.pull);

      for (let n = 0; n < NUM_LANDMARKS; n += 1) {
        const baseW = this.weight[n];
        if (baseW <= 0) continue;
        const n2 = n * 2;
        const rLen = Math.hypot(this.rest[n2], this.rest[n2 + 1]);
        const w = baseW * Math.min(1.0, 3.0 / Math.max(rLen, 1e-3));

        const d0 = n2 * NUM_UNKNOWNS;
        const d1 = (n2 + 1) * NUM_UNKNOWNS;
        const t0 = this.target[n2] * w;
        const t1 = this.target[n2 + 1] * w;

        for (let i = 0; i < NUM_UNKNOWNS; i += 1) {
          const a0 = this.design[d0 + i];
          const a1 = this.design[d1 + i];
          this.rhs[i] += a0 * t0 + a1 * t1;
          const wa0 = a0 * w;
          const wa1 = a1 * w;
          const sysRow = i * NUM_UNKNOWNS;
          for (let j = i; j < NUM_UNKNOWNS; j += 1) {
            this.system[sysRow + j] += wa0 * this.design[d0 + j] + wa1 * this.design[d1 + j];
          }
        }
      }

      for (let i = 0; i < NUM_UNKNOWNS; i += 1) {
        const sysRow = i * NUM_UNKNOWNS;
        this.system[sysRow + i] += this.stiffness[i];
        for (let j = 0; j < i; j += 1) {
          this.system[sysRow + j] = this.system[j * NUM_UNKNOWNS + i];
        }
      }

      step = solveLinearSystem(this.system, this.rhs, NUM_UNKNOWNS);

      for (let r = 0; r < NUM_LANDMARKS * 2; r += 1) {
        let dot = 0;
        const dRow = r * NUM_UNKNOWNS;
        for (let c = 0; c < NUM_UNKNOWNS; c += 1) {
          dot += this.design[dRow + c] * step[c];
        }
        this.rest[r] = this.target[r] - dot;
      }
    }

    for (let m = 0; m < NUM_ACTIVE; m += 1) {
      step[m] = clamp(step[m], -1.8, 1.8);
    }
    step[100] = clamp(step[100], -80, 80);
    step[101] = clamp(step[101], -80, 80);
    step[102] = clamp(step[102], -80, 80);
    step[103] = clamp(step[103], -14, 14);
    step[104] = clamp(step[104], -14, 14);
    step[105] = clamp(step[105], -14, 14);

    let fix = rodrigues(step[103] * 0.01, step[104] * 0.01, step[105] * 0.01);
    let movedX = cx + step[100] * 0.001;
    let movedY = cy + step[101] * 0.001;
    let movedZ = cz + step[102] * 0.001;

    for (let n = 0; n < NUM_LANDMARKS; n += 1) {
      const vOff = n * 3;
      const b0 = vOff * NUM_ACTIVE;
      const b1 = (vOff + 1) * NUM_ACTIVE;
      const b2 = (vOff + 2) * NUM_ACTIVE;
      let bx = 0;
      let by = 0;
      let bz = 0;
      for (let m = 0; m < NUM_ACTIVE; m += 1) {
        const s = step[m];
        bx += this.basis[b0 + m] * s;
        by += this.basis[b1 + m] * s;
        bz += this.basis[b2 + m] * s;
      }

      const tOff = n * 9;
      const bendX = (turn[tOff] * bx + turn[tOff + 1] * by + turn[tOff + 2] * bz) * 0.001;
      const bendY = (turn[tOff + 3] * bx + turn[tOff + 4] * by + turn[tOff + 5] * bz) * 0.001;
      const bendZ = (turn[tOff + 6] * bx + turn[tOff + 7] * by + turn[tOff + 8] * bz) * 0.001;

      const rx = verts[vOff] - cx + bendX;
      const ry = verts[vOff + 1] - cy + bendY;
      const rz = verts[vOff + 2] - cz + bendZ;

      const fx = fix[0] * rx + fix[1] * ry + fix[2] * rz + movedX;
      const fy = fix[3] * rx + fix[4] * ry + fix[5] * rz + movedY;
      const fz = fix[6] * rx + fix[7] * ry + fix[8] * rz + movedZ;

      this.refined[vOff] = fx;
      this.refined[vOff + 1] = fy;
      this.refined[vOff + 2] = fz;

      const n2 = n * 2;
      if (inside[n]) {
        this.error[n2] = points[n2] - ((fx / fz) * f + midX);
        this.error[n2 + 1] = points[n2 + 1] - ((fy / fz) * f + midY);
      } else {
        this.error[n2] = 0;
        this.error[n2 + 1] = 0;
      }
    }

    let after = medianLengthInside(this.error, inside, insideCount);
    let outTranslation: Float32Array;
    if (after <= before) {
      for (let m = 0; m < NUM_ACTIVE; m += 1) {
        expression[ACTIVE_MODES[m]] += step[m];
      }
      const nextNeck = new Float32Array(9);
      mulMat3(fix, 0, rotations, 0, nextNeck, 0);
      rotations.set(nextNeck, 0);

      const wx = world[0] - cx;
      const wy = world[1] - cy;
      const wz = world[2] - cz;
      outTranslation = new Float32Array([
        fix[0] * wx + fix[1] * wy + fix[2] * wz + movedX - this.joints[0],
        fix[3] * wx + fix[4] * wy + fix[5] * wz + movedY - this.joints[1],
        fix[6] * wx + fix[7] * wy + fix[8] * wz + movedZ - this.joints[2],
      ]);
    } else {
      fix = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
      movedX = cx;
      movedY = cy;
      movedZ = cz;
      this.refined.set(verts);
      after = before;
      outTranslation = translation;
    }

    if (after > MAX_ERROR_PTP_RATIO * maxPtp2D(points)) {
      return null;
    }

    const prev = new Float32Array(NUM_ACTIVE);
    for (let m = 0; m < NUM_ACTIVE; m += 1) {
      prev[m] = expression[ACTIVE_MODES[m]];
    }
    this.previous = prev;

    const headRot = new Float32Array(9);
    mulMat3(fix, 0, pose, 9, headRot, 0);

    for (let eye = 0; eye < 2; eye += 1) {
      const j = 2 + eye;
      const wOff = j * 3;
      const jx = world[wOff] - cx;
      const jy = world[wOff + 1] - cy;
      const jz = world[wOff + 2] - cz;
      const eyeJoint: [number, number, number] = [
        fix[0] * jx + fix[1] * jy + fix[2] * jz + movedX,
        fix[3] * jx + fix[4] * jy + fix[5] * jz + movedY,
        fix[6] * jx + fix[7] * jy + fix[8] * jz + movedZ,
      ];
      this.aim(
        rotations,
        j,
        IRIS_INDICES[eye],
        eyeJoint,
        headRot,
        this.refined,
        points,
        camera
      );
    }

    return {
      expression,
      identity: new Float32Array(this.identity!),
      rotations,
      translation: outTranslation,
    };
  }

  private aim(
    rotations: Float32Array,
    jointIndex: number,
    indices: readonly number[],
    joint: readonly [number, number, number],
    head: Float32Array,
    verts: Float32Array,
    points: Float32Array,
    camera: Float32Array
  ): void {
    for (let k = 0; k < indices.length; k += 1) {
      if (this.weight[indices[k]] <= 0) {
        return;
      }
    }

    const f = camera[0];
    const midX = camera[2];
    const midY = camera[5];

    let s00 = 0;
    let s01 = 0;
    let s11 = 0;
    let r0 = 0;
    let r1 = 0;

    for (let k = 0; k < indices.length; k += 1) {
      const idx = indices[k];
      const vOff = idx * 3;
      const vx = verts[vOff];
      const vy = verts[vOff + 1];
      const vz = verts[vOff + 2];

      const u = vx / vz;
      const v = vy / vz;
      const dx = vx - joint[0];
      const dy = vy - joint[1];
      const dz = vz - joint[2];

      // arm = (v - joint) @ head
      const arm0 = dx * head[0] + dy * head[3] + dz * head[6];
      const arm1 = dx * head[1] + dy * head[4] + dz * head[7];
      const arm2 = dx * head[2] + dy * head[5] + dz * head[8];

      const scaleZ = f / vz;
      // slope row 0 & row 1
      const sl00 = (head[0] - u * head[6]) * scaleZ;
      const sl01 = (head[1] - u * head[7]) * scaleZ;
      const sl02 = (head[2] - u * head[8]) * scaleZ;
      const sl10 = (head[3] - v * head[6]) * scaleZ;
      const sl11 = (head[4] - v * head[7]) * scaleZ;
      const sl12 = (head[5] - v * head[8]) * scaleZ;

      const d00 = sl02 * arm1 - sl01 * arm2;
      const d01 = sl00 * arm2 - sl02 * arm0;
      const d10 = sl12 * arm1 - sl11 * arm2;
      const d11 = sl10 * arm2 - sl12 * arm0;

      const errX = points[idx * 2] - (u * f + midX);
      const errY = points[idx * 2 + 1] - (v * f + midY);
      const w = this.weight[idx] / 0.3;

      s00 += w * (d00 * d00 + d10 * d10);
      s01 += w * (d00 * d01 + d10 * d11);
      s11 += w * (d01 * d01 + d11 * d11);
      r0 += w * (d00 * errX + d10 * errY);
      r1 += w * (d01 * errX + d11 * errY);
    }

    const damp = 0.1 * (s00 + s11) + 1e-5;
    s00 += damp;
    s11 += damp;

    const det = s00 * s11 - s01 * s01;
    if (Math.abs(det) < 1e-18) {
      return;
    }

    let stepX = (s11 * r0 - s01 * r1) / det;
    let stepY = (s00 * r1 - s01 * r0) / det;
    const norm = Math.hypot(stepX, stepY);
    const scale = Math.min(1.0, 0.21 / Math.max(1e-6, norm));
    stepX *= scale;
    stepY *= scale;

    const eyeFix = rodrigues(stepX, stepY, 0);
    const rotOff = jointIndex * 9;
    const nextRot = new Float32Array(9);
    mulMat3(eyeFix, 0, rotations, rotOff, nextRot, 0);
    rotations.set(nextRot, rotOff);
  }
}

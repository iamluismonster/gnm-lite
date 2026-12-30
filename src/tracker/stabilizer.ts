import { NUM_LANDMARKS } from "./landmarks";
import type { FilterConfig, RegionId, RegionMeta } from "./types";

export const REGION_SPECS: readonly {
  id: RegionId;
  label: string;
  trustValue: number;
  defaultEnabled: boolean;
}[] = [
  { id: "eyes", label: "Eyes (34)", trustValue: 5.0, defaultEnabled: true },
  { id: "iris", label: "Iris (16)", trustValue: 0.15, defaultEnabled: true },
  { id: "lips_inner", label: "Inner Lips (26)", trustValue: 4.0, defaultEnabled: true },
  { id: "lips_outer", label: "Outer Lips (46)", trustValue: 2.1, defaultEnabled: true },
  {
    id: "eye_surround",
    label: "Eye Surround & Brows (86)",
    trustValue: 3.0,
    defaultEnabled: false,
  },
  {
    id: "mouth_inner",
    label: "Inner Mouth / Tongue (66)",
    trustValue: 0.28,
    defaultEnabled: false,
  },
  {
    id: "ears",
    label: "Ears / Side Contour (30)",
    trustValue: 0.4,
    defaultEnabled: false,
  },
  {
    id: "face_base",
    label: "Cheeks, Nose & Jaw (425)",
    trustValue: 1.0,
    defaultEnabled: false,
  },
];

export const DEFAULT_CRITICAL_REGIONS: readonly RegionId[] = [
  "eyes",
  "iris",
  "lips_inner",
  "lips_outer",
];

export function defaultFilterConfig(): FilterConfig {
  return {
    enabled: true,
    min_cutoff: 1.5,
    beta: 0.02,
    d_cutoff: 1.0,
    stabilize_pose: true,
    regions: [...DEFAULT_CRITICAL_REGIONS],
  };
}

export function buildRegionMasks(
  trust: Float32Array
): Record<RegionId, Uint8Array> {
  if (trust.length !== NUM_LANDMARKS) {
    throw new Error(`Expected ${NUM_LANDMARKS} trust values, got ${trust.length}`);
  }
  const masks = {} as Record<RegionId, Uint8Array>;
  for (const spec of REGION_SPECS) {
    const mask = new Uint8Array(NUM_LANDMARKS);
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      if (Math.abs(trust[i] - spec.trustValue) <= 1e-3) {
        mask[i] = 1;
      }
    }
    masks[spec.id] = mask;
  }
  return masks;
}

export function getRegionMetadata(
  masks: Record<RegionId, Uint8Array>
): RegionMeta[] {
  return REGION_SPECS.map((spec) => {
    const m = masks[spec.id];
    let count = 0;
    for (let i = 0; i < m.length; i += 1) {
      count += m[i];
    }
    return {
      id: spec.id,
      label: spec.label,
      count,
      defaultEnabled: spec.defaultEnabled,
      trustValue: spec.trustValue,
    };
  });
}

function smoothingFactor(cutoff: number, dt: number): number {
  const tau = 1.0 / (2.0 * Math.PI * cutoff);
  return 1.0 / (1.0 + tau / dt);
}

function det3(m: Float64Array): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

/**
 * Project a 3x3 matrix back onto SO(3) via symmetric Jacobi SVD of M^T M.
 */
export function projectMat3ToSO3(
  src: ArrayLike<number>,
  srcOffset = 0,
  dst = new Float32Array(9),
  dstOffset = 0
): Float32Array {
  const m = new Float64Array(9);
  for (let i = 0; i < 9; i += 1) {
    m[i] = src[srcOffset + i];
  }

  // S = M^T M (symmetric 3x3)
  const s = new Float64Array(9);
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      s[r * 3 + c] =
        m[0 * 3 + r] * m[0 * 3 + c] +
        m[1 * 3 + r] * m[1 * 3 + c] +
        m[2 * 3 + r] * m[2 * 3 + c];
    }
  }

  const v = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const pairs: readonly [number, number][] = [
    [0, 1],
    [0, 2],
    [1, 2],
  ];

  for (let sweep = 0; sweep < 15; sweep += 1) {
    const offDiag =
      Math.abs(s[1]) + Math.abs(s[2]) + Math.abs(s[5]);
    if (offDiag < 1e-14) {
      break;
    }
    for (const [p, q] of pairs) {
      const spq = s[p * 3 + q];
      if (Math.abs(spq) < 1e-15) {
        continue;
      }
      const spp = s[p * 3 + p];
      const sqq = s[q * 3 + q];
      const tau = (sqq - spp) / (2.0 * spq);
      const t =
        tau >= 0
          ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
          : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
      const c = 1.0 / Math.sqrt(1.0 + t * t);
      const sn = t * c;

      // Update S = G^T S G
      s[p * 3 + p] = spp - t * spq;
      s[q * 3 + q] = sqq + t * spq;
      s[p * 3 + q] = 0;
      s[q * 3 + p] = 0;

      for (let r = 0; r < 3; r += 1) {
        if (r === p || r === q) continue;
        const srp = s[r * 3 + p];
        const srq = s[r * 3 + q];
        const nrp = c * srp - sn * srq;
        const nrq = sn * srp + c * srq;
        s[r * 3 + p] = nrp;
        s[p * 3 + r] = nrp;
        s[r * 3 + q] = nrq;
        s[q * 3 + r] = nrq;
      }

      // Accumulate V = V G
      for (let r = 0; r < 3; r += 1) {
        const vrp = v[r * 3 + p];
        const vrq = v[r * 3 + q];
        v[r * 3 + p] = c * vrp - sn * vrq;
        v[r * 3 + q] = sn * vrp + c * vrq;
      }
    }
  }

  // W = M V; normalize columns to obtain U, tracking singular values.
  const u = new Float64Array(9);
  const sigmas = [0, 0, 0];
  let minIdx = 0;
  for (let col = 0; col < 3; col += 1) {
    const w0 = m[0] * v[col] + m[1] * v[3 + col] + m[2] * v[6 + col];
    const w1 = m[3] * v[col] + m[4] * v[3 + col] + m[5] * v[6 + col];
    const w2 = m[6] * v[col] + m[7] * v[3 + col] + m[8] * v[6 + col];
    const norm = Math.hypot(w0, w1, w2);
    sigmas[col] = norm;
    if (norm < sigmas[minIdx]) {
      minIdx = col;
    }
    if (norm > 1e-12) {
      const inv = 1.0 / norm;
      u[col] = w0 * inv;
      u[3 + col] = w1 * inv;
      u[6 + col] = w2 * inv;
    }
  }

  // Repair rank-deficient column via cross product if needed.
  if (sigmas[minIdx] <= 1e-12) {
    const a = (minIdx + 1) % 3;
    const b = (minIdx + 2) % 3;
    u[minIdx] = u[3 + a] * u[6 + b] - u[6 + a] * u[3 + b];
    u[3 + minIdx] = u[6 + a] * u[b] - u[a] * u[6 + b];
    u[6 + minIdx] = u[a] * u[3 + b] - u[3 + a] * u[b];
    const norm = Math.hypot(u[minIdx], u[3 + minIdx], u[6 + minIdx]);
    if (norm > 1e-12) {
      u[minIdx] /= norm;
      u[3 + minIdx] /= norm;
      u[6 + minIdx] /= norm;
    } else {
      dst[dstOffset + 0] = 1;
      dst[dstOffset + 1] = 0;
      dst[dstOffset + 2] = 0;
      dst[dstOffset + 3] = 0;
      dst[dstOffset + 4] = 1;
      dst[dstOffset + 5] = 0;
      dst[dstOffset + 6] = 0;
      dst[dstOffset + 7] = 0;
      dst[dstOffset + 8] = 1;
      return dst;
    }
  }

  // R = U V^T
  const rMat = new Float64Array(9);
  const computeR = (): void => {
    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        rMat[r * 3 + c] =
          u[r * 3 + 0] * v[c * 3 + 0] +
          u[r * 3 + 1] * v[c * 3 + 1] +
          u[r * 3 + 2] * v[c * 3 + 2];
      }
    }
  };
  computeR();

  if (det3(rMat) < 0) {
    u[minIdx] = -u[minIdx];
    u[3 + minIdx] = -u[3 + minIdx];
    u[6 + minIdx] = -u[6 + minIdx];
    computeR();
  }

  for (let i = 0; i < 9; i += 1) {
    dst[dstOffset + i] = rMat[i];
  }
  return dst;
}

export function projectRotmatsSO3(rotmats: Float32Array): Float32Array {
  const count = Math.floor(rotmats.length / 9);
  const out = new Float32Array(rotmats.length);
  for (let i = 0; i < count; i += 1) {
    projectMat3ToSO3(rotmats, i * 9, out, i * 9);
  }
  return out;
}

export class OneEuroFilter {
  minCutoff: number;
  beta: number;
  dCutoff: number;
  private xPrev: Float64Array | null = null;
  private dxPrev: Float64Array | null = null;

  constructor(minCutoff = 1.5, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  reset(): void {
    this.xPrev = null;
    this.dxPrev = null;
  }

  setParams(minCutoff: number, beta: number, dCutoff: number): void {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  filter(x: Float32Array, dt: number): Float32Array {
    if (this.xPrev === null || this.dxPrev === null || this.xPrev.length !== x.length) {
      this.xPrev = Float64Array.from(x);
      this.dxPrev = new Float64Array(x.length);
      return new Float32Array(x);
    }

    const clampedDt = Math.min(1.0, Math.max(1e-4, dt));
    const alphaD = smoothingFactor(this.dCutoff, clampedDt);
    const oneMinusAlphaD = 1.0 - alphaD;
    const out = new Float32Array(x.length);

    for (let i = 0; i < x.length; i += 1) {
      const xi = x[i];
      const prev = this.xPrev[i];
      const dx = (xi - prev) / clampedDt;
      const dxHat = alphaD * dx + oneMinusAlphaD * this.dxPrev[i];

      const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
      const alpha = smoothingFactor(cutoff, clampedDt);
      const xHat = alpha * xi + (1.0 - alpha) * prev;

      this.xPrev[i] = xHat;
      this.dxPrev[i] = dxHat;
      out[i] = xHat;
    }
    return out;
  }
}

export class LandmarkStabilizer {
  private readonly regionMasks: Record<RegionId, Uint8Array>;
  private readonly pointsFilter: OneEuroFilter;
  private readonly rotFilter: OneEuroFilter;
  private readonly transFilter: OneEuroFilter;

  enabled: boolean;
  stabilizePose: boolean;
  minCutoff: number;
  beta: number;
  dCutoff: number;
  regions: RegionId[] = [];
  mask = new Uint8Array(NUM_LANDMARKS);
  criticalIndices: number[] = [];
  private lastTimestampSec: number | null = null;

  constructor(
    trust: Float32Array,
    initialConfig: Partial<FilterConfig> = {}
  ) {
    this.regionMasks = buildRegionMasks(trust);
    const defaults = defaultFilterConfig();
    this.enabled = initialConfig.enabled ?? defaults.enabled;
    this.stabilizePose = initialConfig.stabilize_pose ?? defaults.stabilize_pose;
    this.minCutoff = initialConfig.min_cutoff ?? defaults.min_cutoff;
    this.beta = initialConfig.beta ?? defaults.beta;
    this.dCutoff = initialConfig.d_cutoff ?? defaults.d_cutoff;

    this.pointsFilter = new OneEuroFilter(this.minCutoff, this.beta, this.dCutoff);
    this.rotFilter = new OneEuroFilter(this.minCutoff, this.beta, this.dCutoff);
    this.transFilter = new OneEuroFilter(this.minCutoff, this.beta, this.dCutoff);

    this.updateRegions(initialConfig.regions ?? defaults.regions);
  }

  private updateRegions(regions: readonly RegionId[]): boolean {
    const valid = new Set(REGION_SPECS.map((s) => s.id));
    const selected = new Set<RegionId>();
    for (const r of regions) {
      if (!valid.has(r)) {
        throw new Error(`Unknown stabilization region: "${String(r)}"`);
      }
      selected.add(r);
    }

    const ordered = REGION_SPECS.map((s) => s.id).filter((id) => selected.has(id));
    const changed =
      ordered.length !== this.regions.length ||
      ordered.some((id, idx) => id !== this.regions[idx]);

    this.regions = ordered;
    this.mask.fill(0);
    for (const id of ordered) {
      const m = this.regionMasks[id];
      for (let i = 0; i < NUM_LANDMARKS; i += 1) {
        if (m[i]) {
          this.mask[i] = 1;
        }
      }
    }

    const indices: number[] = [];
    for (let i = 0; i < NUM_LANDMARKS; i += 1) {
      if (this.mask[i]) {
        indices.push(i);
      }
    }
    this.criticalIndices = indices;
    return changed;
  }

  reset(): void {
    this.pointsFilter.reset();
    this.rotFilter.reset();
    this.transFilter.reset();
    this.lastTimestampSec = null;
  }

  configure(patch: Partial<FilterConfig>): void {
    const nextEnabled =
      patch.enabled !== undefined ? Boolean(patch.enabled) : this.enabled;
    const nextPose =
      patch.stabilize_pose !== undefined
        ? Boolean(patch.stabilize_pose)
        : this.stabilizePose;

    let nextMinCutoff = this.minCutoff;
    if (patch.min_cutoff !== undefined) {
      const v = Number(patch.min_cutoff);
      if (!Number.isFinite(v) || v < 0.05 || v > 30.0) {
        throw new Error("filter.min_cutoff must be between 0.05 and 30.0");
      }
      nextMinCutoff = v;
    }

    let nextBeta = this.beta;
    if (patch.beta !== undefined) {
      const v = Number(patch.beta);
      if (!Number.isFinite(v) || v < 0.0 || v > 1.0) {
        throw new Error("filter.beta must be between 0.0 and 1.0");
      }
      nextBeta = v;
    }

    let nextDCutoff = this.dCutoff;
    if (patch.d_cutoff !== undefined) {
      const v = Number(patch.d_cutoff);
      if (!Number.isFinite(v) || v < 0.1 || v > 20.0) {
        throw new Error("filter.d_cutoff must be between 0.1 and 20.0");
      }
      nextDCutoff = v;
    }

    let regionsChanged = false;
    if (patch.regions !== undefined) {
      regionsChanged = this.updateRegions(patch.regions);
    }

    const reEnabled = nextEnabled && !this.enabled;
    const poseReEnabled = nextPose && !this.stabilizePose;

    this.enabled = nextEnabled;
    this.stabilizePose = nextPose;
    this.minCutoff = nextMinCutoff;
    this.beta = nextBeta;
    this.dCutoff = nextDCutoff;

    this.pointsFilter.setParams(nextMinCutoff, nextBeta, nextDCutoff);
    this.rotFilter.setParams(nextMinCutoff, nextBeta, nextDCutoff);
    this.transFilter.setParams(nextMinCutoff, nextBeta, nextDCutoff);

    if (!this.enabled || reEnabled) {
      this.reset();
    } else if (regionsChanged) {
      this.pointsFilter.reset();
    }

    if (!this.stabilizePose || poseReEnabled) {
      this.rotFilter.reset();
      this.transFilter.reset();
    }
  }

  apply(
    points: Float32Array,
    rotmats: Float32Array,
    translation: Float32Array,
    timestampSeconds?: number
  ): {
    points: Float32Array;
    rotmats: Float32Array;
    translation: Float32Array;
  } {
    const ptsOut = new Float32Array(points);
    let rotOut: Float32Array = new Float32Array(rotmats);
    let transOut: Float32Array = new Float32Array(translation);

    if (!this.enabled) {
      return { points: ptsOut, rotmats: rotOut, translation: transOut };
    }

    const now =
      timestampSeconds !== undefined
        ? timestampSeconds
        : performance.now() / 1000;
    const dt =
      this.lastTimestampSec === null ? 1.0 / 30.0 : now - this.lastTimestampSec;
    this.lastTimestampSec = now;

    const critCount = this.criticalIndices.length;
    if (critCount > 0) {
      const packed = new Float32Array(critCount * 2);
      for (let k = 0; k < critCount; k += 1) {
        const idx = this.criticalIndices[k] * 2;
        packed[k * 2] = ptsOut[idx];
        packed[k * 2 + 1] = ptsOut[idx + 1];
      }
      const filtered = this.pointsFilter.filter(packed, dt);
      for (let k = 0; k < critCount; k += 1) {
        const idx = this.criticalIndices[k] * 2;
        ptsOut[idx] = filtered[k * 2];
        ptsOut[idx + 1] = filtered[k * 2 + 1];
      }
    }

    if (this.stabilizePose) {
      transOut = this.transFilter.filter(transOut, dt);
      rotOut = projectRotmatsSO3(this.rotFilter.filter(rotOut, dt));
    }

    return { points: ptsOut, rotmats: rotOut, translation: transOut };
  }

  getRegionMetadata(): RegionMeta[] {
    return getRegionMetadata(this.regionMasks);
  }

  toConfig(): FilterConfig {
    return {
      enabled: this.enabled,
      min_cutoff: this.minCutoff,
      beta: this.beta,
      d_cutoff: this.dCutoff,
      stabilize_pose: this.stabilizePose,
      regions: [...this.regions],
    };
  }
}

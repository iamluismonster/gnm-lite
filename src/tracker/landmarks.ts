import type { FaceArea } from "./yunet";

export const LANDMARK_CROP_SIZE = 448;
export const NUM_LANDMARKS = 729;
export const MIN_FACE_SIZE_PX = 48;
export const MAX_MEDIAN_SIGMA = 0.018;
export const MIN_INSIDE_RATIO = 0.35;

export interface CropTransform {
  x: number;
  y: number;
  side: number;
  scale: number;
}

export interface QualityCheckResult {
  ok: boolean;
  inside: Uint8Array;
  insideRatio: number;
  size: number;
  medianSigma: number;
}

export function cameraMatrix(
  width: number,
  height: number,
  fov = 60.0
): Float32Array {
  const f = Math.hypot(width, height) / (2 * Math.tan((fov * Math.PI) / 360));
  return new Float32Array([f, 0, width / 2, 0, f, height / 2, 0, 0, 1]);
}

export function computeMedian(values: ArrayLike<number>): number {
  const len = values.length;
  if (len === 0) {
    return 0;
  }
  const sorted = Float64Array.from(values as ArrayLike<number>).sort();
  const mid = len >> 1;
  if ((len & 1) === 1) {
    return sorted[mid];
  }
  return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

export function computeCropTransform(
  areaOrPoints: FaceArea | Float32Array
): CropTransform {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  if (areaOrPoints instanceof Float32Array) {
    for (let i = 0; i < areaOrPoints.length; i += 2) {
      const px = areaOrPoints[i];
      const py = areaOrPoints[i + 1];
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }
  } else {
    for (const [px, py] of areaOrPoints) {
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }
  }

  const side = Math.max(maxX - minX, maxY - minY) * 1.2;
  const safeSide = Number.isFinite(side) && side > 1e-3 ? side : 1;
  const x = (minX + maxX) / 2 - safeSide / 2;
  const y = (minY + maxY) / 2 - safeSide / 2;
  const scale = LANDMARK_CROP_SIZE / safeSide;
  return { x, y, side: safeSide, scale };
}

export function extractRgb448(
  rgba: Uint8ClampedArray | Uint8Array,
  out = new Uint8Array(LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE * 3)
): Uint8Array {
  const pixelCount = LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE;
  for (let i = 0; i < pixelCount; i += 1) {
    const s = i * 4;
    const d = i * 3;
    out[d] = rgba[s];
    out[d + 1] = rgba[s + 1];
    out[d + 2] = rgba[s + 2];
  }
  return out;
}

export function cropFrameToRgb448(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  cropCtx: OffscreenCanvasRenderingContext2D,
  areaOrPoints: FaceArea | Float32Array,
  downscaleCanvas?: OffscreenCanvas,
  outRgb = new Uint8Array(LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE * 3)
): { rgb: Uint8Array; transform: CropTransform } {
  const transform = computeCropTransform(areaOrPoints);
  const { x, y, scale } = transform;

  cropCtx.setTransform(1, 0, 0, 1, 0, 0);
  cropCtx.fillStyle = "#000000";
  cropCtx.fillRect(0, 0, LANDMARK_CROP_SIZE, LANDMARK_CROP_SIZE);
  cropCtx.imageSmoothingEnabled = true;
  cropCtx.imageSmoothingQuality = "high";

  if (scale < 0.5 && downscaleCanvas) {
    const preScale = 2 * scale;
    const dw = Math.max(1, Math.round(sourceWidth * preScale));
    const dh = Math.max(1, Math.round(sourceHeight * preScale));
    if (downscaleCanvas.width !== dw) downscaleCanvas.width = dw;
    if (downscaleCanvas.height !== dh) downscaleCanvas.height = dh;
    const dCtx = downscaleCanvas.getContext("2d");
    if (dCtx) {
      dCtx.setTransform(1, 0, 0, 1, 0, 0);
      dCtx.clearRect(0, 0, dw, dh);
      dCtx.imageSmoothingEnabled = true;
      dCtx.imageSmoothingQuality = "high";
      dCtx.drawImage(source, 0, 0, dw, dh);
      // After pre-downscale by 2*scale, apply remaining 0.5 scale + translation.
      const finalScaleX = LANDMARK_CROP_SIZE / (transform.side * (dw / sourceWidth));
      const finalScaleY = LANDMARK_CROP_SIZE / (transform.side * (dh / sourceHeight));
      cropCtx.setTransform(finalScaleX, 0, 0, finalScaleY, -x * scale, -y * scale);
      cropCtx.drawImage(downscaleCanvas, 0, 0);
    } else {
      cropCtx.setTransform(scale, 0, 0, scale, -x * scale, -y * scale);
      cropCtx.drawImage(source, 0, 0);
    }
  } else {
    cropCtx.setTransform(scale, 0, 0, scale, -x * scale, -y * scale);
    cropCtx.drawImage(source, 0, 0);
  }

  cropCtx.setTransform(1, 0, 0, 1, 0, 0);
  const imgData = cropCtx.getImageData(0, 0, LANDMARK_CROP_SIZE, LANDMARK_CROP_SIZE);
  extractRgb448(imgData.data, outRgb);
  return { rgb: outRgb, transform };
}

export function inverseMapLandmarks(
  landmarksPixel: Float32Array,
  landmarksVariances: Float32Array,
  transform: CropTransform
): { points: Float32Array; sigma: Float32Array } {
  const points = new Float32Array(NUM_LANDMARKS * 2);
  const sigma = new Float32Array(NUM_LANDMARKS);
  const invScale = 1 / transform.scale;

  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    const idx2 = i * 2;
    points[idx2] = landmarksPixel[idx2] * invScale + transform.x;
    points[idx2 + 1] = landmarksPixel[idx2 + 1] * invScale + transform.y;
    const variance = landmarksVariances[i];
    sigma[i] = Math.sqrt(variance > 0 ? variance : 0) / LANDMARK_CROP_SIZE;
  }

  return { points, sigma };
}

export function evaluateLandmarkQuality(
  points: Float32Array,
  sigma: Float32Array,
  width: number,
  height: number
): QualityCheckResult {
  const inside = new Uint8Array(NUM_LANDMARKS);
  let insideCount = 0;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let allFinite = true;

  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    const x = points[i * 2];
    const y = points[i * 2 + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      allFinite = false;
      continue;
    }
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
      inside[i] = 1;
      insideCount += 1;
    }
  }

  const size = allFinite ? Math.max(maxX - minX, maxY - minY) : Number.NaN;
  const insideRatio = insideCount / NUM_LANDMARKS;
  const medianSigma = computeMedian(sigma);

  const ok =
    allFinite &&
    Number.isFinite(size) &&
    Number.isFinite(medianSigma) &&
    size >= MIN_FACE_SIZE_PX &&
    medianSigma <= MAX_MEDIAN_SIGMA &&
    insideRatio >= MIN_INSIDE_RATIO;

  return { ok, inside, insideRatio, size, medianSigma };
}

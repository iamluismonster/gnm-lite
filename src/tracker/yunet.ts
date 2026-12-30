export const YUNET_INPUT_SIZE = 640;
export const YUNET_STRIDES = [8, 16, 32] as const;
export const YUNET_SCORE_THRESHOLD = 0.7;
export const YUNET_NMS_THRESHOLD = 0.3;

export interface YunetBox {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
}

export interface YunetOutputs {
  cls_8: Float32Array;
  cls_16: Float32Array;
  cls_32: Float32Array;
  obj_8: Float32Array;
  obj_16: Float32Array;
  obj_32: Float32Array;
  bbox_8: Float32Array;
  bbox_16: Float32Array;
  bbox_32: Float32Array;
}

export type FaceArea = [[number, number], [number, number]];

export function computeYunetLetterbox(
  width: number,
  height: number
): { scale: number; nw: number; nh: number } {
  const scale = YUNET_INPUT_SIZE / Math.max(width, height);
  const nw = Math.max(1, Math.round(width * scale));
  const nh = Math.max(1, Math.round(height * scale));
  return { scale, nw, nh };
}

/**
 * Convert an RGBA pixel buffer (representing the top-left (nw x nh) resized frame)
 * into a zero-padded [1, 3, 640, 640] float32 NCHW tensor in BGR order (0..255).
 */
export function rgbaToBgrNchw640(
  rgba: Uint8ClampedArray | Uint8Array,
  nw: number,
  nh: number,
  rgbaRowStridePixels = nw,
  out = new Float32Array(3 * YUNET_INPUT_SIZE * YUNET_INPUT_SIZE)
): Float32Array {
  const planeSize = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE;
  out.fill(0);

  const gOffset = planeSize;
  const rOffset = planeSize * 2;
  const copyW = Math.min(nw, YUNET_INPUT_SIZE);
  const copyH = Math.min(nh, YUNET_INPUT_SIZE);

  for (let row = 0; row < copyH; row += 1) {
    const srcRowStart = row * rgbaRowStridePixels * 4;
    const dstRowStart = row * YUNET_INPUT_SIZE;
    for (let col = 0; col < copyW; col += 1) {
      const s = srcRowStart + col * 4;
      const d = dstRowStart + col;
      out[d] = rgba[s + 2]; // B
      out[gOffset + d] = rgba[s + 1]; // G
      out[rOffset + d] = rgba[s]; // R
    }
  }
  return out;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function decodeYunetDetections(
  outputs: YunetOutputs,
  scoreThreshold = YUNET_SCORE_THRESHOLD
): YunetBox[] {
  const boxes: YunetBox[] = [];

  for (const stride of YUNET_STRIDES) {
    const cls = outputs[`cls_${stride}` as keyof YunetOutputs];
    const obj = outputs[`obj_${stride}` as keyof YunetOutputs];
    const bbox = outputs[`bbox_${stride}` as keyof YunetOutputs];
    const cols = YUNET_INPUT_SIZE / stride;
    const count = cols * cols;

    for (let idx = 0; idx < count; idx += 1) {
      const cScore = clamp01(cls[idx]);
      const oScore = clamp01(obj[idx]);
      const score = Math.sqrt(cScore * oScore);
      if (score < scoreThreshold) {
        continue;
      }

      const row = Math.floor(idx / cols);
      const col = idx % cols;
      const b = idx * 4;
      const dx = bbox[b];
      const dy = bbox[b + 1];
      const dw = bbox[b + 2];
      const dh = bbox[b + 3];

      const cx = (col + dx) * stride;
      const cy = (row + dy) * stride;
      const bw = Math.exp(dw) * stride;
      const bh = Math.exp(dh) * stride;

      boxes.push({
        x: cx - bw / 2,
        y: cy - bh / 2,
        width: bw,
        height: bh,
        score,
      });
    }
  }

  return boxes;
}

function computeIoU(a: YunetBox, b: YunetBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }
  const unionArea = a.width * a.height + b.width * b.height - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

export function nmsBoxes(
  boxes: readonly YunetBox[],
  nmsThreshold = YUNET_NMS_THRESHOLD
): YunetBox[] {
  if (boxes.length === 0) {
    return [];
  }
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: YunetBox[] = [];
  const suppressed = new Uint8Array(sorted.length);

  for (let i = 0; i < sorted.length; i += 1) {
    if (suppressed[i]) {
      continue;
    }
    const current = sorted[i];
    kept.push(current);
    for (let j = i + 1; j < sorted.length; j += 1) {
      if (!suppressed[j] && computeIoU(current, sorted[j]) > nmsThreshold) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

export function selectLargestFaceArea(
  boxes: readonly YunetBox[],
  scale: number
): FaceArea | null {
  if (boxes.length === 0) {
    return null;
  }
  let best = boxes[0];
  let bestMetric = best.width * best.height * best.score;
  for (let i = 1; i < boxes.length; i += 1) {
    const b = boxes[i];
    const metric = b.width * b.height * b.score;
    if (metric > bestMetric) {
      bestMetric = metric;
      best = b;
    }
  }

  return [
    [best.x / scale, (best.y - best.height * 0.12) / scale],
    [(best.x + best.width) / scale, (best.y + best.height) / scale],
  ];
}

export function postprocessYunet(
  outputs: YunetOutputs,
  scale: number,
  scoreThreshold = YUNET_SCORE_THRESHOLD,
  nmsThreshold = YUNET_NMS_THRESHOLD
): FaceArea | null {
  const raw = decodeYunetDetections(outputs, scoreThreshold);
  const kept = nmsBoxes(raw, nmsThreshold);
  return selectLargestFaceArea(kept, scale);
}

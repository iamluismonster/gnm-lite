import { describe, expect, it, vi } from "vitest";
import {
  cameraMatrix,
  computeCropTransform,
  cropFrameToRgb448,
  evaluateLandmarkQuality,
  inverseMapLandmarks,
  LANDMARK_CROP_SIZE,
  NUM_LANDMARKS,
} from "../src/tracker/landmarks";
import type { FaceArea } from "../src/tracker/yunet";

function makeValidPoints(
  offsetX = 200,
  offsetY = 150,
  span = 180
): Float32Array {
  const pts = new Float32Array(NUM_LANDMARKS * 2);
  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    const t = i / (NUM_LANDMARKS - 1);
    pts[i * 2] = offsetX + (i % 27) * (span / 26);
    pts[i * 2 + 1] = offsetY + t * span;
  }
  return pts;
}

describe("landmarks", () => {
  it("computes pinhole camera intrinsics and 448x448 crop transform + inverse mapping", () => {
    const cam = cameraMatrix(1280, 720, 60);
    const expectedF = Math.hypot(1280, 720) / (2 * Math.tan((60 * Math.PI) / 360));
    expect(cam[0]).toBeCloseTo(expectedF, 3);
    expect(cam[2]).toBeCloseTo(640, 5);
    expect(cam[4]).toBeCloseTo(expectedF, 3);
    expect(cam[5]).toBeCloseTo(360, 5);
    expect(cam[8]).toBe(1);

    const area: FaceArea = [
      [100, 50],
      [300, 350],
    ];
    const transform = computeCropTransform(area);
    expect(transform.side).toBeCloseTo(300 * 1.2, 5); // 360
    expect(transform.scale).toBeCloseTo(448 / 360, 5);
    expect(transform.x).toBeCloseTo(200 - 180, 5);
    expect(transform.y).toBeCloseTo(200 - 180, 5);

    const lmPx = new Float32Array(NUM_LANDMARKS * 2);
    const lmVar = new Float32Array(NUM_LANDMARKS);
    lmPx[0] = 224;
    lmPx[1] = 224;
    lmVar[0] = 4.0;

    const { points, sigma } = inverseMapLandmarks(lmPx, lmVar, transform);
    expect(points[0]).toBeCloseTo(224 / transform.scale + transform.x, 4);
    expect(points[1]).toBeCloseTo(224 / transform.scale + transform.y, 4);
    expect(sigma[0]).toBeCloseTo(2 / LANDMARK_CROP_SIZE, 6);
  });

  it("enforces quality gate (size >= 48, median(sigma) <= 0.018, inside >= 0.35, finite)", () => {
    const validPts = makeValidPoints(200, 150, 180);
    const validSigma = new Float32Array(NUM_LANDMARKS).fill(0.004);
    const okRes = evaluateLandmarkQuality(validPts, validSigma, 1280, 720);
    expect(okRes.ok).toBe(true);
    expect(okRes.insideRatio).toBe(1);
    expect(okRes.size).toBeGreaterThanOrEqual(48);

    // Reject size < 48
    const tinyPts = makeValidPoints(200, 150, 30);
    expect(evaluateLandmarkQuality(tinyPts, validSigma, 1280, 720).ok).toBe(false);

    // Reject median(sigma) > 0.018
    const noisySigma = new Float32Array(NUM_LANDMARKS).fill(0.025);
    expect(evaluateLandmarkQuality(validPts, noisySigma, 1280, 720).ok).toBe(false);

    // Reject inside < 0.35
    const outsidePts = makeValidPoints(-500, -500, 100);
    const outsideRes = evaluateLandmarkQuality(outsidePts, validSigma, 1280, 720);
    expect(outsideRes.insideRatio).toBe(0);
    expect(outsideRes.ok).toBe(false);

    // Reject non-finite coordinates
    const nanPts = makeValidPoints(200, 150, 180);
    nanPts[0] = Number.NaN;
    expect(evaluateLandmarkQuality(nanPts, validSigma, 1280, 720).ok).toBe(false);
  });

  it("extracts [1,448,448,3] uint8 RGB crop and uses 2-step downscale when scale < 0.5", () => {
    const rgba = new Uint8ClampedArray(LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE * 4);
    // Pixel 0: (R=10, G=20, B=30, A=255), Pixel 1: (R=40, G=50, B=60, A=255)
    rgba[0] = 10;
    rgba[1] = 20;
    rgba[2] = 30;
    rgba[3] = 255;
    rgba[4] = 40;
    rgba[5] = 50;
    rgba[6] = 60;
    rgba[7] = 255;

    const mockCropCtx = {
      fillStyle: "",
      imageSmoothingEnabled: false,
      imageSmoothingQuality: "low" as ImageSmoothingQuality,
      setTransform: vi.fn(),
      fillRect: vi.fn(),
      drawImage: vi.fn(),
      getImageData: vi.fn(() => ({ data: rgba } as ImageData)),
    } as unknown as OffscreenCanvasRenderingContext2D;

    const mockDownCtx = {
      setTransform: vi.fn(),
      clearRect: vi.fn(),
      drawImage: vi.fn(),
      imageSmoothingEnabled: false,
      imageSmoothingQuality: "low" as ImageSmoothingQuality,
    };
    const mockDownscaleCanvas = {
      width: 1,
      height: 1,
      getContext: vi.fn(() => mockDownCtx),
    } as unknown as OffscreenCanvas;

    // Case 1: scale >= 0.5 (single-step draw directly onto cropCtx)
    const smallBox: FaceArea = [
      [0, 0],
      [200, 200],
    ];
    const res1 = cropFrameToRgb448(
      {} as CanvasImageSource,
      640,
      480,
      mockCropCtx,
      smallBox,
      mockDownscaleCanvas
    );
    expect(res1.rgb).toBeInstanceOf(Uint8Array);
    expect(res1.rgb.length).toBe(448 * 448 * 3);
    expect(Array.from(res1.rgb.subarray(0, 6))).toEqual([10, 20, 30, 40, 50, 60]);
    expect(mockDownCtx.drawImage).not.toHaveBeenCalled();

    // Case 2: scale < 0.5 (large face -> 2-step pre-downscale via downscaleCanvas)
    const largeBox: FaceArea = [
      [0, 0],
      [1000, 1000], // side = 1200 -> scale = 448 / 1200 ≈ 0.373 < 0.5
    ];
    const res2 = cropFrameToRgb448(
      {} as CanvasImageSource,
      1920,
      1080,
      mockCropCtx,
      largeBox,
      mockDownscaleCanvas
    );
    expect(res2.transform.scale).toBeLessThan(0.5);
    expect(mockDownCtx.drawImage).toHaveBeenCalledTimes(1);
    expect(mockCropCtx.drawImage).toHaveBeenCalledWith(mockDownscaleCanvas, 0, 0);
  });
});

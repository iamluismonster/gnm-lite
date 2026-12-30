import { describe, expect, it } from "vitest";
import {
  computeYunetLetterbox,
  decodeYunetDetections,
  nmsBoxes,
  postprocessYunet,
  rgbaToBgrNchw640,
  YUNET_INPUT_SIZE,
  type YunetOutputs,
} from "../src/tracker/yunet";

function makeEmptyYunetOutputs(): YunetOutputs {
  return {
    cls_8: new Float32Array(6400),
    cls_16: new Float32Array(1600),
    cls_32: new Float32Array(400),
    obj_8: new Float32Array(6400),
    obj_16: new Float32Array(1600),
    obj_32: new Float32Array(400),
    bbox_8: new Float32Array(6400 * 4),
    bbox_16: new Float32Array(1600 * 4),
    bbox_32: new Float32Array(400 * 4),
  };
}

describe("yunet", () => {
  it("computes letterbox scale and converts RGBA to zero-padded BGR NCHW [1,3,640,640]", () => {
    const { scale, nw, nh } = computeYunetLetterbox(384, 480);
    expect(scale).toBeCloseTo(640 / 480, 6);
    expect(nw).toBe(512);
    expect(nh).toBe(640);

    const rgba = new Uint8ClampedArray(nw * nh * 4);
    // Pixel (0, 0): R=10, G=20, B=30, A=255
    rgba[0] = 10;
    rgba[1] = 20;
    rgba[2] = 30;
    rgba[3] = 255;

    const tensor = rgbaToBgrNchw640(rgba, nw, nh);
    const plane = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE;
    expect(tensor.length).toBe(3 * plane);
    // B plane first, G second, R third, unnormalized 0..255
    expect(tensor[0]).toBe(30);
    expect(tensor[plane]).toBe(20);
    expect(tensor[2 * plane]).toBe(10);
    // Right padded region (col >= 512) must remain 0
    expect(tensor[512]).toBe(0);
    expect(tensor[plane + 512]).toBe(0);
    expect(tensor[2 * plane + 512]).toBe(0);
  });

  it("decodes stride 8/16/32 anchors, applies NMS, and expands top edge by bh * 0.12", () => {
    const outputs = makeEmptyYunetOutputs();
    const scale = 640 / 480;

    // Place a high-confidence face on stride 16 at cell (row=10, col=8)
    const cols16 = 40;
    const idxA = 10 * cols16 + 8;
    outputs.cls_16[idxA] = 0.9;
    outputs.obj_16[idxA] = 0.9; // score = 0.9
    outputs.bbox_16[idxA * 4 + 0] = 0.5;
    outputs.bbox_16[idxA * 4 + 1] = -0.25;
    outputs.bbox_16[idxA * 4 + 2] = Math.log(10); // bw = 10 * 16 = 160
    outputs.bbox_16[idxA * 4 + 3] = Math.log(12); // bh = 12 * 16 = 192

    // Overlapping lower-score box at same location on stride 32 (should be suppressed by NMS)
    const idxB = 5 * 20 + 4;
    outputs.cls_32[idxB] = 0.75;
    outputs.obj_32[idxB] = 0.75; // score = 0.75
    outputs.bbox_32[idxB * 4 + 0] = 0.25;
    outputs.bbox_32[idxB * 4 + 1] = -0.1;
    outputs.bbox_32[idxB * 4 + 2] = Math.log(5); // bw = 160
    outputs.bbox_32[idxB * 4 + 3] = Math.log(6); // bh = 192

    // Sub-threshold detection on stride 8 (score = 0.5 < 0.7)
    outputs.cls_8[0] = 0.5;
    outputs.obj_8[0] = 0.5;

    const decoded = decodeYunetDetections(outputs);
    expect(decoded.length).toBe(2);

    const kept = nmsBoxes(decoded);
    expect(kept.length).toBe(1);
    expect(kept[0].score).toBeCloseTo(0.9, 5);

    const area = postprocessYunet(outputs, scale);
    expect(area).not.toBeNull();
    const cx = (8 + 0.5) * 16; // 136
    const cy = (10 - 0.25) * 16; // 156
    const bw = 160;
    const bh = 192;
    const x1 = cx - bw / 2; // 56
    const y1 = cy - bh / 2; // 60

    expect(area![0][0]).toBeCloseTo(x1 / scale, 4);
    expect(area![0][1]).toBeCloseTo((y1 - bh * 0.12) / scale, 4);
    expect(area![1][0]).toBeCloseTo((x1 + bw) / scale, 4);
    expect(area![1][1]).toBeCloseTo((y1 + bh) / scale, 4);
  });

  it("returns null when no detections meet score >= 0.7", () => {
    const outputs = makeEmptyYunetOutputs();
    outputs.cls_8[10] = 0.69;
    outputs.obj_8[10] = 0.69;
    expect(postprocessYunet(outputs, 1.0)).toBeNull();
  });
});

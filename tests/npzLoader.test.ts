import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { describe, expect, it } from "vitest";
import { loadGeometryFromNpz, parseNpy } from "../src/tracker/npzLoader";

function buildNpyBytes(
  descr: "<i4" | "<f4",
  shape: number[],
  values: Int32Array | Float32Array,
  extraPadSpaces = 0
): Uint8Array {
  const shapeStr =
    shape.length === 1 ? `${shape[0]},` : shape.join(", ");
  const dict = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shapeStr}), }`;
  const preambleLen = 10;
  const rawHeaderLen = dict.length + 1 + extraPadSpaces;
  const padLen =
    extraPadSpaces > 0
      ? extraPadSpaces
      : (16 - ((preambleLen + dict.length + 1) % 16)) % 16;
  const headerStr = dict + " ".repeat(padLen) + "\n";
  const headerBytes = Buffer.from(headerStr, "latin1");
  const payload = Buffer.from(
    values.buffer,
    values.byteOffset,
    values.byteLength
  );

  const out = Buffer.alloc(10 + headerBytes.length + payload.length);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  out.writeUInt16LE(headerBytes.length, 8);
  headerBytes.copy(out, 10);
  payload.copy(out, 10 + headerBytes.length);
  // Sanity check unused variable
  void rawHeaderLen;
  return new Uint8Array(out);
}

function buildZipArchive(
  entries: Array<{ name: string; data: Uint8Array; compress: boolean }>
): Uint8Array {
  const localChunks: Buffer[] = [];
  const centralChunks: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = Buffer.from(entry.name, "utf8");
    const rawBuf = Buffer.from(
      entry.data.buffer,
      entry.data.byteOffset,
      entry.data.byteLength
    );
    const compressed = entry.compress ? zlib.deflateRawSync(rawBuf) : rawBuf;
    const method = entry.compress ? 8 : 0;

    const local = Buffer.alloc(30 + nameBytes.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0, 6);
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(0, 10);
    local.writeUInt16LE(0, 12);
    local.writeUInt32LE(0, 14);
    local.writeUInt32LE(compressed.length, 18);
    local.writeUInt32LE(rawBuf.length, 22);
    local.writeUInt16LE(nameBytes.length, 26);
    local.writeUInt16LE(0, 28);
    nameBytes.copy(local, 30);

    localChunks.push(local, compressed);

    const central = Buffer.alloc(46 + nameBytes.length);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0, 8);
    central.writeUInt16LE(method, 10);
    central.writeUInt16LE(0, 12);
    central.writeUInt16LE(0, 14);
    central.writeUInt32LE(0, 16);
    central.writeUInt32LE(compressed.length, 20);
    central.writeUInt32LE(rawBuf.length, 24);
    central.writeUInt16LE(nameBytes.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    central.writeUInt32LE(0, 38);
    central.writeUInt32LE(offset, 42);
    nameBytes.copy(central, 46);

    centralChunks.push(central);
    offset += local.length + compressed.length;
  }

  const centralBuf = Buffer.concat(centralChunks);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return new Uint8Array(Buffer.concat([...localChunks, centralBuf, eocd]));
}

describe("npzLoader", () => {
  it("parses all 8 DEFLATE-compressed .npy v1.0 arrays with exact shapes and dtypes", async () => {
    const landmarkIndices = new Int32Array(729);
    for (let i = 0; i < 729; i += 1) landmarkIndices[i] = i * 3;
    const trust = new Float32Array(729).fill(1.0);
    trust[0] = 5.0;
    const template = new Float32Array(729 * 3).fill(0.125);
    const joints = new Float32Array(4 * 3).fill(0.05);
    const jointBasis = new Float32Array(253 * 12).fill(0.01);
    const weights = new Float32Array(729 * 4).fill(0.25);
    const identityBasis = new Float32Array(253 * 2187).fill(0.002);
    const expressionBasis = new Float32Array(383 * 2187).fill(-0.003);

    const zipBytes = buildZipArchive([
      {
        name: "landmark_indices.npy",
        data: buildNpyBytes("<i4", [729], landmarkIndices),
        compress: true,
      },
      {
        name: "trust.npy",
        data: buildNpyBytes("<f4", [729], trust),
        compress: true,
      },
      {
        name: "template.npy",
        data: buildNpyBytes("<f4", [729, 3], template),
        compress: true,
      },
      {
        name: "joints.npy",
        data: buildNpyBytes("<f4", [4, 3], joints),
        compress: true,
      },
      {
        name: "joint_basis.npy",
        data: buildNpyBytes("<f4", [253, 12], jointBasis),
        compress: true,
      },
      {
        name: "weights.npy",
        data: buildNpyBytes("<f4", [729, 4], weights),
        compress: true,
      },
      {
        name: "identity_basis.npy",
        data: buildNpyBytes("<f4", [253, 2187], identityBasis),
        compress: true,
      },
      {
        name: "expression_basis.npy",
        data: buildNpyBytes("<f4", [383, 2187], expressionBasis),
        compress: true,
      },
    ]);

    const geom = await loadGeometryFromNpz(zipBytes);
    expect(geom.landmark_indices).toBeInstanceOf(Int32Array);
    expect(geom.landmark_indices.length).toBe(729);
    expect(geom.landmark_indices[10]).toBe(30);

    expect(geom.trust).toBeInstanceOf(Float32Array);
    expect(geom.trust.length).toBe(729);
    expect(geom.trust[0]).toBeCloseTo(5.0);

    expect(geom.template.length).toBe(729 * 3);
    expect(geom.joints.length).toBe(4 * 3);
    expect(geom.joint_basis.length).toBe(253 * 12);
    expect(geom.weights.length).toBe(729 * 4);
    expect(geom.identity_basis.length).toBe(253 * 2187);
    expect(geom.expression_basis.length).toBe(383 * 2187);
    expect(geom.expression_basis[42]).toBeCloseTo(-0.003);
  });

  it("handles unaligned .npy payload offsets without throwing RangeError", () => {
    const src = new Float32Array([1.25, -2.5, 3.75, 4.5]);
    const npy = buildNpyBytes("<f4", [4], src, 3);
    // Shift by +1 byte inside an outer buffer to force odd byteOffset.
    const unalignedOuter = new Uint8Array(npy.byteLength + 1);
    unalignedOuter.set(npy, 1);
    const view = unalignedOuter.subarray(1);
    expect(view.byteOffset % 4).toBe(1);

    const parsed = parseNpy(view);
    expect(parsed.data).toBeInstanceOf(Float32Array);
    expect(Array.from(parsed.data)).toEqual([1.25, -2.5, 3.75, 4.5]);
  });

  const realNpzPath = path.resolve(process.cwd(), "geometry.npz");
  const maybeRealIt = fs.existsSync(realNpzPath) ? it : it.skip;

  maybeRealIt("parses local geometry.npz with exact production shapes", async () => {
    const raw = new Uint8Array(fs.readFileSync(realNpzPath));
    const geom = await loadGeometryFromNpz(raw);

    expect(geom.landmark_indices.length).toBe(729);
    expect(geom.trust.length).toBe(729);
    expect(geom.template.length).toBe(729 * 3);
    expect(geom.joints.length).toBe(4 * 3);
    expect(geom.joint_basis.length).toBe(253 * 12);
    expect(geom.weights.length).toBe(729 * 4);
    expect(geom.identity_basis.length).toBe(253 * 2187);
    expect(geom.expression_basis.length).toBe(383 * 2187);
  });
});

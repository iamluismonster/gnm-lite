import type { GeometryData } from "./types";

export interface NpyArray {
  descr: string;
  fortranOrder: boolean;
  shape: number[];
  data: Int32Array | Float32Array;
}

const NPY_MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59] as const;

function parseNpyHeader(headerText: string): {
  descr: string;
  fortranOrder: boolean;
  shape: number[];
} {
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !fortranMatch || !shapeMatch) {
    throw new Error(`Invalid .npy header: ${headerText}`);
  }
  const shapeParts = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const shape = shapeParts.map((s) => {
    const val = Number.parseInt(s, 10);
    if (!Number.isFinite(val) || val < 0) {
      throw new Error(`Invalid .npy shape dimension "${s}"`);
    }
    return val;
  });
  return {
    descr: descrMatch[1],
    fortranOrder: fortranMatch[1] === "True",
    shape,
  };
}

export function parseNpy(bytes: Uint8Array): NpyArray {
  if (bytes.byteLength < 10) {
    throw new Error("Invalid .npy file: shorter than 10 bytes");
  }
  for (let i = 0; i < NPY_MAGIC.length; i += 1) {
    if (bytes[i] !== NPY_MAGIC[i]) {
      throw new Error("Invalid .npy magic header");
    }
  }
  const major = bytes[6];
  const minor = bytes[7];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  let headerLen = 0;
  let headerStart = 10;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    headerStart = 10;
  } else if (major === 2 || major === 3) {
    if (bytes.byteLength < 12) {
      throw new Error("Invalid .npy v2/v3 header");
    }
    headerLen = view.getUint32(8, true);
    headerStart = 12;
  } else {
    throw new Error(`Unsupported .npy version ${major}.${minor}`);
  }

  const dataOffset = headerStart + headerLen;
  if (dataOffset > bytes.byteLength) {
    throw new Error("Truncated .npy header");
  }

  const headerText = new TextDecoder("latin1").decode(
    bytes.subarray(headerStart, dataOffset)
  );
  const { descr, fortranOrder, shape } = parseNpyHeader(headerText);
  if (fortranOrder) {
    throw new Error("Fortran-order .npy arrays are not supported");
  }

  const numElements = shape.reduce((acc, dim) => acc * dim, 1);
  if (descr !== "<i4" && descr !== "|i4" && descr !== "<f4") {
    throw new Error(`Unsupported .npy dtype "${descr}"`);
  }

  const byteLength = numElements * 4;
  if (dataOffset + byteLength > bytes.byteLength) {
    throw new Error(
      `Truncated .npy payload: expected ${byteLength} bytes, got ${
        bytes.byteLength - dataOffset
      }`
    );
  }

  // Copy into a fresh 4-byte-aligned ArrayBuffer whenever the payload is unaligned
  // (or to decouple from the outer buffer so headers can be garbage collected).
  const payloadSlice = bytes.subarray(dataOffset, dataOffset + byteLength);
  let alignedBuffer: ArrayBuffer;
  let alignedOffset = 0;
  if ((bytes.byteOffset + dataOffset) % 4 === 0 && bytes.buffer instanceof ArrayBuffer) {
    alignedBuffer = bytes.buffer;
    alignedOffset = bytes.byteOffset + dataOffset;
  } else {
    alignedBuffer = new ArrayBuffer(byteLength);
    new Uint8Array(alignedBuffer).set(payloadSlice);
    alignedOffset = 0;
  }

  const data =
    descr === "<f4"
      ? new Float32Array(alignedBuffer, alignedOffset, numElements)
      : new Int32Array(alignedBuffer, alignedOffset, numElements);

  return { descr, fortranOrder, shape, data };
}

interface ZipEntryMeta {
  name: string;
  compressionMethod: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
}

function findEocdOffset(bytes: Uint8Array): number {
  const minOffset = Math.max(0, bytes.byteLength - 65_557);
  for (let i = bytes.byteLength - 22; i >= minOffset; i -= 1) {
    if (
      bytes[i] === 0x50 &&
      bytes[i + 1] === 0x4b &&
      bytes[i + 2] === 0x05 &&
      bytes[i + 3] === 0x06
    ) {
      return i;
    }
  }
  return -1;
}

function parseZipDirectory(bytes: Uint8Array): ZipEntryMeta[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const eocdOffset = findEocdOffset(bytes);

  if (eocdOffset >= 0) {
    const entryCount = view.getUint16(eocdOffset + 10, true);
    const cdOffset = view.getUint32(eocdOffset + 16, true);
    const entries: ZipEntryMeta[] = [];
    let cursor = cdOffset;
    const decoder = new TextDecoder("utf-8");

    for (let i = 0; i < entryCount; i += 1) {
      if (cursor + 46 > bytes.byteLength || view.getUint32(cursor, true) !== 0x02014b50) {
        throw new Error("Invalid ZIP central directory header");
      }
      const compressionMethod = view.getUint16(cursor + 10, true);
      const compressedSize = view.getUint32(cursor + 20, true);
      const uncompressedSize = view.getUint32(cursor + 24, true);
      const nameLen = view.getUint16(cursor + 28, true);
      const extraLen = view.getUint16(cursor + 30, true);
      const commentLen = view.getUint16(cursor + 32, true);
      const localHeaderOffset = view.getUint32(cursor + 42, true);

      const nameStart = cursor + 46;
      const name = decoder.decode(bytes.subarray(nameStart, nameStart + nameLen));
      entries.push({
        name,
        compressionMethod,
        compressedSize,
        uncompressedSize,
        localHeaderOffset,
      });
      cursor = nameStart + nameLen + extraLen + commentLen;
    }
    return entries;
  }

  // Fallback: sequential local file headers if EOCD was absent.
  const entries: ZipEntryMeta[] = [];
  const decoder = new TextDecoder("utf-8");
  let cursor = 0;
  while (cursor + 30 <= bytes.byteLength) {
    if (view.getUint32(cursor, true) !== 0x04034b50) {
      break;
    }
    const compressionMethod = view.getUint16(cursor + 8, true);
    const compressedSize = view.getUint32(cursor + 18, true);
    const uncompressedSize = view.getUint32(cursor + 22, true);
    const nameLen = view.getUint16(cursor + 26, true);
    const extraLen = view.getUint16(cursor + 28, true);
    const name = decoder.decode(bytes.subarray(cursor + 30, cursor + 30 + nameLen));
    entries.push({
      name,
      compressionMethod,
      compressedSize,
      uncompressedSize,
      localHeaderOffset: cursor,
    });
    cursor += 30 + nameLen + extraLen + compressedSize;
  }
  return entries;
}

async function inflateDeflateRaw(compressed: Uint8Array): Promise<Uint8Array> {
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  const stream = new Blob([copy])
    .stream()
    .pipeThrough(new DecompressionStream("deflate-raw"));
  const buffer = await new Response(stream).arrayBuffer();
  return new Uint8Array(buffer);
}

export async function parseNpz(
  bytes: Uint8Array
): Promise<Record<string, NpyArray>> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const entries = parseZipDirectory(bytes);
  const result: Record<string, NpyArray> = {};

  for (const entry of entries) {
    if (!entry.name.endsWith(".npy")) {
      continue;
    }
    const lh = entry.localHeaderOffset;
    if (lh + 30 > bytes.byteLength || view.getUint32(lh, true) !== 0x04034b50) {
      throw new Error(`Invalid local ZIP header for ${entry.name}`);
    }
    const localNameLen = view.getUint16(lh + 26, true);
    const localExtraLen = view.getUint16(lh + 28, true);
    const dataStart = lh + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > bytes.byteLength) {
      throw new Error(`Truncated ZIP entry for ${entry.name}`);
    }
    const compressedSlice = bytes.subarray(dataStart, dataEnd);

    let rawNpy: Uint8Array;
    if (entry.compressionMethod === 0) {
      rawNpy = compressedSlice;
    } else if (entry.compressionMethod === 8) {
      rawNpy = await inflateDeflateRaw(compressedSlice);
    } else {
      throw new Error(
        `Unsupported ZIP compression method ${entry.compressionMethod} for ${entry.name}`
      );
    }

    const key = entry.name.replace(/\.npy$/, "");
    result[key] = parseNpy(rawNpy);
  }

  return result;
}

function assertShape(
  arr: NpyArray | undefined,
  key: string,
  expectedShape: number[],
  expectedType: "int32" | "float32"
): Int32Array | Float32Array {
  if (!arr) {
    throw new Error(`geometry.npz missing required entry "${key}.npy"`);
  }
  if (
    arr.shape.length !== expectedShape.length ||
    arr.shape.some((dim, i) => dim !== expectedShape[i])
  ) {
    throw new Error(
      `Unexpected shape for ${key}: got (${arr.shape.join(",")}), expected (${expectedShape.join(",")})`
    );
  }
  if (expectedType === "int32" && !(arr.data instanceof Int32Array)) {
    throw new Error(`Expected Int32Array for ${key}, got ${arr.descr}`);
  }
  if (expectedType === "float32" && !(arr.data instanceof Float32Array)) {
    throw new Error(`Expected Float32Array for ${key}, got ${arr.descr}`);
  }
  return arr.data;
}

export async function loadGeometryFromNpz(
  npzBytes: Uint8Array
): Promise<GeometryData> {
  const arrays = await parseNpz(npzBytes);
  return {
    landmark_indices: assertShape(
      arrays.landmark_indices,
      "landmark_indices",
      [729],
      "int32"
    ) as Int32Array,
    trust: assertShape(arrays.trust, "trust", [729], "float32") as Float32Array,
    template: assertShape(
      arrays.template,
      "template",
      [729, 3],
      "float32"
    ) as Float32Array,
    joints: assertShape(arrays.joints, "joints", [4, 3], "float32") as Float32Array,
    joint_basis: assertShape(
      arrays.joint_basis,
      "joint_basis",
      [253, 12],
      "float32"
    ) as Float32Array,
    weights: assertShape(
      arrays.weights,
      "weights",
      [729, 4],
      "float32"
    ) as Float32Array,
    identity_basis: assertShape(
      arrays.identity_basis,
      "identity_basis",
      [253, 2187],
      "float32"
    ) as Float32Array,
    expression_basis: assertShape(
      arrays.expression_basis,
      "expression_basis",
      [383, 2187],
      "float32"
    ) as Float32Array,
  };
}

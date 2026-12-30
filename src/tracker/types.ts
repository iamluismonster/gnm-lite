export type BackendPreference = "auto" | "webgpu" | "wasm";
export type ActiveBackend = "webgpu" | "wasm";
export type LandmarkModelName = "landmarks_fp16.onnx" | "landmarks.onnx";

export type RegionId =
  | "eyes"
  | "iris"
  | "lips_inner"
  | "lips_outer"
  | "eye_surround"
  | "mouth_inner"
  | "ears"
  | "face_base";

export interface RegionMeta {
  id: RegionId;
  label: string;
  count: number;
  defaultEnabled: boolean;
  trustValue: number;
}

export interface FilterConfig {
  enabled: boolean;
  min_cutoff: number;
  beta: number;
  d_cutoff: number;
  stabilize_pose: boolean;
  regions: RegionId[];
}

export interface GeometryData {
  landmark_indices: Int32Array;
  trust: Float32Array;
  template: Float32Array;
  joints: Float32Array;
  joint_basis: Float32Array;
  weights: Float32Array;
  identity_basis: Float32Array;
  expression_basis: Float32Array;
}

export interface TrackingResult {
  found: boolean;
  width: number;
  height: number;
  fov: number;
  refine: boolean;
  backend: ActiveBackend;
  model: LandmarkModelName;
  latencyMs: number;
  /** Flattened 729x2 [x0, y0, x1, y1, ...] in image pixel coordinates. */
  points: Float32Array | null;
  /** Per-landmark critical flag (length 729, 1 = critical, 0 = pass-through). */
  criticalMask: Uint8Array | null;
  /** Flattened 4x3x3 rotation matrices (length 36) [neck, head, leftEye, rightEye]. */
  rotmats: Float32Array | null;
  /** Camera-space neck translation [tx, ty, tz] (length 3). */
  translation: Float32Array | null;
}

export interface DownloadProgress {
  file: string;
  loaded: number;
  total: number | null;
  stage: "downloading" | "cached" | "initializing";
}

export type WorkerInboundMessage =
  | {
      type: "init";
      backend: BackendPreference;
      ortBaseUrl: string;
      modelsBaseUrl: string;
      fov: number;
      refine: boolean;
      filter: FilterConfig;
    }
  | {
      type: "frame";
      bitmap: ImageBitmap;
      fov: number;
      ts: number;
    }
  | {
      type: "reset";
    }
  | {
      type: "config";
      fov?: number;
      refine?: boolean;
      filter?: Partial<FilterConfig>;
      backend?: BackendPreference;
    }
  | {
      type: "clear_cache";
    };

export type WorkerOutboundMessage =
  | {
      type: "progress";
      progress: DownloadProgress;
    }
  | {
      type: "ready";
      backend: ActiveBackend;
      model: LandmarkModelName;
      regions: RegionMeta[];
      criticalIndices: number[];
    }
  | {
      type: "result";
      result: TrackingResult;
    }
  | {
      type: "reset_ack";
    }
  | {
      type: "config_ack";
      fov: number;
      refine: boolean;
      backend: ActiveBackend;
      model: LandmarkModelName;
      filter: FilterConfig;
      criticalIndices: number[];
    }
  | {
      type: "cache_cleared";
    }
  | {
      type: "error";
      message: string;
      fatal?: boolean;
    };

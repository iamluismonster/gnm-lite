# browser-refiner-and-stabilizer Specification

## Purpose

Decompress `geometry.npz` in-browser, refine 3DMM parameters and 729 landmarks via a TypeScript `Refiner` port matching Python parity, and stabilize critical facial landmarks and rotations with `OneEuroFilter` and `LandmarkStabilizer`.

## Requirements

### Requirement: Browser geometry.npz and .npy v1.0 Parser

The loader MUST parse DEFLATE-compressed ZIP entries in `geometry.npz` via `DecompressionStream("deflate-raw")` and decode all 8 `.npy` v1.0 C-order arrays (`Int32Array`/`Float32Array`), handling unaligned byte offsets cleanly.

#### Scenario: All 8 geometry arrays parse with exact shapes and dtypes

- GIVEN raw bytes of unmodified `geometry.npz`
- WHEN parsing the ZIP archive and `.npy` v1.0 headers
- THEN it MUST decode `landmark_indices` (`Int32Array`, `729`), `trust` (`729`), `template` (`729,3`), `joints` (`4,3`), `joint_basis` (`253,12`), `weights` (`729,4`), `identity_basis` (`253,2187`), and `expression_basis` (`383,2187`) as `Float32Array`s.

#### Scenario: Unaligned .npy payload offset succeeds

- GIVEN an `.npy` entry whose tensor payload byte offset is not a multiple of 4
- WHEN constructing typed array views
- THEN the parser MUST copy the byte slice to an aligned buffer before creating `Int32Array` or `Float32Array` without throwing a `RangeError`.

### Requirement: TypeScript Refiner Numerical Parity

The TypeScript `Refiner` MUST implement `updateIdentity`, `skin`, 2-pass IRLS Jacobian (`106x106` `Float64Array` normal equations solve with `stiffness` and temporal `previous` damping), Rodrigues `3x3`, and iris `aim()`, matching `tests/fixtures/golden_example.json`.

#### Scenario: Golden fixture parity for Refiner outputs

- GIVEN `tests/fixtures/golden_example.json` raw inputs (`points`, `sigma`, `camera_to_image`, `expression`, `identity`, `rotmats`, `translation`)
- WHEN executing `Refiner` in TypeScript
- THEN `updateIdentity`, `skin`, 2-pass `106x106` `Float64Array` IRLS solve, Rodrigues `3x3`, and iris `aim()` MUST match Python `Refiner` outputs within tight numerical tolerance (`< 1e-4` on coefficients/rotations and `< 1e-2 px` on points).

#### Scenario: Temporal damping, rejection, and min-depth guard

- GIVEN a frame with `min(verts[:, 2]) < 0.03` or post-IRLS residual exceeding `0.055 * max(ptp(points))`
- WHEN `Refiner` runs
- THEN it MUST return `null` without corrupting state, and on valid subsequent frames MUST apply `2.75 * (previous - expression[ACTIVE])` temporal damping.

### Requirement: OneEuroFilter and LandmarkStabilizer

`OneEuroFilter` and `LandmarkStabilizer` MUST partition the 729 landmarks using the 8 `trust` anatomical masks (`34+16+26+46+86+66+30+425 = 729`), attenuate enabled critical-point jitter while leaving non-critical points identical, and re-project `rotmats` onto `SO(3)`.

#### Scenario: Critical-point jitter attenuation and non-critical passthrough

- GIVEN synthetic noisy landmark sequences and selected critical-point masks (`eyes`, `iris`, `lips_inner`, `lips_outer`, `eye_surround`, `mouth_inner`, `ears`, `face_base`)
- WHEN `LandmarkStabilizer` filters the sequence with `dt` clamped to `[1e-4, 1.0]`
- THEN enabled critical-region points MUST show reduced high-frequency jitter while disabled non-critical points MUST remain bit-for-bit identical to input.

#### Scenario: Rotation stabilization preserves SO(3) manifold

- GIVEN `stabilize_pose = true` and `4x3x3` `rotmats`
- WHEN `OneEuroFilter` filters the matrices and projects each `3x3` matrix back onto `SO(3)`
- THEN every output rotation matrix `R` MUST satisfy `R^T R ≈ I` and `det(R) ≈ 1` within `1e-5`.

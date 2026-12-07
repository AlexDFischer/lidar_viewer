//! Screen-center vertex scan kernel for packed 16-byte LiDAR vertices.

use core::ffi::c_int;
use core::mem::{offset_of, size_of};
use core::slice;

#[repr(C)]
pub struct Vertex {
    xyz: [f32; 3],
    intensity: u16,
    classification: u8,
    padding: u8,
}

const _: () = assert!(
    size_of::<Vertex>() == 16 && offset_of!(Vertex, classification) == 14,
    "Vertex must match the viewer's packed point cache"
);

/// Mirrors `PickQuery` in `point_scan.py`. Bump the function suffix for ABI changes.
#[repr(C)]
pub struct PickQuery {
    matrix: [f32; 16],
    half_width: f32,
    half_height: f32,
    radius_sq: f64,
    ground_x: f64,
    ground_y: f64,
    ground_radius_sq: f64,
    eye_x: f64,
    eye_y: f64,
    eye_z: f64,
    ground_clip: c_int,
    hidden: [u8; 256],
}

#[inline(always)]
fn project(xyz: &[f32; 3], matrix: &[f32; 16], col: usize) -> f32 {
    ((xyz[0] * matrix[col] + xyz[1] * matrix[4 + col]) + xyz[2] * matrix[8 + col])
        + matrix[12 + col]
}

/// Return the first vertex with the best rank, or `count` if no vertex qualifies.
///
/// # Safety
/// - `points` must be valid for reads of `count` `Vertex` elements (when `count > 0`).
/// - `query` must be a valid, aligned pointer to a `PickQuery`.
/// - `rank` must be valid for writes of 2 `f64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_scan_center_v1(
    points: *const Vertex,
    count: usize,
    query: *const PickQuery,
    rank: *mut f64,
) -> usize {
    let query = unsafe { &*query };
    let rank_out = unsafe { slice::from_raw_parts_mut(rank, 2) };
    let mut best = count;
    let mut best_eye = f64::INFINITY;
    let mut best_screen = f64::INFINITY;

    if count == 0 {
        rank_out[0] = best_eye;
        rank_out[1] = best_screen;
        return best;
    }

    let vertices = unsafe { slice::from_raw_parts(points, count) };
    let m = &query.matrix;
    let half_w = query.half_width;
    let half_h = query.half_height;
    let full_w = half_w * 2.0_f32;
    let full_h = half_h * 2.0_f32;
    let radius_sq = query.radius_sq;
    let ground_clip = query.ground_clip != 0;
    let ground_x = query.ground_x;
    let ground_y = query.ground_y;
    let ground_radius_sq = query.ground_radius_sq;
    let eye_x = query.eye_x;
    let eye_y = query.eye_y;
    let eye_z = query.eye_z;
    let hidden = &query.hidden;

    for (i, vertex) in vertices.iter().enumerate() {
        if hidden[vertex.classification as usize] != 0 {
            continue;
        }
        let xyz = &vertex.xyz;
        let w = project(xyz, m, 3);
        if !(w > 0.0_f32) {
            continue;
        }
        let px = (project(xyz, m, 0) / w + 1.0_f32) * half_w;
        if !(px >= 0.0_f32 && px <= full_w) {
            continue;
        }
        let py = (1.0_f32 - project(xyz, m, 1) / w) * half_h;
        if !(py >= 0.0_f32 && py <= full_h) {
            continue;
        }

        let screen_x = px - half_w;
        let screen_y = py - half_h;
        let distance = (screen_x * screen_x + screen_y * screen_y) as f64;
        if !(distance <= radius_sq) {
            continue;
        }

        if ground_clip {
            let dx = xyz[0] as f64 - ground_x;
            let dy = xyz[1] as f64 - ground_y;
            if !(dx * dx + dy * dy <= ground_radius_sq) {
                continue;
            }
        }

        let depth = project(xyz, m, 2) / w;
        if !(depth >= -1.0_f32 && depth <= 1.0_f32) {
            continue;
        }

        let dx = xyz[0] as f64 - eye_x;
        let dy = xyz[1] as f64 - eye_y;
        let dz = xyz[2] as f64 - eye_z;
        let eye_distance = (dx * dx + dy * dy) + dz * dz;
        if eye_distance.is_finite()
            && (eye_distance < best_eye || (eye_distance == best_eye && distance < best_screen))
        {
            best = i;
            best_eye = eye_distance;
            best_screen = distance;
        }
    }

    rank_out[0] = best_eye;
    rank_out[1] = best_screen;
    best
}

//! Priority-Flood depression filling (Barnes et al., 2014) and DEM rasterization kernels.

use core::ffi::c_int;
use core::mem::{offset_of, size_of};
use core::slice;

#[repr(C)]
pub struct TerrainVertex {
    x: f32,
    y: f32,
    z: f32,
    intensity: u16,
    classification: u8,
    pad: u8,
}

const _: () = assert!(
    size_of::<TerrainVertex>() == 16 && offset_of!(TerrainVertex, classification) == 14,
    "TerrainVertex must match the viewer's packed point cache"
);

#[inline(always)]
fn heap_push<I: Copy>(heap_idx: &mut [I], heap_val: &mut [f32], size: &mut usize, idx: I, val: f32) {
    let mut i = *size;
    *size = i + 1;
    unsafe {
        while i > 0 {
            let parent = (i - 1) >> 1;
            let pv = *heap_val.get_unchecked(parent);
            if pv <= val {
                break;
            }
            *heap_idx.get_unchecked_mut(i) = *heap_idx.get_unchecked(parent);
            *heap_val.get_unchecked_mut(i) = pv;
            i = parent;
        }
        *heap_idx.get_unchecked_mut(i) = idx;
        *heap_val.get_unchecked_mut(i) = val;
    }
}

#[inline(always)]
fn heap_pop<I: Copy>(heap_idx: &mut [I], heap_val: &mut [f32], size: &mut usize) -> (I, f32) {
    unsafe {
        let out_idx = *heap_idx.get_unchecked(0);
        let out_val = *heap_val.get_unchecked(0);
        *size -= 1;
        let n = *size;
        if n == 0 {
            return (out_idx, out_val);
        }
        let last_idx = *heap_idx.get_unchecked(n);
        let last_val = *heap_val.get_unchecked(n);
        let mut i = 0usize;
        loop {
            let left = (i << 1) + 1;
            if left >= n {
                break;
            }
            let right = left + 1;
            let mut best = left;
            let mut best_val = *heap_val.get_unchecked(left);
            if right < n {
                let rv = *heap_val.get_unchecked(right);
                if rv < best_val {
                    best = right;
                    best_val = rv;
                }
            }
            if last_val <= best_val {
                break;
            }
            *heap_idx.get_unchecked_mut(i) = *heap_idx.get_unchecked(best);
            *heap_val.get_unchecked_mut(i) = best_val;
            i = best;
        }
        *heap_idx.get_unchecked_mut(i) = last_idx;
        *heap_val.get_unchecked_mut(i) = last_val;
        (out_idx, out_val)
    }
}

trait GridIndex: Copy {
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
    fn div_rem(self, cols: usize) -> (usize, usize);
}

impl GridIndex for u32 {
    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v as u32
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
    #[inline(always)]
    fn div_rem(self, cols: usize) -> (usize, usize) {
        let c32 = cols as u32;
        ((self / c32) as usize, (self % c32) as usize)
    }
}

impl GridIndex for usize {
    #[inline(always)]
    fn from_usize(v: usize) -> Self {
        v
    }
    #[inline(always)]
    fn to_usize(self) -> usize {
        self
    }
    #[inline(always)]
    fn div_rem(self, cols: usize) -> (usize, usize) {
        (self / cols, self % cols)
    }
}

fn fill_dem_impl<I: GridIndex>(rows: usize, cols: usize, dem: &[f32], filled: &mut [f32]) -> c_int {
    let total = rows * cols;
    filled.copy_from_slice(dem);

    let mut visited: Vec<u8> = Vec::new();
    let mut queue: Vec<I> = Vec::new();
    let mut heap_idx: Vec<I> = Vec::new();
    let mut heap_val: Vec<f32> = Vec::new();

    if visited.try_reserve_exact(total).is_err()
        || queue.try_reserve_exact(total).is_err()
        || heap_idx.try_reserve_exact(total).is_err()
        || heap_val.try_reserve_exact(total).is_err()
    {
        return -1;
    }

    visited.resize(total, 0);
    // Safety: elements of queue, heap_idx, and heap_val are only read after being written.
    unsafe {
        queue.set_len(total);
        heap_idx.set_len(total);
        heap_val.set_len(total);
    }

    let mut q_head = 0usize;
    let mut q_tail = 0usize;

    // 1. Flood-fill exterior NoData (NaN) from the grid perimeter (4-connected).
    unsafe {
        for r in 0..rows {
            let row_off = r * cols;
            if r == 0 || r == rows - 1 {
                for c in 0..cols {
                    let idx = row_off + c;
                    if dem.get_unchecked(idx).is_nan() && *visited.get_unchecked(idx) == 0 {
                        *visited.get_unchecked_mut(idx) = 2;
                        *queue.get_unchecked_mut(q_tail) = I::from_usize(idx);
                        q_tail += 1;
                    }
                }
            } else {
                let left = row_off;
                if dem.get_unchecked(left).is_nan() && *visited.get_unchecked(left) == 0 {
                    *visited.get_unchecked_mut(left) = 2;
                    *queue.get_unchecked_mut(q_tail) = I::from_usize(left);
                    q_tail += 1;
                }
                let right = row_off + cols - 1;
                if dem.get_unchecked(right).is_nan() && *visited.get_unchecked(right) == 0 {
                    *visited.get_unchecked_mut(right) = 2;
                    *queue.get_unchecked_mut(q_tail) = I::from_usize(right);
                    q_tail += 1;
                }
            }
        }

        const DR4: [isize; 4] = [-1, 1, 0, 0];
        const DC4: [isize; 4] = [0, 0, -1, 1];
        let rows_i = rows as isize;
        let cols_i = cols as isize;

        while q_head < q_tail {
            let raw = *queue.get_unchecked(q_head);
            q_head += 1;
            let (r, c) = raw.div_rem(cols);
            let ri = r as isize;
            let ci = c as isize;
            for k in 0..4 {
                let nr = ri + DR4[k];
                let nc = ci + DC4[k];
                if nr < 0 || nr >= rows_i || nc < 0 || nc >= cols_i {
                    continue;
                }
                let nidx = (nr as usize) * cols + (nc as usize);
                if *visited.get_unchecked(nidx) == 0 && dem.get_unchecked(nidx).is_nan() {
                    *visited.get_unchecked_mut(nidx) = 2;
                    *queue.get_unchecked_mut(q_tail) = I::from_usize(nidx);
                    q_tail += 1;
                }
            }
        }

        // 2. Seed valid boundary cells and valid cells adjacent to exterior NoData.
        const DR8: [isize; 8] = [-1, -1, -1, 0, 0, 1, 1, 1];
        const DC8: [isize; 8] = [-1, 0, 1, -1, 1, -1, 0, 1];
        let mut heap_size = 0usize;

        for r in 0..rows {
            let row_off = r * cols;
            let row_edge = r == 0 || r == rows - 1;
            for c in 0..cols {
                let idx = row_off + c;
                let z = *dem.get_unchecked(idx);
                if z.is_nan() {
                    if *visited.get_unchecked(idx) == 0 {
                        *visited.get_unchecked_mut(idx) = 1;
                    }
                    continue;
                }
                let mut is_border = row_edge || c == 0 || c == cols - 1;
                if !is_border {
                    let ri = r as isize;
                    let ci = c as isize;
                    for k in 0..8 {
                        let nidx = ((ri + DR8[k]) as usize) * cols + ((ci + DC8[k]) as usize);
                        if *visited.get_unchecked(nidx) == 2 {
                            is_border = true;
                            break;
                        }
                    }
                }
                if is_border {
                    *visited.get_unchecked_mut(idx) = 1;
                    heap_push(&mut heap_idx, &mut heap_val, &mut heap_size, I::from_usize(idx), z);
                }
            }
        }

        // 3. Priority-Flood with FIFO pit queue.
        q_head = 0;
        q_tail = 0;
        while q_head < q_tail || heap_size > 0 {
            let (raw_idx, spill) = if q_head < q_tail {
                let raw = *queue.get_unchecked(q_head);
                q_head += 1;
                (raw, *filled.get_unchecked(raw.to_usize()))
            } else {
                heap_pop(&mut heap_idx, &mut heap_val, &mut heap_size)
            };
            let (r, c) = raw_idx.div_rem(cols);
            let ri = r as isize;
            let ci = c as isize;
            for k in 0..8 {
                let nr = ri + DR8[k];
                let nc = ci + DC8[k];
                if nr < 0 || nr >= rows_i || nc < 0 || nc >= cols_i {
                    continue;
                }
                let nidx = (nr as usize) * cols + (nc as usize);
                if *visited.get_unchecked(nidx) != 0 {
                    continue;
                }
                *visited.get_unchecked_mut(nidx) = 1;
                let z = *dem.get_unchecked(nidx);
                if z < spill {
                    *filled.get_unchecked_mut(nidx) = spill;
                    *queue.get_unchecked_mut(q_tail) = I::from_usize(nidx);
                    q_tail += 1;
                } else {
                    *filled.get_unchecked_mut(nidx) = z;
                    heap_push(
                        &mut heap_idx,
                        &mut heap_val,
                        &mut heap_size,
                        I::from_usize(nidx),
                        z,
                    );
                }
            }
        }
    }

    0
}

/// Priority-Flood depression filling.
///
/// # Safety
/// `dem` and `filled` must be valid, non-overlapping buffers of length `rows * cols`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_fill_dem_v1(
    rows: i64,
    cols: i64,
    dem: *const f32,
    filled: *mut f32,
) -> c_int {
    if rows <= 0 || cols <= 0 {
        return 0;
    }
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let Some(total) = rows_u.checked_mul(cols_u) else {
        return -1;
    };
    let dem_slice = unsafe { slice::from_raw_parts(dem, total) };
    let filled_slice = unsafe { slice::from_raw_parts_mut(filled, total) };

    if total <= u32::MAX as usize {
        fill_dem_impl::<u32>(rows_u, cols_u, dem_slice, filled_slice)
    } else {
        fill_dem_impl::<usize>(rows_u, cols_u, dem_slice, filled_slice)
    }
}

/// Rasterize packed vertices into a 1x1 cell minimum-Z DEM grid.
///
/// # Safety
/// `points` must be valid for `count` elements, `keep_class` for 256 elements,
/// and `dem_z`/`dem_cls` for `rows * cols` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_rasterize_dem_1x1_v1(
    count: i64,
    points: *const TerrainVertex,
    keep_class: *const u8,
    rows: i64,
    cols: i64,
    x_min: f64,
    y_min: f64,
    resolution: f64,
    dem_z: *mut f32,
    dem_cls: *mut u8,
) {
    if count <= 0 || rows <= 0 || cols <= 0 || resolution <= 0.0 {
        return;
    }
    let count_u = count as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let total = rows_u * cols_u;
    let pts = unsafe { slice::from_raw_parts(points, count_u) };
    let keep = unsafe { &*(keep_class as *const [u8; 256]) };
    let dem_z = unsafe { slice::from_raw_parts_mut(dem_z, total) };
    let dem_cls = unsafe { slice::from_raw_parts_mut(dem_cls, total) };

    let inv_res = 1.0 / resolution;
    let max_c = cols_u - 1;
    let max_r = rows_u - 1;
    let max_c_f = max_c as f64;
    let max_r_f = max_r as f64;

    for pt in pts {
        let cls = pt.classification;
        if keep[cls as usize] == 0 {
            continue;
        }
        let gx = (pt.x as f64 - x_min) * inv_res;
        let gy = (pt.y as f64 - y_min) * inv_res;
        let c = if gx >= max_c_f {
            max_c
        } else if gx > 0.0 {
            // Safety: 0.0 < gx < max_c_f guarantees gx is finite and fits in usize.
            unsafe { gx.to_int_unchecked::<usize>() }
        } else {
            0
        };
        let r = if gy >= max_r_f {
            max_r
        } else if gy > 0.0 {
            // Safety: 0.0 < gy < max_r_f guarantees gy is finite and fits in usize.
            unsafe { gy.to_int_unchecked::<usize>() }
        } else {
            0
        };
        let idx = r * cols_u + c;
        let z = pt.z;
        unsafe {
            let cell_z = dem_z.get_unchecked_mut(idx);
            if z < *cell_z {
                *cell_z = z;
                *dem_cls.get_unchecked_mut(idx) = cls;
            }
        }
    }
}

/// Fill empty (`+inf`) DEM cells with the minimum of their 4-connected neighbors.
///
/// # Safety
/// All grid pointers must be valid for `rows * cols` elements; `src_*` and `dem_*` must not alias.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_fill_empty_adj4_v1(
    rows: i64,
    cols: i64,
    src_z: *const f32,
    src_cls: *const u8,
    dem_z: *mut f32,
    dem_cls: *mut u8,
) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let total = rows_u * cols_u;
    let src_z = unsafe { slice::from_raw_parts(src_z, total) };
    let src_cls = unsafe { slice::from_raw_parts(src_cls, total) };
    let dem_z = unsafe { slice::from_raw_parts_mut(dem_z, total) };
    let dem_cls = unsafe { slice::from_raw_parts_mut(dem_cls, total) };

    const DR: [isize; 4] = [-1, 1, 0, 0];
    const DC: [isize; 4] = [0, 0, -1, 1];
    let rows_i = rows_u as isize;
    let cols_i = cols_u as isize;

    unsafe {
        for r in 0..rows_u {
            let row_off = r * cols_u;
            let ri = r as isize;
            for c in 0..cols_u {
                let idx = row_off + c;
                if !src_z.get_unchecked(idx).is_infinite() {
                    continue;
                }
                let ci = c as isize;
                let mut best = f32::INFINITY;
                let mut best_cls = 0u8;
                for k in 0..4 {
                    let nr = ri + DR[k];
                    let nc = ci + DC[k];
                    if nr < 0 || nr >= rows_i || nc < 0 || nc >= cols_i {
                        continue;
                    }
                    let nidx = (nr as usize) * cols_u + (nc as usize);
                    let nz = *src_z.get_unchecked(nidx);
                    if nz < best {
                        best = nz;
                        best_cls = *src_cls.get_unchecked(nidx);
                    }
                }
                if !best.is_infinite() {
                    *dem_z.get_unchecked_mut(idx) = best;
                    *dem_cls.get_unchecked_mut(idx) = best_cls;
                }
            }
        }
    }
}

/// Rasterize packed vertices using a circular search radius `resolution * sqrt(2)`.
///
/// # Safety
/// `points` must be valid for `count` elements, `keep_class` for 256 elements,
/// and `dem_z`/`dem_cls` for `rows * cols` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_rasterize_dem_v1(
    count: i64,
    points: *const TerrainVertex,
    keep_class: *const u8,
    rows: i64,
    cols: i64,
    x_min: f64,
    y_min: f64,
    resolution: f64,
    dem_z: *mut f32,
    dem_cls: *mut u8,
) {
    if count <= 0 || rows <= 0 || cols <= 0 || resolution <= 0.0 {
        return;
    }
    let count_u = count as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let total = rows_u * cols_u;
    let pts = unsafe { slice::from_raw_parts(points, count_u) };
    let keep = unsafe { &*(keep_class as *const [u8; 256]) };
    let dem_z = unsafe { slice::from_raw_parts_mut(dem_z, total) };
    let dem_cls = unsafe { slice::from_raw_parts_mut(dem_cls, total) };

    let inv_res = 1.0 / resolution;
    // Match PDAL writers.gdal default circular search radius = resolution * sqrt(2).
    const RADIUS_SQ: f64 = 2.0;
    let max_r = rows - 1;
    let max_c = cols - 1;
    let fx_hi = cols as f64 + 0.5;
    let fy_hi = rows as f64 + 0.5;

    for pt in pts {
        let cls = pt.classification;
        if keep[cls as usize] == 0 {
            continue;
        }
        let fx = (pt.x as f64 - x_min) * inv_res - 0.5;
        let fy = (pt.y as f64 - y_min) * inv_res - 0.5;
        if !(fx >= -1.5 && fx <= fx_hi && fy >= -1.5 && fy <= fy_hi) {
            continue;
        }
        // Safety: fx and fy are bounded and finite within [-1.5, dim + 0.5].
        let c0 = unsafe { (if fx >= 0.0 { fx + 0.5 } else { fx - 0.5 }).to_int_unchecked::<i64>() };
        let r0 = unsafe { (if fy >= 0.0 { fy + 0.5 } else { fy - 0.5 }).to_int_unchecked::<i64>() };
        let z = pt.z;

        let r_start = (r0 - 1).max(0);
        let r_end_excl = (r0 + 1).min(max_r) + 1;
        let c_start = (c0 - 1).max(0);
        let c_end_excl = (c0 + 1).min(max_c) + 1;

        for r in r_start..r_end_excl {
            let dy = r as f64 - fy;
            let dy_sq = dy * dy;
            if dy_sq > RADIUS_SQ {
                continue;
            }
            let row_off = (r as usize) * cols_u;
            for c in c_start..c_end_excl {
                let dx = c as f64 - fx;
                if dx * dx + dy_sq <= RADIUS_SQ {
                    let idx = row_off + (c as usize);
                    unsafe {
                        let cell_z = dem_z.get_unchecked_mut(idx);
                        if z < *cell_z {
                            *cell_z = z;
                            *dem_cls.get_unchecked_mut(idx) = cls;
                        }
                    }
                }
            }
        }
    }
}

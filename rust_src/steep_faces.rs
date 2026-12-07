//! Priority-queue frontier growth kernel for steep-face triangulation.

#[inline(always)]
unsafe fn pop_min(heap: *mut isize, size: &mut usize) -> usize {
    unsafe {
        let first = *heap;
        *size -= 1;
        let n = *size;
        let last = *heap.add(n);
        let mut parent = 0usize;
        let half = n / 2;
        while parent < half {
            let mut child = 2 * parent + 1;
            let mut child_val = *heap.add(child);
            if child + 1 < n {
                let right_val = *heap.add(child + 1);
                if right_val < child_val {
                    child += 1;
                    child_val = right_val;
                }
            }
            if last <= child_val {
                break;
            }
            *heap.add(parent) = child_val;
            parent = child;
        }
        *heap.add(parent) = last;
        first as usize
    }
}

#[inline(always)]
unsafe fn push_rank(heap: *mut isize, size: &mut usize, rank: isize) {
    unsafe {
        let mut child = *size;
        *size = child + 1;
        while child > 0 {
            let parent = (child - 1) / 2;
            let parent_val = *heap.add(parent);
            if parent_val <= rank {
                break;
            }
            *heap.add(child) = parent_val;
            child = parent;
        }
        *heap.add(child) = rank;
    }
}

/// Accept steep triangles from the tile-wide boundary in priority order.
///
/// All indices come from the NumPy edge table. Each face is queued at most once.
///
/// # Safety
/// All pointer arguments must point to valid, non-overlapping buffers sized according
/// to the NumPy edge table produced by `triangulation.grow_steep_faces`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrain_grow_steep_faces_v1(
    face_count: usize,
    priority: *const isize,
    rank: *const isize,
    edge_ids: *const isize,
    order: *const isize,
    starts: *const isize,
    uses: *mut u32,
    queued: *mut u8,
    added: *mut u8,
    heap: *mut isize,
) {
    unsafe {
        let mut size = 0usize;
        for i in 0..face_count {
            let face = *priority.add(i) as usize;
            if *queued.add(face) != 0 {
                *heap.add(size) = i as isize;
                size += 1;
            }
        }
        while size > 0 {
            let face = *priority.add(pop_min(heap, &mut size)) as usize;
            let edges = edge_ids.add(3 * face);
            let e0 = *edges as usize;
            let e1 = *edges.add(1) as usize;
            let e2 = *edges.add(2) as usize;
            if *uses.add(e0) >= 2 || *uses.add(e1) >= 2 || *uses.add(e2) >= 2 {
                continue;
            }
            *added.add(face) = 1;
            for edge in [e0, e1, e2] {
                let u = uses.add(edge);
                *u += 1;
                if *u != 1 {
                    continue;
                }
                let start = *starts.add(edge) as usize;
                let end = *starts.add(edge + 1) as usize;
                for j in start..end {
                    let neighbor = (*order.add(j) as usize) / 3;
                    let q = queued.add(neighbor);
                    if *q == 0 {
                        *q = 1;
                        push_rank(heap, &mut size, *rank.add(neighbor));
                    }
                }
            }
        }
    }
}

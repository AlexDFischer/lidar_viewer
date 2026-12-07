#include <stddef.h>
#include <stdint.h>

static size_t pop_min(intptr_t *heap, size_t *size)
{
    intptr_t first = heap[0];
    intptr_t last = heap[--*size];
    size_t parent = 0;
    while (parent < *size / 2) {
        size_t child = 2 * parent + 1;
        if (child + 1 < *size && heap[child + 1] < heap[child])
            ++child;
        if (last <= heap[child])
            break;
        heap[parent] = heap[child];
        parent = child;
    }
    heap[parent] = last;
    return first;
}

static void push_rank(intptr_t *heap, size_t *size, intptr_t rank)
{
    size_t child = (*size)++;
    while (child > 0 && heap[(child - 1) / 2] > rank) {
        size_t parent = (child - 1) / 2;
        heap[child] = heap[parent];
        child = parent;
    }
    heap[child] = rank;
}

/* All indices come from the NumPy edge table. Each face is queued at most once. */
void terrain_grow_steep_faces_v1(size_t face_count, const intptr_t *priority,
                                 const intptr_t *rank, const intptr_t *edge_ids,
                                 const intptr_t *order, const intptr_t *starts,
                                 uint32_t *uses, uint8_t *queued, uint8_t *added,
                                 intptr_t *heap)
{
    size_t size = 0;
    for (size_t i = 0; i < face_count; ++i) {
        if (queued[priority[i]])
            heap[size++] = i;
    }
    while (size) {
        size_t face = priority[pop_min(heap, &size)];
        const intptr_t *edges = edge_ids + 3 * face;
        if (uses[edges[0]] >= 2 || uses[edges[1]] >= 2 || uses[edges[2]] >= 2)
            continue;
        added[face] = 1;
        for (size_t i = 0; i < 3; ++i) {
            size_t edge = edges[i];
            if (++uses[edge] != 1)
                continue;
            for (intptr_t j = starts[edge]; j < starts[edge + 1]; ++j) {
                size_t neighbor = order[j] / 3;
                if (!queued[neighbor]) {
                    queued[neighbor] = 1;
                    push_rank(heap, &size, rank[neighbor]);
                }
            }
        }
    }
}

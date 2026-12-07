/* Priority-Flood depression filling kernel (Barnes et al., 2014). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void heap_push(int64_t *heap_idx, float *heap_val, int64_t *size, int64_t idx, float val) {
    int64_t i = (*size)++;
    while (i > 0) {
        int64_t parent = (i - 1) >> 1;
        if (heap_val[parent] <= val) {
            break;
        }
        heap_idx[i] = heap_idx[parent];
        heap_val[i] = heap_val[parent];
        i = parent;
    }
    heap_idx[i] = idx;
    heap_val[i] = val;
}

static void heap_pop(int64_t *heap_idx, float *heap_val, int64_t *size, int64_t *out_idx, float *out_val) {
    *out_idx = heap_idx[0];
    *out_val = heap_val[0];
    int64_t n = --(*size);
    if (n == 0) {
        return;
    }
    int64_t last_idx = heap_idx[n];
    float last_val = heap_val[n];
    int64_t i = 0;
    for (;;) {
        int64_t left = (i << 1) + 1;
        if (left >= n) {
            break;
        }
        int64_t right = left + 1;
        int64_t best = (right < n && heap_val[right] < heap_val[left]) ? right : left;
        if (last_val <= heap_val[best]) {
            break;
        }
        heap_idx[i] = heap_idx[best];
        heap_val[i] = heap_val[best];
        i = best;
    }
    heap_idx[i] = last_idx;
    heap_val[i] = last_val;
}

int terrain_fill_dem_v1(int64_t rows, int64_t cols, const float *dem, float *filled) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    int64_t total = rows * cols;
    memcpy(filled, dem, (size_t)total * sizeof(float));

    uint8_t *visited = calloc((size_t)total, sizeof(uint8_t));
    int64_t *queue = malloc((size_t)total * sizeof(int64_t));
    int64_t *heap_idx = malloc((size_t)total * sizeof(int64_t));
    float *heap_val = malloc((size_t)total * sizeof(float));
    if (!visited || !queue || !heap_idx || !heap_val) {
        free(visited);
        free(queue);
        free(heap_idx);
        free(heap_val);
        return -1;
    }

    /* 1. Flood-fill exterior NoData (NaN) from the grid perimeter (4-connected). */
    int64_t q_head = 0;
    int64_t q_tail = 0;
    for (int64_t r = 0; r < rows; r++) {
        int64_t row_off = r * cols;
        if (r == 0 || r == rows - 1) {
            for (int64_t c = 0; c < cols; c++) {
                int64_t idx = row_off + c;
                if (isnan(dem[idx]) && !visited[idx]) {
                    visited[idx] = 2;
                    queue[q_tail++] = idx;
                }
            }
        } else {
            int64_t left = row_off;
            if (isnan(dem[left]) && !visited[left]) {
                visited[left] = 2;
                queue[q_tail++] = left;
            }
            int64_t right = row_off + cols - 1;
            if (isnan(dem[right]) && !visited[right]) {
                visited[right] = 2;
                queue[q_tail++] = right;
            }
        }
    }

    static const int dr4[4] = {-1, 1, 0, 0};
    static const int dc4[4] = {0, 0, -1, 1};
    while (q_head < q_tail) {
        int64_t idx = queue[q_head++];
        int64_t r = idx / cols;
        int64_t c = idx % cols;
        for (int k = 0; k < 4; k++) {
            int64_t nr = r + dr4[k];
            int64_t nc = c + dc4[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            int64_t nidx = nr * cols + nc;
            if (!visited[nidx] && isnan(dem[nidx])) {
                visited[nidx] = 2;
                queue[q_tail++] = nidx;
            }
        }
    }

    /* 2. Seed valid boundary cells and valid cells adjacent to exterior NoData. */
    static const int dr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    int64_t heap_size = 0;
    for (int64_t r = 0; r < rows; r++) {
        int64_t row_off = r * cols;
        for (int64_t c = 0; c < cols; c++) {
            int64_t idx = row_off + c;
            if (isnan(dem[idx])) {
                if (!visited[idx]) {
                    visited[idx] = 1; /* Skip interior NoData during flood; keep exterior NoData as 2. */
                }
                continue;
            }
            int is_border = (r == 0 || r == rows - 1 || c == 0 || c == cols - 1);
            if (!is_border) {
                for (int k = 0; k < 8; k++) {
                    int64_t nidx = (r + dr8[k]) * cols + (c + dc8[k]);
                    if (visited[nidx] == 2) {
                        is_border = 1;
                        break;
                    }
                }
            }
            if (is_border) {
                visited[idx] = 1;
                heap_push(heap_idx, heap_val, &heap_size, idx, dem[idx]);
            }
        }
    }

    /* 3. Priority-Flood with FIFO pit queue. */
    q_head = 0;
    q_tail = 0;
    while (q_head < q_tail || heap_size > 0) {
        int64_t idx;
        float spill;
        if (q_head < q_tail) {
            idx = queue[q_head++];
            spill = filled[idx];
        } else {
            heap_pop(heap_idx, heap_val, &heap_size, &idx, &spill);
        }
        int64_t r = idx / cols;
        int64_t c = idx % cols;
        for (int k = 0; k < 8; k++) {
            int64_t nr = r + dr8[k];
            int64_t nc = c + dc8[k];
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            int64_t nidx = nr * cols + nc;
            if (visited[nidx]) {
                continue;
            }
            visited[nidx] = 1;
            float z = dem[nidx];
            if (z < spill) {
                filled[nidx] = spill;
                queue[q_tail++] = nidx;
            } else {
                filled[nidx] = z;
                heap_push(heap_idx, heap_val, &heap_size, nidx, z);
            }
        }
    }

    free(visited);
    free(queue);
    free(heap_idx);
    free(heap_val);
    return 0;
}

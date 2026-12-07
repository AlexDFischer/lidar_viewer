#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    float xyz[3];
    uint16_t intensity;
    uint8_t classification;
    uint8_t padding;
} Vertex;

_Static_assert(sizeof(Vertex) == 16 && offsetof(Vertex, classification) == 14,
               "Vertex must match the viewer's packed point cache");

/* Mirror PickQuery in point_scan.py. Bump the function suffix for ABI changes. */
typedef struct {
    float matrix[16];
    float half_width, half_height;
    double radius_sq, ground_x, ground_y, ground_radius_sq;
    double eye_x, eye_y, eye_z;
    int ground_clip;
    uint8_t hidden[256];
} PickQuery;

static inline float project(const float *xyz, const float *matrix, int col)
{
    return ((xyz[0] * matrix[col] + xyz[1] * matrix[4 + col])
            + xyz[2] * matrix[8 + col]) + matrix[12 + col];
}

/* Return the first vertex with the best rank, or count if no vertex qualifies. */
size_t terrain_scan_center_v1(const Vertex *points, size_t count, const PickQuery *query,
                              double rank[2])
{
    size_t best = count;
    rank[0] = INFINITY;
    rank[1] = INFINITY;
    for (size_t i = 0; i < count; ++i) {
        const Vertex *vertex = &points[i];
        if (query->hidden[vertex->classification])
            continue;
        const float *xyz = vertex->xyz;
        float w = project(xyz, query->matrix, 3);
        if (!(w > 0))
            continue;
        float px = (project(xyz, query->matrix, 0) / w + 1.f) * query->half_width;
        if (!(px >= 0 && px <= query->half_width * 2.f))
            continue;
        float py = (1.f - project(xyz, query->matrix, 1) / w) * query->half_height;
        if (!(py >= 0 && py <= query->half_height * 2.f))
            continue;

        float screen_x = px - query->half_width;
        float screen_y = py - query->half_height;
        float distance = screen_x * screen_x + screen_y * screen_y;
        if (!(distance <= query->radius_sq))
            continue;

        if (query->ground_clip) {
            double dx = xyz[0] - query->ground_x;
            double dy = xyz[1] - query->ground_y;
            if (!(dx * dx + dy * dy <= query->ground_radius_sq))
                continue;
        }

        float depth = project(xyz, query->matrix, 2) / w;
        if (!(depth >= -1.f && depth <= 1.f))
            continue;
        double dx = xyz[0] - query->eye_x;
        double dy = xyz[1] - query->eye_y;
        double dz = xyz[2] - query->eye_z;
        double eye_distance = (dx * dx + dy * dy) + dz * dz;
        if (isfinite(eye_distance) &&
            (eye_distance < rank[0] || (eye_distance == rank[0] && distance < rank[1]))) {
            best = i;
            rank[0] = eye_distance;
            rank[1] = distance;
        }
    }
    return best;
}

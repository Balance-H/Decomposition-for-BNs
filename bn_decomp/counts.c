/* Optional binary count kernel. Each worker owns disjoint output ranges.
 * A width w family contributes 2^w counts in C order, child bit last.
 * No per-row index buffer or integer-width conversion is needed.
 */
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int count_families(size_t n, size_t nf, const uint8_t *width,
                          const uint8_t *const *cols, uint64_t *out) {
    for (size_t f = 0; f < nf; ++f) {
        const unsigned w = width[f];
        if (w == 0 || w > 30) return 1;
        const uint8_t *x = cols[0];
        /* Keep common cases straight-line. Bound all accesses even if a
           caller violates the validated binary-column precondition. */
        const unsigned mask = (1u << w) - 1;
        if (w == 1) {
            uint64_t ones = 0;
            for (size_t i = 0; i < n; ++i) ones += x[i] & 1u;
            out[0] = n - ones;
            out[1] = ones;
        } else if (w == 2) {
            for (size_t i = 0; i < n; ++i)
                out[((x[i] << 1) | cols[1][i]) & 3u]++;
        } else if (w == 3) {
            for (size_t i = 0; i < n; ++i)
                out[((x[i] << 2) | (cols[1][i] << 1) | cols[2][i]) & 7u]++;
        } else if (w == 4) {
            for (size_t i = 0; i < n; ++i)
                out[((x[i] << 3) | (cols[1][i] << 2) | (cols[2][i] << 1) | cols[3][i]) & 15u]++;
        } else {
            for (size_t i = 0; i < n; ++i) {
                unsigned key = x[i];
                for (unsigned j = 1; j < w; ++j)
                    key = (key << 1) | cols[j][i];
                out[key & mask]++;
            }
        }
        cols += w;
        out += (size_t)1 << w;
    }
    return 0;
}

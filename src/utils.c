/*
* @brief Utilities: thread control and colour conversion for display
* @author Ayushman Kumar
*/
#ifdef _OPENMP
#include <omp.h>
#endif
#include "fsrcnn_internal.h"

static int g_threads = 0; /* 0 = all cores */

FSRCNN_API int fsrcnn_num_procs(void) {
#ifdef _OPENMP
    return omp_get_num_procs();
#else
    return 1;
#endif
}

FSRCNN_API void fsrcnn_set_threads(int n) {
    g_threads = n > 0 ? n : 0;
}

FSRCNN_API int fsrcnn_get_threads(void) {
    return g_threads > 0 ? g_threads : fsrcnn_num_procs();
}

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

FSRCNN_API void fsrcnn_i420_to_rgb(const uint8_t *y, int y_stride, const uint8_t *u, const uint8_t *v,
                                   int c_stride, int width, int height, uint8_t *rgb, int rgb_stride) {
    int row;
    #pragma omp parallel for schedule(static) num_threads(fsrcnn_get_threads())
    for (row = 0; row < height; row++) {
        const uint8_t *yr = y + (size_t)row * y_stride;
        const uint8_t *ur = u + (size_t)(row / 2) * c_stride;
        const uint8_t *vr = v + (size_t)(row / 2) * c_stride;
        uint8_t *out = rgb + (size_t)row * rgb_stride;
        for (int x = 0; x < width; x++) {
            /* 16.16 fixed point: 1.164, 1.596, 0.392, 0.813, 2.017 */
            const int c = ((int)yr[x] - 16) * 76284;
            const int d = (int)ur[x / 2] - 128, e = (int)vr[x / 2] - 128;
            out[3 * x + 0] = clamp_u8((c + 104595 * e + 32768) >> 16);
            out[3 * x + 1] = clamp_u8((c - 25690 * d - 53280 * e + 32768) >> 16);
            out[3 * x + 2] = clamp_u8((c + 132186 * d + 32768) >> 16);
        }
    }
}

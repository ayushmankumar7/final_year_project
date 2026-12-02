/*
* @brief Neural network operations: padding, convolution + PReLU, 2x deconvolution
* @author Ayushman Kumar
*
* Feature maps are stored as stacks of padded float planes. Convolutions read
* the replicated border directly, so the inner loops have no bounds checks and
* vectorise; work is split across threads by (output channel, row).
*/
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fsrcnn_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#elif defined(_MSC_VER)
#define RESTRICT __restrict
#else
#define RESTRICT
#endif

int fmap_alloc(fmap *m, int ch, int w, int h, int pad) {
    m->ch = ch; m->w = w; m->h = h; m->pad = pad;
    m->stride = w + 2 * pad;
    m->plane = (size_t)m->stride * (size_t)(h + 2 * pad);
    m->data = (float *)calloc((size_t)ch * m->plane, sizeof(float));
    return m->data != NULL;
}

void fmap_free(fmap *m) {
    free(m->data);
    m->data = NULL;
}

/* Fill the border of every plane by replicating the nearest edge pixel
 * (top, bottom, left, right and corners). */
void fmap_pad_replicate(fmap *m) {
    const int p = m->pad, w = m->w, h = m->h;
    if (p == 0) return;
    int c; /* declared outside the loop for OpenMP 2.0 (MSVC) */
    #pragma omp parallel for schedule(static) num_threads(fsrcnn_get_threads())
    for (c = 0; c < m->ch; c++) {
        for (int y = 0; y < h; y++) {
            float *row = fmap_row(m, c, y);
            for (int k = 1; k <= p; k++) {
                row[-k] = row[0];
                row[w - 1 + k] = row[w - 1];
            }
        }
        const size_t bytes = (size_t)m->stride * sizeof(float);
        float *top = fmap_row(m, c, 0) - p, *bot = fmap_row(m, c, h - 1) - p;
        for (int k = 1; k <= p; k++) {
            memcpy(top - (size_t)k * m->stride, top, bytes);
            memcpy(bot + (size_t)k * m->stride, bot, bytes);
        }
    }
}

/* Zero the outermost ring of the border (used by the deconvolution, which
 * sees a 1-pixel replicated border plus implicit zeros beyond it). */
void fmap_zero_outer_ring(fmap *m) {
    const int p = m->pad, w = m->w, h = m->h;
    if (p == 0) return;
    for (int c = 0; c < m->ch; c++) {
        float *top = fmap_row(m, c, -p) - p, *bot = fmap_row(m, c, h - 1 + p) - p;
        memset(top, 0, (size_t)m->stride * sizeof(float));
        memset(bot, 0, (size_t)m->stride * sizeof(float));
        for (int y = -p; y < h + p; y++) {
            float *row = fmap_row(m, c, y);
            row[-p] = 0.0f;
            row[w - 1 + p] = 0.0f;
        }
    }
}

/* out[o] = PReLU(bias[o] + sum_c conv(in[c], w[o][c])), "same" size, k odd.
 * Reads up to k/2 pixels into in's border, which must already be filled. */
void conv2d_prelu(const fmap *in, fmap *out, int k, const float *wts, const float *bias,
                  float prelu) {
    const int r = k / 2, w = in->w, h = in->h;
    const int in_ch = in->ch, out_ch = out->ch;

    /* One task per (output channel, row); a single flat loop instead of
     * collapse(2) so it also parallelises under MSVC's OpenMP 2.0. */
    const int ntasks = out_ch * h;
    int t;
    #pragma omp parallel for schedule(static) num_threads(fsrcnn_get_threads())
    for (t = 0; t < ntasks; t++) {
        {
            const int o = t / h, y = t % h;
            float *RESTRICT orow = fmap_row(out, o, y);
            const float b = bias[o];
            for (int x = 0; x < w; x++) orow[x] = b;

            const float *wo = wts + (size_t)o * in_ch * k * k;
            for (int c = 0; c < in_ch; c++) {
                for (int ky = 0; ky < k; ky++) {
                    const float *irow = fmap_row(in, c, y + ky - r) - r;
                    const float *wk = wo + ((size_t)c * k + ky) * k;
                    for (int kx = 0; kx < k; kx++) {
                        const float wv = wk[kx];
                        const float *RESTRICT src = irow + kx;
                        for (int x = 0; x < w; x++) orow[x] += wv * src[x];
                    }
                }
            }
            for (int x = 0; x < w; x++) {
                const float v = orow[x];
                orow[x] = v > 0.0f ? v : prelu * v;
            }
        }
    }
}

static inline uint8_t to_u8(float v01) {
    /* scale to 0..255 and round half up, clamped */
    float v = floorf(v01 * 255.0f + 0.5f);
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return (uint8_t)v;
}

/* 9x9 transposed convolution, stride 2, summed over all input channels.
 *
 * Gather form of the original scatter implementation: output pixel
 * (2a+py, 2b+px) receives kernel taps (py+2m, px+2n) from input pixel
 * (a+2-m, b+2-n), with in's border holding 1 replicated ring + 1 zero ring.
 * `in` must have pad == 2. Output is written as 8-bit (x255, rounded). */
void deconv2x_to_u8(const fmap *in, const float *wts, float bias, uint8_t *dst, int dst_stride) {
    const int w = in->w, h = in->h, ch = in->ch;

    #pragma omp parallel num_threads(fsrcnn_get_threads())
    {
        float *acc = (float *)malloc(2 * (size_t)w * sizeof(float));
        int t; /* one task per output row: (row parity py, input row a) */
        #pragma omp for schedule(static)
        for (t = 0; t < 2 * h; t++) {
            {
                const int py = t / h, a = t % h;
                if (!acc) continue;
                for (int px = 0; px < 2; px++) {
                    float *RESTRICT ac = acc + (size_t)px * w;
                    for (int b = 0; b < w; b++) ac[b] = bias;
                    const int mmax = py ? 4 : 5, nmax = px ? 4 : 5;
                    for (int c = 0; c < ch; c++) {
                        const float *wc = wts + (size_t)c * 81;
                        for (int m = 0; m < mmax; m++) {
                            const float *irow = fmap_row(in, c, a + 2 - m) + 2;
                            const float *wr = wc + (py + 2 * m) * 9 + px;
                            for (int n = 0; n < nmax; n++) {
                                const float wv = wr[2 * n];
                                const float *RESTRICT src = irow - n;
                                for (int b = 0; b < w; b++) ac[b] += wv * src[b];
                            }
                        }
                    }
                }
                uint8_t *drow = dst + (size_t)(2 * a + py) * dst_stride;
                for (int b = 0; b < w; b++) {
                    drow[2 * b] = to_u8(acc[b]);
                    drow[2 * b + 1] = to_u8(acc[w + b]);
                }
            }
        }
        free(acc);
    }
}

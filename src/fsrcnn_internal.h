#ifndef FSRCNN_INTERNAL_H
#define FSRCNN_INTERNAL_H

#include "../includes/fsrcnn.h"

/* Network shape: FSRCNN(d=56, s=12, m=4), x2 */
#define FSRCNN_D 56
#define FSRCNN_S 12

/* Generated weights (src/fsrcnn_weights.c), layout [out][in][ky][kx]. */
extern const float fsrcnn_w1[56 * 25], fsrcnn_b1[56];
extern const float fsrcnn_w2[12 * 56], fsrcnn_b2[12];
extern const float fsrcnn_w3[12 * 12 * 9], fsrcnn_b3[12];
extern const float fsrcnn_w4[12 * 12 * 9], fsrcnn_b4[12];
extern const float fsrcnn_w5[12 * 12 * 9], fsrcnn_b5[12];
extern const float fsrcnn_w6[12 * 12 * 9], fsrcnn_b6[12];
extern const float fsrcnn_w7[56 * 12], fsrcnn_b7[56];
extern const float fsrcnn_w8[56 * 81];

/* A stack of `ch` planes, each w x h with a border of `pad` pixels. */
typedef struct {
    float *data;
    int ch, w, h, pad;
    int stride;      /* w + 2*pad */
    size_t plane;    /* stride * (h + 2*pad) */
} fmap;

/* ops.c */
int  fmap_alloc(fmap *m, int ch, int w, int h, int pad);
void fmap_free(fmap *m);
static inline float *fmap_row(const fmap *m, int c, int y) {
    /* pointer to pixel (0, y) of channel c; y and x may go into the border */
    return m->data + (size_t)c * m->plane + (size_t)(y + m->pad) * m->stride + m->pad;
}
void fmap_pad_replicate(fmap *m);
void fmap_zero_outer_ring(fmap *m);
void conv2d_prelu(const fmap *in, fmap *out, int k, const float *w, const float *b, float prelu);
void deconv2x_to_u8(const fmap *in, const float *w, float bias, uint8_t *dst, int dst_stride);

#endif

/*
* @brief FSRCNN x2 network (d=56, s=12, m=4)
* @author Ayushman Kumar
*
*   conv 5x5  1->56  PReLU   feature extraction
*   conv 1x1 56->12  PReLU   shrinking
*   conv 3x3 12->12  PReLU   x4 mapping
*   conv 1x1 12->56  PReLU   expanding
*   deconv 9x9 56->1 stride 2
*/
#include <stdlib.h>
#include "fsrcnn_internal.h"

/* PReLU coefficients (one per layer) and the deconvolution bias. */
static const float PRELU[7] = {-0.8986f, 0.3236f, 0.2288f, 0.2476f, 0.3495f, 0.7806f, 0.0087f};
static const float BIAS8 = -0.0326264f;

struct fsrcnn_ctx {
    int w, h;
    fmap in;    /* 1 ch,  pad 2 (5x5 conv)                                  */
    fmap s[2];  /* 12 ch, pad 1 (3x3 ping-pong)                             */
    fmap e56;   /* 56 ch, pad 2: layer 1 output, later reused for layer 7   */
};

FSRCNN_API fsrcnn_ctx *fsrcnn_create(int width, int height) {
    if (width <= 0 || height <= 0) return NULL;
    fsrcnn_ctx *ctx = (fsrcnn_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->w = width;
    ctx->h = height;
    if (!fmap_alloc(&ctx->in, 1, width, height, 2) ||
        !fmap_alloc(&ctx->s[0], FSRCNN_S, width, height, 1) ||
        !fmap_alloc(&ctx->s[1], FSRCNN_S, width, height, 1) ||
        !fmap_alloc(&ctx->e56, FSRCNN_D, width, height, 2)) {
        fsrcnn_destroy(ctx);
        return NULL;
    }
    return ctx;
}

FSRCNN_API void fsrcnn_destroy(fsrcnn_ctx *ctx) {
    if (!ctx) return;
    fmap_free(&ctx->in);
    fmap_free(&ctx->s[0]);
    fmap_free(&ctx->s[1]);
    fmap_free(&ctx->e56);
    free(ctx);
}

FSRCNN_API void fsrcnn_upscale_plane(fsrcnn_ctx *ctx, const uint8_t *src, int src_stride,
                                     uint8_t *dst, int dst_stride) {
    const int w = ctx->w, h = ctx->h;

    for (int y = 0; y < h; y++) {
        float *row = fmap_row(&ctx->in, 0, y);
        const uint8_t *s = src + (size_t)y * src_stride;
        for (int x = 0; x < w; x++) row[x] = s[x] / 255.0f;
    }
    fmap_pad_replicate(&ctx->in);

    /* The 56-channel buffer is the biggest allocation; layers 1 and 7 share it. */
    conv2d_prelu(&ctx->in, &ctx->e56, 5, fsrcnn_w1, fsrcnn_b1, PRELU[0]);   /* extract */
    conv2d_prelu(&ctx->e56, &ctx->s[0], 1, fsrcnn_w2, fsrcnn_b2, PRELU[1]); /* shrink  */
    fmap_pad_replicate(&ctx->s[0]);

    const float *mw[4] = {fsrcnn_w3, fsrcnn_w4, fsrcnn_w5, fsrcnn_w6};
    const float *mb[4] = {fsrcnn_b3, fsrcnn_b4, fsrcnn_b5, fsrcnn_b6};
    int cur = 0;
    for (int i = 0; i < 4; i++) {                                           /* map x4  */
        conv2d_prelu(&ctx->s[cur], &ctx->s[cur ^ 1], 3, mw[i], mb[i], PRELU[2 + i]);
        cur ^= 1;
        fmap_pad_replicate(&ctx->s[cur]);
    }

    conv2d_prelu(&ctx->s[cur], &ctx->e56, 1, fsrcnn_w7, fsrcnn_b7, PRELU[6]); /* expand */
    fmap_pad_replicate(&ctx->e56);
    fmap_zero_outer_ring(&ctx->e56);

    deconv2x_to_u8(&ctx->e56, fsrcnn_w8, BIAS8, dst, dst_stride);            /* upscale */
}

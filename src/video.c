/*
* @brief Raw YUV420 (I420) file upscaling
* @author Ayushman Kumar
*/
#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>
#include "fsrcnn_internal.h"

static long long file_size(const char *path) {
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path, &st) != 0) return -1;
#else
    struct stat st;
    if (stat(path, &st) != 0) return -1;
#endif
    return (long long)st.st_size;
}

/* 2x nearest-neighbour upscale of a chroma plane. */
static void upscale_chroma(const uint8_t *src, int w, int h, uint8_t *dst) {
    const int dw = 2 * w;
    for (int y = 0; y < h; y++) {
        const uint8_t *s = src + (size_t)y * w;
        uint8_t *d0 = dst + (size_t)(2 * y) * dw, *d1 = d0 + dw;
        for (int x = 0; x < w; x++) {
            d0[2 * x] = d0[2 * x + 1] = s[x];
        }
        memcpy(d1, d0, (size_t)dw);
    }
}

FSRCNN_API const char *fsrcnn_strerror(int code) {
    switch (code) {
    case FSRCNN_OK: return "ok";
    case FSRCNN_ERR_ARGS: return "invalid arguments (width and height must be positive and even)";
    case FSRCNN_ERR_OPEN_IN: return "cannot open input file";
    case FSRCNN_ERR_OPEN_OUT: return "cannot open output file";
    case FSRCNN_ERR_NOMEM: return "out of memory";
    case FSRCNN_ERR_WRITE: return "error writing output file";
    default: return "unknown error";
    }
}

FSRCNN_API int fsrcnn_upscale_yuv420_file(const char *in_path, const char *out_path,
                                          int width, int height, int max_frames, int verbose) {
    if (!in_path || !out_path || width <= 0 || height <= 0 || (width & 1) || (height & 1))
        return FSRCNN_ERR_ARGS;

    const size_t ysz = (size_t)width * height, csz = ysz / 4, fsz = ysz + 2 * csz;
    const int ow = 2 * width, oh = 2 * height;
    const size_t oysz = (size_t)ow * oh, ocsz = oysz / 4;

    long long total = -1, bytes = file_size(in_path);
    if (bytes >= 0) {
        total = bytes / (long long)fsz;
        if (verbose && bytes % (long long)fsz)
            fprintf(stderr, "warning: file size is not a multiple of a %dx%d YUV420 frame "
                            "(%zu bytes); check the resolution. Trailing bytes are ignored.\n",
                    width, height, fsz);
    }
    if (max_frames > 0 && (total < 0 || total > max_frames)) total = max_frames;

    FILE *in = fopen(in_path, "rb");
    if (!in) return FSRCNN_ERR_OPEN_IN;
    FILE *out = fopen(out_path, "wb");
    if (!out) { fclose(in); return FSRCNN_ERR_OPEN_OUT; }

    uint8_t *ibuf = (uint8_t *)malloc(fsz);
    uint8_t *obuf = (uint8_t *)malloc(oysz + 2 * ocsz);
    fsrcnn_ctx *ctx = fsrcnn_create(width, height);
    int result = 0;
    if (!ibuf || !obuf || !ctx) { result = FSRCNN_ERR_NOMEM; goto done; }

    if (verbose)
        fprintf(stderr, "%dx%d -> %dx%d, %lld frame(s)\n", width, height, ow, oh, total);

    for (int f = 0; max_frames <= 0 || f < max_frames; f++) {
        if (fread(ibuf, 1, fsz, in) != fsz) break;
        fsrcnn_upscale_plane(ctx, ibuf, width, obuf, ow);
        upscale_chroma(ibuf + ysz, width / 2, height / 2, obuf + oysz);
        upscale_chroma(ibuf + ysz + csz, width / 2, height / 2, obuf + oysz + ocsz);
        if (fwrite(obuf, 1, oysz + 2 * ocsz, out) != oysz + 2 * ocsz) {
            result = FSRCNN_ERR_WRITE;
            goto done;
        }
        result = f + 1;
        if (verbose) fprintf(stderr, "\rframe %d/%lld", f + 1, total);
    }
    if (verbose) fprintf(stderr, "\n");

done:
    fsrcnn_destroy(ctx);
    free(ibuf);
    free(obuf);
    fclose(in);
    if (fclose(out) != 0 && result >= 0) result = FSRCNN_ERR_WRITE;
    return result;
}

FSRCNN_API int run(const char *in_path, const char *out_path) {
    return fsrcnn_upscale_yuv420_file(in_path, out_path, 176, 144, 0, 1);
}

/*
 * FSRCNN x2 video super-resolution - public API.
 * @author Ayushman Kumar
 */
#ifndef FSRCNN_H
#define FSRCNN_H

#include <stdint.h>

#if defined(_WIN32) && defined(FSRCNN_BUILD_DLL)
#define FSRCNN_API __declspec(dllexport)
#elif defined(_WIN32) && defined(FSRCNN_USE_DLL)
#define FSRCNN_API __declspec(dllimport)
#elif defined(__GNUC__)
#define FSRCNN_API __attribute__((visibility("default")))
#else
#define FSRCNN_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FSRCNN_SCALE 2 /* the bundled weights are trained for 2x */

typedef struct fsrcnn_ctx fsrcnn_ctx;

/* Error codes returned by the file API. */
enum {
    FSRCNN_OK = 0,
    FSRCNN_ERR_ARGS = -1,   /* invalid width/height/paths */
    FSRCNN_ERR_OPEN_IN = -2,
    FSRCNN_ERR_OPEN_OUT = -3,
    FSRCNN_ERR_NOMEM = -4,
    FSRCNN_ERR_WRITE = -5
};

/* Allocate working buffers for frames of width x height (input size).
 * Returns NULL on invalid size or out of memory. */
FSRCNN_API fsrcnn_ctx *fsrcnn_create(int width, int height);
FSRCNN_API void fsrcnn_destroy(fsrcnn_ctx *ctx);

/* Upscale one 8-bit luma plane by 2x with the network.
 * src: width x height, dst: (2*width) x (2*height). Strides are in bytes. */
FSRCNN_API void fsrcnn_upscale_plane(fsrcnn_ctx *ctx, const uint8_t *src, int src_stride,
                                     uint8_t *dst, int dst_stride);

/* Upscale a raw planar YUV420 (I420) file. Y goes through FSRCNN,
 * U and V are upscaled by pixel replication.
 * max_frames <= 0 processes the whole file. verbose != 0 prints progress
 * to stderr. Returns the number of frames written, or a negative error code. */
FSRCNN_API int fsrcnn_upscale_yuv420_file(const char *in_path, const char *out_path,
                                          int width, int height, int max_frames, int verbose);

/* Human-readable message for an error code. */
FSRCNN_API const char *fsrcnn_strerror(int code);

/* Number of worker threads used by all calls (any calling thread).
 * n <= 0 restores the default: all processor cores. */
FSRCNN_API void fsrcnn_set_threads(int n);
FSRCNN_API int fsrcnn_get_threads(void);
FSRCNN_API int fsrcnn_num_procs(void);

/* BT.601 limited-range I420 -> packed RGB24 (for display). Chroma planes are
 * (width+1)/2 x (height+1)/2. Strides are in bytes. */
FSRCNN_API void fsrcnn_i420_to_rgb(const uint8_t *y, int y_stride, const uint8_t *u, const uint8_t *v,
                                   int c_stride, int width, int height, uint8_t *rgb, int rgb_stride);

/* Legacy entry point from the 2022 version: QCIF (176x144) -> CIF, all frames. */
FSRCNN_API int run(const char *in_path, const char *out_path);

#ifdef __cplusplus
}
#endif

#endif

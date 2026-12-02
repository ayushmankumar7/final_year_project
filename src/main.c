/*
* @brief Command line front end
* @author Ayushman Kumar
*/
#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "fsrcnn_internal.h"

static void usage(const char *prog) {
    fprintf(stderr,
        "FSRCNN x2 video super-resolution (raw YUV420 / I420)\n\n"
        "usage: %s [options] input.yuv output.yuv\n\n"
        "options:\n"
        "  -s, --size WxH     input frame size (default 176x144, QCIF -> CIF)\n"
        "  -n, --frames N     convert at most N frames (default: whole file)\n"
        "  -t, --threads N    number of worker threads (default: all cores)\n"
        "  -q, --quiet        no progress output\n"
        "  -h, --help         show this help\n", prog);
}

static double now_seconds(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(int argc, char *argv[]) {
    int width = 176, height = 144, frames = 0, threads = 0, verbose = 1;
    const char *paths[2] = {NULL, NULL};
    int npaths = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const int has_val = i + 1 < argc;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(argv[0]); return 0; }
        else if ((!strcmp(a, "-s") || !strcmp(a, "--size")) && has_val) {
            if (sscanf(argv[++i], "%dx%d", &width, &height) != 2) {
                fprintf(stderr, "error: --size expects WxH, e.g. 176x144\n");
                return 2;
            }
        }
        else if ((!strcmp(a, "-n") || !strcmp(a, "--frames")) && has_val) frames = atoi(argv[++i]);
        else if ((!strcmp(a, "-t") || !strcmp(a, "--threads")) && has_val) threads = atoi(argv[++i]);
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) verbose = 0;
        else if (a[0] == '-' && a[1] != '\0') {
            fprintf(stderr, "error: unknown or incomplete option '%s'\n\n", a);
            usage(argv[0]);
            return 2;
        }
        else if (npaths < 2) paths[npaths++] = a;
        else { fprintf(stderr, "error: too many arguments\n\n"); usage(argv[0]); return 2; }
    }
    if (npaths != 2) { usage(argv[0]); return 2; }

    fsrcnn_set_threads(threads);

    const double t0 = now_seconds();
    const int n = fsrcnn_upscale_yuv420_file(paths[0], paths[1], width, height, frames, verbose);
    const double dt = now_seconds() - t0;

    if (n < 0) {
        if (n == FSRCNN_ERR_OPEN_IN || n == FSRCNN_ERR_OPEN_OUT)
            fprintf(stderr, "error: %s: %s\n", fsrcnn_strerror(n),
                    n == FSRCNN_ERR_OPEN_IN ? paths[0] : paths[1]);
        else
            fprintf(stderr, "error: %s\n", fsrcnn_strerror(n));
        return 1;
    }
    if (n == 0) {
        fprintf(stderr, "error: no complete %dx%d frame in %s\n", width, height, paths[0]);
        return 1;
    }
    if (verbose)
        fprintf(stderr, "done: %d frame(s) in %.2f s (%.1f fps) -> %s\n",
                n, dt, dt > 0 ? n / dt : 0.0, paths[1]);
    return 0;
}

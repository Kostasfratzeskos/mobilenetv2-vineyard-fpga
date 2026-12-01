/* bench.c - the C model as a benchmark: time it, and run it over many inputs.
 *
 * The edge-device comparison (DD-036) runs this on the Raspberry Pi 4: the
 * integer pipeline the accelerator computes, as plain C on a CPU. main.c
 * checks one golden set layer by layer and dumps every layer; this program
 * calls run_inference with dump_dir NULL, so only the arithmetic is timed.
 *
 *   bench run  <export_dir> <inputs.q8> <out.csv> [first [count]]
 *       every input once (or inputs first .. first+count-1). One CSV row
 *       each: index, the int16 logits, the argmax, milliseconds.
 *   bench time <export_dir> <inputs.q8> <out.csv> <index> <warmup> <repeat> [seconds]
 *       input <index> only: <warmup> untimed runs, then <repeat> timed ones,
 *       and more until at least <seconds> have passed (for a power reading).
 *       One CSV row per timed run.
 *
 * inputs.q8 holds int8 tensors back to back, NHWC, h*w*c bytes each, already
 * in the network's input scale; the shape comes from the model's first layer.
 * software/edge/bench_cmodel.py writes it and reads the CSVs.
 *
 * Built by `make bench`. The Makefile passes its CFLAGS in as BENCH_CFLAGS,
 * so every run states how it was compiled.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#if defined(_WIN32)
  #include <windows.h>
#endif

#include "mobilenet.h"

#ifndef BENCH_CFLAGS
#define BENCH_CFLAGS "unknown"
#endif
#ifndef __VERSION__
#define __VERSION__ "unknown"
#endif

/* a monotonic clock in milliseconds */
static double now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

static int usage(void) {
    fprintf(stderr,
        "usage: bench run  <export_dir> <inputs.q8> <out.csv> [first [count]]\n"
        "       bench time <export_dir> <inputs.q8> <out.csv> <index> <warmup> <repeat> [seconds]\n");
    return 2;
}

/* read input `index` (isz bytes) into buf; 0 on success */
static int read_input(FILE *f, long index, int8_t *buf, size_t isz) {
    if (fseek(f, index * (long)isz, SEEK_SET) != 0) return 1;
    return fread(buf, 1, isz, f) == isz ? 0 : 1;
}

static void write_logits(FILE *fo, const int16_t *logits) {
    for (int k = 0; k < NUM_CLASSES; k++) fprintf(fo, ",%d", logits[k]);
}

int main(int argc, char **argv) {
    if (argc < 5) return usage();
    const char *mode = argv[1], *export_dir = argv[2];
    const char *inputs = argv[3], *out_csv = argv[4];
    int is_run = !strcmp(mode, "run"), is_time = !strcmp(mode, "time");
    if (!is_run && !is_time) return usage();
    if (is_time && argc < 8) return usage();

    model m;
    if (load_model(export_dir, &m) != 0) {
        fprintf(stderr, "load_model(%s) failed\n", export_dir);
        return 1;
    }
    const layer_config *first_layer = &m.layers[0];
    const size_t isz = (size_t)first_layer->in_h * first_layer->in_w * first_layer->in_c;

    FILE *fi = fopen(inputs, "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", inputs); free_model(&m); return 1; }
    fseek(fi, 0, SEEK_END);
    long fsize = ftell(fi);
    if (fsize <= 0 || fsize % (long)isz != 0) {
        fprintf(stderr, "%s: %ld bytes is not a whole number of %zu-byte inputs\n",
                inputs, fsize, isz);
        fclose(fi); free_model(&m); return 1;
    }
    const long n_inputs = fsize / (long)isz;

    FILE *fo = fopen(out_csv, "w");
    if (!fo) { fprintf(stderr, "cannot write %s\n", out_csv); fclose(fi); free_model(&m); return 1; }

    printf("compiler: %s\n", __VERSION__);
    printf("cflags: %s\n", BENCH_CFLAGS);
    printf("layers: %d\n", m.num_layers);
    printf("input: %dx%dx%d (%zu bytes)\n",
           first_layer->in_h, first_layer->in_w, first_layer->in_c, isz);
    printf("inputs: %ld\n", n_inputs);
    fflush(stdout);

    int8_t *buf = malloc(isz);
    tensor_i8 in = { buf, first_layer->in_h, first_layer->in_w, first_layer->in_c };
    int16_t logits[NUM_CLASSES] = {0};
    int rc = 0;

    if (is_run) {
        long first = (argc > 5) ? atol(argv[5]) : 0;
        long count = (argc > 6) ? atol(argv[6]) : n_inputs - first;
        if (first < 0 || count < 0 || first + count > n_inputs) {
            fprintf(stderr, "inputs %ld..%ld out of range (%ld inputs)\n",
                    first, first + count - 1, n_inputs);
            rc = 1;
        } else {
            fprintf(fo, "index");
            for (int k = 0; k < NUM_CLASSES; k++) fprintf(fo, ",l%d", k);
            fprintf(fo, ",argmax,ms\n");
            for (long i = first; i < first + count && rc == 0; i++) {
                if (read_input(fi, i, buf, isz)) { fprintf(stderr, "read of input %ld failed\n", i); rc = 1; break; }
                double t0 = now_ms();
                run_inference(&m, &in, logits, NULL);
                double t1 = now_ms();
                fprintf(fo, "%ld", i);
                write_logits(fo, logits);
                fprintf(fo, ",%d,%.4f\n", argmax_i16(logits, NUM_CLASSES), t1 - t0);
            }
            printf("ran inputs %ld..%ld\n", first, first + count - 1);
        }
    } else {
        long index = atol(argv[5]);
        int warmup = atoi(argv[6]);
        long repeat = atol(argv[7]);
        double seconds = (argc > 8) ? atof(argv[8]) : 0.0;
        if (index < 0 || index >= n_inputs || read_input(fi, index, buf, isz)) {
            fprintf(stderr, "cannot read input %ld (%ld inputs)\n", index, n_inputs);
            rc = 1;
        } else {
            for (int w = 0; w < warmup; w++) run_inference(&m, &in, logits, NULL);
            fprintf(fo, "run,ms\n");
            double start = now_ms();
            long r = 0;
            while (r < repeat || now_ms() - start < seconds * 1000.0) {
                double t0 = now_ms();
                run_inference(&m, &in, logits, NULL);
                double t1 = now_ms();
                fprintf(fo, "%ld,%.4f\n", r, t1 - t0);
                r++;
            }
            double total = now_ms() - start;
            printf("timed runs: %ld in %.1f ms\n", r, total);
            printf("logits:");
            for (int k = 0; k < NUM_CLASSES; k++) printf(" %d", logits[k]);
            printf("\nargmax: %d\n", argmax_i16(logits, NUM_CLASSES));
        }
    }

    free(buf);
    fclose(fo);
    fclose(fi);
    free_model(&m);
    return rc;
}

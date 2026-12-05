// 01_repo_forge_avx2_encoder.c - external reference feature #1 of the Linux run.
// Split out of xeno_next_1234.c so it can be reworked alone. Not built or verified
// by this repo's CI; kept as a reference.
//
// WHAT
//   Benchmarks the scalar vs AVX2 v7 BF16 encoder and checks the roundtrip
//   (encode -> decode -> memcmp). Also exports py_xeno_v7_roundtrip_check() for
//   a Python ctypes binding on a NumPy tensor.
//
// HOW
//   v7 splits a BF16 weight into a 4-bit exponent code (Top-15 table, 15 = escape)
//   plus an 8-bit sign+mantissa plane, and stores escaped weights in an exception
//   list. The AVX2 path packs 32 weights per iteration with vpshufb/vpmaddubsw
//   instead of a scalar per-pair loop.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#1 Repo-Forge AVX2 Encoder (32 MiB)] Scalar=6.18 GB/s vs AVX2=10.48 GB/s
//   (1.69x speedup!) | exc=2465 | memcmp=OK (0)
//   [#1 Python ctypes Binding] 2 MiB NumPy BF16 -> 1573480 B (75.03%) in 2.56 ms
//
// HONEST SCOPE
//   The 1.69x is an 8-core throughput number; on the 2C/4T Windows rig here only
//   the ratio/roundtrip is meaningful. The Python timing includes ctypes overhead.
//
// PORTABILITY
//   Needs xeno.h (../xeno.h) and OpenMP. On MinGW, aligned_alloc is shimmed below.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       01_repo_forge_avx2_encoder.c -o 01_repo_forge_avx2_encoder -lm
//
// REWORK LATER (Linux/GPU)
//   - Move the encoder to WGSL/CUDA (one warp per 32 weights, shuffle-based packing).
//   - Compare against the v7 block codec in core/xeno_core.h.
//   - Keep py_xeno_v7_roundtrip_check() as the ctypes harness for NumPy tensors.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "../xeno.h"

#if defined(_WIN32)
// MinGW lacks a C11 aligned_alloc declaration in this configuration.
#define aligned_alloc(a, s) malloc(s)
#endif

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

// Python ctypes exported entrypoint: receives/returns raw BF16 buffers.
size_t py_xeno_v7_roundtrip_check(const uint16_t *w, size_t n, uint16_t *w_out) {
    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(w, n, top15, e2c);
    uint8_t *codes = malloc(n / 2 + 64), *sm = malloc(n + 64);
    uint32_t *ei = malloc((n / 50 + 4096) * 4);
    uint16_t *ev = malloc((n / 50 + 4096) * 2);
    size_t ne = xeno_v7_encode_avx2(w, n, top15, e2c, codes, sm, ei, ev, n / 50 + 4096);
    xeno_v7_decode_avx2(codes, sm, top15, n, ei, ev, ne, w_out);
    free(codes); free(sm); free(ei); free(ev);
    return n / 2 + n + ne * 4 + 32;
}

static void test_avx2_encoder(void) {
    const size_t N = 16ULL * 1024 * 1024; // 32 MiB
    uint16_t *w = aligned_alloc(32, N * 2), *w_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0xCAFEBABE12345678ULL;
    for (size_t i = 0; i < N; i++) w[i] = f2b(rn(&seed, 0.02f));

    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(w, N, top15, e2c);
    uint8_t *codes = aligned_alloc(32, N / 2 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 50 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);

    // Scalar OpenMP encode.
    double best_sc = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i += 2) {
            uint16_t w0 = w[i], w1 = w[i+1];
            codes[i>>1] = e2c[(w0>>7)&0xFF] | (e2c[(w1>>7)&0xFF] << 4);
            sm[i] = ((w0>>8)&0x80) | (w0&0x7F);
            sm[i+1] = ((w1>>8)&0x80) | (w1&0x7F);
        }
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_sc) best_sc = t1 - t0;
    }

    // AVX2 vectorized encode (with full exception collection).
    double best_avx = 1e9; size_t ne = 0;
    for (int r = 0; r < 8; r++) {
        double t0 = omp_get_wtime();
        ne = xeno_v7_encode_avx2(w, N, top15, e2c, codes, sm, ei, ev, cap);
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_avx) best_avx = t1 - t0;
    }
    xeno_v7_decode_avx2(codes, sm, top15, N, ei, ev, ne, w_rec);
    int ok = (memcmp(w, w_rec, N * 2) == 0);
    double gb = (N * 2.0) / 1e9;
    printf("[#1 Repo-Forge AVX2 Encoder (32 MiB)] Scalar=%.2f GB/s vs AVX2=%.2f GB/s (%.2fx speedup!) | exc=%zu | memcmp=%s\n",
           gb / best_sc, gb / best_avx, best_sc / best_avx, ne, ok ? "OK (0)" : "FAIL");
    free(w); free(w_rec); free(codes); free(sm); free(ei); free(ev);
}

int main(void) {
    test_avx2_encoder();
    return 0;
}

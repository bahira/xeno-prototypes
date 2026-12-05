// 02_ddp_gradsync.c - external reference feature #2 of the Linux run.
// Split out of xeno_next_1234.c. Not built or verified by this repo's CI.
//
// WHAT
//   Simulates a Ring-AllReduce of 32 MiB of BF16 gradients (20% exact zeros)
//   compressed with the v7 codec, and compares the transfer time against raw
//   BF16 on a 10 GbE link (1.25 GB/s).
//
// HOW
//   Encode the gradient tensor with v7 (4-bit exponent code + sign/mantissa +
//   exception list), then time encode + simulated transfer + decode.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#2 DDP-GradSync 32 MiB] Ratio=75.05% (exc=3913) | Enc=8.80 ms, Dec=7.14 ms
//   | 10GbE AllReduce: Raw=26.84 ms vs XENO=36.09 ms (0.74x!) | memcmp=OK (0)
//
// HONEST SCOPE
//   This is a LOSS on 10 GbE: the CPU encode/decode time dwarfs the saved bytes.
//   It only becomes a win on a thinner link (the summary claims ~1.24x on 1 GbE)
//   or with sparse-aware collectives / GPU overlap. Do not read it as a speedup.
//
// PORTABILITY
//   Needs xeno.h (../xeno.h) and OpenMP. MinGW shim for aligned_alloc below.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       02_ddp_gradsync.c -o 02_ddp_gradsync -lm
//
// REWORK LATER (Linux/GPU)
//   - Overlap encode with the network transfer (NCCL / GPUDirect).
//   - Top-k / sparsification on top of v7 instead of dense compression.
//   - Re-measure on a real cluster link, not a simulated bandwidth.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "../xeno.h"

#if defined(_WIN32)
#define aligned_alloc(a, s) malloc(s)
#endif

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

static void test_ddp_gradsync(void) {
    const size_t N = 16ULL * 1024 * 1024; // 32 MiB BF16 gradients
    uint16_t *grad = aligned_alloc(32, N * 2), *grad_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0x7777AAAA8888BBBBULL;
    for (size_t i = 0; i < N; i++) {
        float g = (i % 5 == 0) ? 0.0f : rn(&seed, 1e-3f); // 20% exact zeros + Gaussian grads
        grad[i] = f2b(g);
    }
    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(grad, N, top15, e2c);
    uint8_t *codes = aligned_alloc(32, N / 2 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 10 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);

    double t0 = omp_get_wtime();
    size_t ne = xeno_v7_encode_avx2(grad, N, top15, e2c, codes, sm, ei, ev, cap);
    double t_enc = omp_get_wtime() - t0;

    double t1 = omp_get_wtime();
    xeno_v7_decode_avx2(codes, sm, top15, N, ei, ev, ne, grad_rec);
    double t_dec = omp_get_wtime() - t1;

    size_t comp_bytes = N / 2 + N + ne * 4 + 32;
    // Simulated 10 Gbps Ethernet (1.25 GB/s) Ring-AllReduce transfer time.
    double raw_10g = (N * 2.0) / 1.25e9;
    double xeno_10g = t_enc + (comp_bytes / 1.25e9) + t_dec;
    printf("[#2 DDP-GradSync 32 MiB] Ratio=%.2f%% (exc=%zu) | Enc=%.2f ms, Dec=%.2f ms | 10GbE AllReduce: Raw=%.2f ms vs XENO=%.2f ms (%.2fx!) | memcmp=%s\n",
           100.0 * comp_bytes / (N * 2.0), ne, t_enc*1000.0, t_dec*1000.0,
           raw_10g*1000.0, xeno_10g*1000.0, raw_10g / xeno_10g,
           memcmp(grad, grad_rec, N * 2) == 0 ? "OK (0)" : "FAIL");
    free(grad); free(grad_rec); free(codes); free(sm); free(ei); free(ev);
}

int main(void) {
    test_ddp_gradsync();
    return 0;
}

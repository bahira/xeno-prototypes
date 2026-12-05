// 10_subbotin_8way_simd.c - external reference feature #10 of the Linux run.
// Split out of xeno_next_56710.c. Not built or verified by this repo's CI.
//
// WHAT
//   Compares a scalar 1-lane Subbotin range coder against an 8-lane interleaved
//   AVX2 version on 4M symbols from a 16-symbol distribution.
//
// HOW
//   T = 4096 (a power of two, so R/T is a shift). Eight independent states are
//   updated in one AVX2 vector; renormalization is still a per-lane while loop.
//   Decode uses a 4096-entry value->symbol table.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#10 Subbotin-8Way-SIMD (4M syms)] Ratio=38.09% | Enc: 1W=134.2 vs 8W=90.6 MiB/s
//   | Dec: 1W=46.4 vs 8W=59.6 MiB/s (1.28x) | memcmp=OK (0)
//
// HONEST SCOPE
//   Encode is SLOWER in 8-way (90.6 vs 134.2 MiB/s); only decode wins 1.28x. The
//   renormalization while-loops and the per-lane division cap the SIMD gain, which
//   is why tANS remains faster on CPU. T=4096 being a power of two is a special
//   case; a general T needs a division.
//
// PORTABILITY
//   AVX2 + OpenMP.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       10_subbotin_8way_simd.c -o 10_subbotin_8way_simd -lm
//
// REWORK LATER (Linux/GPU)
//   - Branchless renormalization (masked shifts) to remove the per-lane loops.
//   - Compare against tANS and rANS on the same distribution.
//   - GPU: one lane per thread, or warp-level range coding.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}

static void test_subbotin_8way_simd(void) {
    // 16 symbols, T = 4096 < 2^14.
    uint32_t freqs[16] = {1200,800,500,400,300,250,200,150,100,60,50,30,25,15,10,6};
    uint32_t cum[17] = {0}; for(int i=0;i<16;i++) cum[i+1]=cum[i]+freqs[i];
    uint32_t T = cum[16];

    const size_t N = 4ULL * 1024 * 1024; // 4M symbols (divisible by 8)
    uint8_t *src = malloc(N), *rec1 = malloc(N), *rec8 = malloc(N);
    uint64_t seed = 0x9999888877776666ULL;
    for (size_t i = 0; i < N; i++) {
        uint32_t r = (uint32_t)((xs64(&seed) >> 32) % T);
        uint8_t s = 0; while (cum[s+1] <= r) s++;
        src[i] = s;
    }

    // 1. Scalar 1-lane Subbotin.
    uint8_t *out1 = malloc(N * 2);
    double t1_0 = omp_get_wtime();
    uint32_t L = 0, R = 0xFFFFFFFFu; size_t p1 = 0;
    for (size_t i = 0; i < N; i++) {
        uint8_t s = src[i];
        uint32_t rp = R / T;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            out1[p1++] = (uint8_t)(L >> 24); L <<= 8; R <<= 8;
        }
    }
    for (int k = 0; k < 4; k++) { out1[p1++] = (uint8_t)(L >> 24); L <<= 8; }
    double t1_enc = omp_get_wtime() - t1_0;

    // 2. 8-lane interleaved, one byte buffer per lane.
    uint8_t *lane_buf[8]; size_t lane_pos[8] = {0};
    for (int w = 0; w < 8; w++) lane_buf[w] = malloc((N / 8) * 2);

    double t8_0 = omp_get_wtime();
    uint32_t L8[8] = {0}, R8[8]; for (int w = 0; w < 8; w++) R8[w] = 0xFFFFFFFFu;
    const __m256i v_top = _mm256_set1_epi32(1u << 24);
    const __m256i v_bot = _mm256_set1_epi32(1u << 16);
    const __m256i v_ffff = _mm256_set1_epi32(0xFFFF);
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vRp = _mm256_srli_epi32(vR, 12); // R / 4096
        __m256i vc = _mm256_setr_epi32(cum[src[i+0]], cum[src[i+1]], cum[src[i+2]], cum[src[i+3]],
                                       cum[src[i+4]], cum[src[i+5]], cum[src[i+6]], cum[src[i+7]]);
        __m256i vf = _mm256_setr_epi32(freqs[src[i+0]], freqs[src[i+1]], freqs[src[i+2]], freqs[src[i+3]],
                                       freqs[src[i+4]], freqs[src[i+5]], freqs[src[i+6]], freqs[src[i+7]]);
        vL = _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp));
        vR = _mm256_mullo_epi32(vf, vRp);
        _mm256_storeu_si256((__m256i *)L8, vL);
        _mm256_storeu_si256((__m256i *)R8, vR);
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    for (int w = 0; w < 8; w++) for (int k = 0; k < 4; k++) { lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24); L8[w] <<= 8; }
    double t8_enc = omp_get_wtime() - t8_0;
    (void)v_top; (void)v_bot; (void)v_ffff;

    // Decode 1-way.
    double td1_0 = omp_get_wtime();
    L = 0; R = 0xFFFFFFFFu; uint32_t code = 0; size_t rp1 = 0;
    for(int k=0;k<4;k++) code = (code << 8) | out1[rp1++];
    for (size_t i = 0; i < N; i++) {
        uint32_t rp = R >> 12;
        uint32_t v = (code - L) / rp; if (v >= T) v = T - 1;
        uint8_t s = 0; while (cum[s+1] <= v) s++;
        rec1[i] = s;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            code = (code << 8) | (rp1 < p1 ? out1[rp1++] : 0);
            L <<= 8; R <<= 8;
        }
    }
    double td1 = omp_get_wtime() - td1_0;

    // O(1) value->symbol table for decode.
    uint8_t *v_to_s = malloc(4096);
    for (int s = 0; s < 16; s++) for (uint32_t v = cum[s]; v < cum[s+1]; v++) v_to_s[v] = (uint8_t)s;

    double td8_0 = omp_get_wtime();
    uint32_t C8[8] = {0}; size_t rpos8[8] = {0};
    for (int w = 0; w < 8; w++) { L8[w]=0; R8[w]=0xFFFFFFFFu; for(int k=0;k<4;k++) C8[w]=(C8[w]<<8)|lane_buf[w][rpos8[w]++]; }
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vC = _mm256_loadu_si256((const __m256i *)C8);
        __m256i vRp = _mm256_srli_epi32(vR, 12);
        __m256i vDiff = _mm256_sub_epi32(vC, vL);
        uint32_t diff8[8], rp8[8];
        _mm256_storeu_si256((__m256i *)diff8, vDiff);
        _mm256_storeu_si256((__m256i *)rp8, vRp);
        uint8_t s8[8];
        for (int w = 0; w < 8; w++) {
            uint32_t v = diff8[w] / rp8[w]; if (v >= T) v = T - 1;
            s8[w] = v_to_s[v];
            rec8[i + w] = s8[w];
        }
        __m256i vc = _mm256_setr_epi32(cum[s8[0]],cum[s8[1]],cum[s8[2]],cum[s8[3]],cum[s8[4]],cum[s8[5]],cum[s8[6]],cum[s8[7]]);
        __m256i vf = _mm256_setr_epi32(freqs[s8[0]],freqs[s8[1]],freqs[s8[2]],freqs[s8[3]],freqs[s8[4]],freqs[s8[5]],freqs[s8[6]],freqs[s8[7]]);
        _mm256_storeu_si256((__m256i *)L8, _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp)));
        _mm256_storeu_si256((__m256i *)R8, _mm256_mullo_epi32(vf, vRp));
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                C8[w] = (C8[w] << 8) | (rpos8[w] < lane_pos[w] ? lane_buf[w][rpos8[w]++] : 0);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    double td8 = omp_get_wtime() - td8_0;
    size_t tot8 = 0; for(int w=0;w<8;w++) tot8 += lane_pos[w];
    printf("[#10 Subbotin-8Way-SIMD (4M syms)] Ratio=%.2f%% | Enc: 1W=%.1f vs 8W=%.1f MiB/s | Dec: 1W=%.1f vs 8W=%.1f MiB/s (%.2fx) | memcmp=%s\n",
           100.0 * tot8 / N, (N/1048576.0)/t1_enc, (N/1048576.0)/t8_enc,
           (N/1048576.0)/td1, (N/1048576.0)/td8, td1/td8,
           (memcmp(src,rec1,N)==0 && memcmp(src,rec8,N)==0) ? "OK (0)" : "FAIL");

    for(int w=0;w<8;w++) free(lane_buf[w]);
    free(src); free(rec1); free(rec8); free(out1); free(v_to_s);
}

int main(void) {
    test_subbotin_8way_simd();
    return 0;
}

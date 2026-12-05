// 09_3dgs_1m_splats.c - external reference feature #9 of the Linux run.
// Split out of xeno_next_89.c. Not built or verified by this repo's CI.
//
// WHAT
//   Packs a 1M-splat 3D Gaussian Splatting scene (14 BF16 attributes per splat:
//   position, scale, rotation, opacity, SH DC) with Top7-3bit, and decodes it
//   with AVX2 non-temporal stores.
//
// HOW
//   3-bit exponent code (Top-7 table, 7 = escape) + 8-bit sign/mantissa plane +
//   exception list. 8 codes are packed per 24-bit word. The companion WGSL
//   decoder is xeno_3dgs_webgpu.html at the external root.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#9 3DGS-1M-Splats Packer] Raw=28.00 MB -> Top7-3Bit=20.44 MB (73.00%) |
//   Enc=35.48 ms | Dec(vmovntdq)=3.62 ms (7.75 GB/s) | memcmp=OK (0)
//
// HONEST SCOPE
//   The attributes are synthetic Gaussian BF16, not a real scene: real splats
//   have structured scales/rotations and would compress differently. Decode is
//   an 8-core number.
//
// PORTABILITY
//   AVX2 + OpenMP. No POSIX. MinGW shim for aligned_alloc below.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       09_3dgs_1m_splats.c -o 09_3dgs_1m_splats -lm
//
// REWORK LATER (Linux/GPU)
//   - Load a real .ply/.splat scene and measure per-attribute entropy.
//   - Run the WebGPU unpacker (xeno_3dgs_webgpu.html) on a real GPU.
//   - Quantize rotation quaternions and SH bands separately.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#if defined(_WIN32)
#define aligned_alloc(a, s) malloc(s)
#endif

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

static void test_3dgs_packer(void) {
    const size_t SPLATS = 1000000;
    const size_t ATTRS = 14; // aligned to 32 weights
    const size_t N = (SPLATS * ATTRS + 31) & ~(size_t)31;
    uint16_t *gs = aligned_alloc(32, N * 2), *gs_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0x3D65998877665544ULL;
    for (size_t i = 0; i < N; i++) gs[i] = f2b(rn(&seed, 0.02f));

    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < 262144; i++) cnt[(gs[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k=0; k<7; k++) {
        int b=-1; for(int e=0;e<256;e++) if(e2c[e]==7&&(b<0||cnt[e]>cnt[b]))b=e;
        top7[k]=b; e2c[b]=k;
    }
    for(int i=0;i<7;i++) for(int j=i+1;j<7;j++) if(top7[j]<top7[i]){uint8_t t=top7[i];top7[i]=top7[j];top7[j]=t;}
    memset(e2c,7,256); for(int k=0;k<7;k++) e2c[top7[k]]=k;

    uint8_t *c3 = aligned_alloc(32, (N / 8) * 3 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 20 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);
    size_t ne = 0;

    double t0 = omp_get_wtime();
    for (size_t i = 0; i < N; i += 8) {
        uint32_t p24 = 0;
        for (int k = 0; k < 8; k++) {
            uint8_t c = e2c[(gs[i+k] >> 7) & 0xFF];
            p24 |= ((uint32_t)c) << (3 * k);
            sm[i+k] = ((gs[i+k] >> 8) & 0x80) | (gs[i+k] & 0x7F);
            if (c == 7 && ne < cap) { ei[ne] = (uint32_t)(i+k); ev[ne++] = gs[i+k]; }
        }
        size_t p = (i / 8) * 3;
        c3[p] = p24 & 0xFF; c3[p+1] = (p24 >> 8) & 0xFF; c3[p+2] = (p24 >> 16) & 0xFF;
    }
    double t_enc = omp_get_wtime() - t0;

    // AVX2 Top7-3bit decode.
    static const uint8_t shuf_a[32] = {0,1,0,1,0,1,1,2,1,2,1,2,2,0x80,2,0x80, 3,4,3,4,3,4,4,5,4,5,4,5,5,0x80,5,0x80};
    static const uint8_t shuf_b[32] = {6,7,6,7,6,7,7,8,7,8,7,8,8,0x80,8,0x80, 9,10,9,10,9,10,10,11,10,11,10,11,11,0x80,11,0x80};
    __m256i vsa, vsb; memcpy(&vsa, shuf_a, 32); memcpy(&vsb, shuf_b, 32);
    __m256i vmul = _mm256_setr_epi16(128,16,2,64,8,1,32,4, 128,16,2,64,8,1,32,4);
    uint8_t lut8[32]; for(int i=0;i<8;i++) lut8[i]=lut8[i+8]=lut8[i+16]=lut8[i+24]=top7[i];
    __m256i vlut; memcpy(&vlut, lut8, 32);

    double best_dec = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        double td0 = omp_get_wtime();
        #pragma omp parallel
        {
            const __m256i m7 = _mm256_set1_epi16(7), vms = _mm256_set1_epi16(0x80), vmm = _mm256_set1_epi16(0x7F);
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            size_t blks = N / 32, b0 = (tid * blks) / nt, b1 = ((tid + 1) * blks) / nt;
            for (size_t b = b0; b < b1; b++) {
                size_t i = b * 32;
                __m256i cb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(c3 + b * 12)));
                __m256i i0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsa), vmul), 7), m7);
                __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsb), vmul), 7), m7);
                __m256i e0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i0), _mm256_set1_epi16(0xFF)), 7);
                __m256i e1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i1), _mm256_set1_epi16(0xFF)), 7);
                __m256i sm32 = _mm256_load_si256((const __m256i *)(sm + i));
                __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                _mm256_stream_si256((__m256i *)(gs_rec + i),      _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, vms), 8), _mm256_or_si256(e0, _mm256_and_si256(s0, vmm))));
                _mm256_stream_si256((__m256i *)(gs_rec + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, vms), 8), _mm256_or_si256(e1, _mm256_and_si256(s1, vmm))));
            }
            _mm_sfence();
        }
        for (size_t e = 0; e < ne; e++) gs_rec[ei[e]] = ev[e];
        double td1 = omp_get_wtime();
        if (td1 - td0 < best_dec) best_dec = td1 - td0;
    }

    size_t comp_bytes = (N / 8) * 3 + N + ne * 4 + 32;
    printf("[#9 3DGS-1M-Splats Packer] Raw=%.2f MB -> Top7-3Bit=%.2f MB (%.2f%%) | Enc=%.2f ms | Dec(vmovntdq)=%.2f ms (%.2f GB/s) | memcmp=%s\n",
           (N*2.0)/1e6, comp_bytes/1e6, 100.0*comp_bytes/(N*2.0), t_enc*1000.0, best_dec*1000.0, (N*2.0)/1e9/best_dec,
           memcmp(gs, gs_rec, N*2)==0 ? "OK (0)" : "FAIL");
    free(gs); free(gs_rec); free(c3); free(sm); free(ei); free(ev);
}

int main(void) {
    test_3dgs_packer();
    return 0;
}

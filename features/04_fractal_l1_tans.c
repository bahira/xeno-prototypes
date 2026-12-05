// 04_fractal_l1_tans.c - external reference feature #4 of the Linux run.
// Split out of xeno_next_1234.c. Not built or verified by this repo's CI.
//
// WHAT
//   Compares one global 11-bit tANS model against four 8 KiB models (32 KiB total,
//   L1-resident) on a non-stationary stream that alternates between four disjoint
//   alphabets. A 2-bit per-block selector is included in the fractal size.
//
// HOW
//   5-way interleaved tANS (TLOG=11, T_L=2048, spread delta 1283). The stream is
//   built from 65-byte micro-blocks rotating across 4 regimes; each regime gets
//   its own histogram and table.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#4 Fractal-L1-tANS (4x8KiB=32KiB L1)] Global_tANS=55.96% vs
//   Fractal_4Table=31.34% | Dec=757.2 MiB/s | memcmp=OK (0)
//
// HONEST SCOPE
//   The four alphabets are disjoint by construction, which is the best case for
//   per-regime tables. The 2-bit selector is counted but the table headers are
//   not; a real format pays ~4x8 KiB of tables up front. Decode speed is an
//   8-core number.
//
// PORTABILITY
//   AVX2/BMI2 intrinsics for the bit reader (_bzhi_u64), OpenMP for timing.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       04_fractal_l1_tans.c -o 04_fractal_l1_tans -lm
//
// REWORK LATER (Linux/GPU)
//   - Dynamic per-block table selection instead of a fixed 4-way round robin.
//   - Measure real L1 residency with cache counters.
//   - GPU: one table per workgroup in shared memory, warp-parallel decode.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA 1283

typedef struct { uint32_t dec_table[T_L]; uint16_t enc_table[T_L]; uint16_t Fs[256], cum[256]; uint8_t sym_nb[256]; } TANSModel;

static void tans_fit_f(TANSModel *m, const uint8_t *data, size_t len) {
    uint64_t cnt[256]={0}; for(size_t i=0;i<len;i++) cnt[data[i]]++;
    uint32_t sum=0; int max_s=0;
    for(int s=0;s<256;s++){ if(cnt[s]){ uint32_t f=(uint32_t)((cnt[s]*T_L+len/2)/len); if(!f)f=1; m->Fs[s]=f; sum+=f; if(cnt[s]>cnt[max_s])max_s=s; } else m->Fs[s]=0; }
    while(sum>T_L){ int b=-1; for(int s=0;s<256;s++) if(m->Fs[s]>1&&(b<0||m->Fs[s]>m->Fs[b]))b=s; m->Fs[b]--; sum--; }
    while(sum<T_L){ m->Fs[max_s]++; sum++; }
    uint16_t stbl[T_L]; uint32_t pos=0;
    for(int s=0;s<256;s++) for(int k=0;k<m->Fs[s];k++){ stbl[pos]=(uint16_t)s; pos=(pos+T_DELTA)&(T_L-1); }
    uint16_t cur=0, ns[256];
    for(int s=0;s<256;s++){ m->cum[s]=cur; cur+=m->Fs[s]; ns[s]=m->Fs[s]; m->sym_nb[s]=m->Fs[s]?(uint8_t)(TLOG-(31-__builtin_clz(m->Fs[s]))):0; }
    for(int i=0;i<T_L;i++){ uint8_t s=(uint8_t)stbl[i]; uint32_t sub=ns[s]++; m->enc_table[m->cum[s]+(sub-m->Fs[s])]=(uint16_t)i; uint32_t nb=(uint32_t)(TLOG-(31-__builtin_clz(sub))); m->dec_table[i]=(((sub<<nb)-T_L)<<20)|(nb<<16)|s; }
}

static size_t tans_enc_f(const TANSModel *m, const uint8_t *src, size_t np, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
    uint32_t st[5]={T_L,T_L,T_L,T_L,T_L}; uint64_t bbuf=0; int bcnt=0; size_t rp=0;
    for(size_t i=np;i>=5;i-=5) for(int w=4;w>=0;w--){
        uint8_t s=src[i-5+w]; uint32_t x=st[w], nb=m->sym_nb[s]; if((x>>nb)<m->Fs[s])nb--;
        bbuf=(bbuf<<nb)|(x&((1u<<nb)-1)); bcnt+=nb; while(bcnt>=8){bcnt-=8; rev[rp++]=(uint8_t)((bbuf>>bcnt)&0xFF);}
        st[w]=T_L+m->enc_table[m->cum[s]+((x>>nb)-m->Fs[s])];
    }
    for(int w=4;w>=0;w--){ bbuf=(bbuf<<TLOG)|(st[w]-T_L); bcnt+=TLOG; while(bcnt>=8){bcnt-=8; rev[rp++]=(uint8_t)((bbuf>>bcnt)&0xFF);} }
    size_t sl=0; *ibp=(uint32_t)((8-bcnt)&7);
    if(bcnt>0) out[sl++]=(uint8_t)((bbuf&((1u<<bcnt)-1))<<(8-bcnt));
    for(size_t j=rp;j>0;j--) out[sl++]=rev[j-1];
    memset(out+sl, 0, 16); return sl;
}

static void tans_dec_f(const TANSModel *m, const uint8_t *stream, uint32_t ibp, uint8_t *dst, size_t np) {
    size_t bp=0; uint32_t bpos=ibp; uint64_t win; memcpy(&win, stream, 8);
    uint32_t st[5]; for(int w=0;w<5;w++){ st[w]=(uint32_t)_bzhi_u64(win>>bpos, TLOG); bpos+=TLOG; bp+=bpos>>3; bpos&=7; memcpy(&win, stream+bp, 8); }
    const uint32_t *dt=m->dec_table;
    for(size_t i=0;i<np;i+=5){
        memcpy(&win, stream+bp, 8); uint64_t sh=win>>bpos; uint32_t tb=0;
        uint32_t e0=dt[st[0]]; dst[i+0]=(uint8_t)e0; uint32_t n0=(e0>>16)&0xF; st[0]=(e0>>20)+(uint32_t)_bzhi_u64(sh,n0); tb+=n0;
        uint32_t e1=dt[st[1]]; dst[i+1]=(uint8_t)e1; uint32_t n1=(e1>>16)&0xF; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(sh>>tb,n1); tb+=n1;
        uint32_t e2=dt[st[2]]; dst[i+2]=(uint8_t)e2; uint32_t n2=(e2>>16)&0xF; st[2]=(e2>>20)+(uint32_t)_bzhi_u64(sh>>tb,n2); tb+=n2;
        uint32_t e3=dt[st[3]]; dst[i+3]=(uint8_t)e3; uint32_t n3=(e3>>16)&0xF; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(sh>>tb,n3); tb+=n3;
        uint32_t e4=dt[st[4]]; dst[i+4]=(uint8_t)e4; uint32_t n4=(e4>>16)&0xF; st[4]=(e4>>20)+(uint32_t)_bzhi_u64(sh>>tb,n4); tb+=n4;
        bpos+=tb; bp+=bpos>>3; bpos&=7;
    }
}

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}

static void test_fractal_l1_tans(void) {
    // ~4.16 MB non-stationary stream: 65-byte micro-blocks rotating across 4 alphabets.
    const size_t BLK = 65; // divisible by 5
    const size_t N_BLKS = 64000;
    const size_t N = BLK * N_BLKS;
    uint8_t *src = malloc(N), *rec = malloc(N);
    uint64_t seed = 0x4444555566667777ULL;

    for (size_t b = 0; b < N_BLKS; b++) {
        int regime = (int)((b / 4) % 4); // switch every 260 bytes
        for (size_t k = 0; k < BLK; k++) {
            uint64_t r = xs64(&seed);
            if (regime == 0) src[b*BLK + k] = (uint8_t)('a' + (r % 6));
            else if (regime == 1) src[b*BLK + k] = (uint8_t)(r % 4);
            else if (regime == 2) src[b*BLK + k] = (uint8_t)(120 + (r % 5));
            else src[b*BLK + k] = (uint8_t)(240 + (r % 8));
        }
    }

    // 1. Single global tANS table baseline.
    TANSModel m_glob; tans_fit_f(&m_glob, src, N);
    uint8_t *cg = malloc(N * 2), *scr = malloc(N * 2); uint32_t bpg = 0;
    size_t sz_glob = tans_enc_f(&m_glob, src, N, cg, scr, &bpg);
    free(cg);

    // 2. Fractal L1-tANS: 4 x 8 KiB dec tables grouped by regime + 2-bit selector.
    TANSModel m4[4];
    uint8_t *reg_buf[4]; size_t reg_len[4] = {0};
    for (int t = 0; t < 4; t++) reg_buf[t] = malloc(N / 3);
    for (size_t b = 0; b < N_BLKS; b++) {
        int t = (int)((b / 4) % 4);
        memcpy(reg_buf[t] + reg_len[t], src + b * BLK, BLK);
        reg_len[t] += BLK;
    }
    for (int t = 0; t < 4; t++) tans_fit_f(&m4[t], reg_buf[t], reg_len[t]);

    uint8_t *cf[4], *df[4]; uint32_t bpf[4]; size_t sz_frac = (N_BLKS * 2) / 8; // 2-bit per-block selector
    for (int t = 0; t < 4; t++) {
        cf[t] = malloc(reg_len[t] * 2); df[t] = malloc(reg_len[t] + 16);
        sz_frac += tans_enc_f(&m4[t], reg_buf[t], reg_len[t], cf[t], scr, &bpf[t]);
    }
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < 4; t++) tans_dec_f(&m4[t], cf[t], bpf[t], df[t], reg_len[t]);
    size_t rpos[4] = {0};
    for (size_t b = 0; b < N_BLKS; b++) {
        int t = (int)((b / 4) % 4);
        memcpy(rec + b * BLK, df[t] + rpos[t], BLK);
        rpos[t] += BLK;
    }
    double t1 = omp_get_wtime();
    printf("[#4 Fractal-L1-tANS (4x8KiB=32KiB L1)] Global_tANS=%.2f%% vs Fractal_4Table=%.2f%% | Dec=%.1f MiB/s | memcmp=%s\n",
           100.0 * sz_glob / N, 100.0 * sz_frac / N, (N / 1048576.0) / (t1 - t0),
           memcmp(src, rec, N) == 0 ? "OK (0)" : "FAIL");

    for(int t=0;t<4;t++){free(reg_buf[t]);free(cf[t]);free(df[t]);}
    free(src); free(rec); free(scr);
}

int main(void) {
    test_fractal_l1_tans();
    return 0;
}

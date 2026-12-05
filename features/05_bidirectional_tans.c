// 05_bidirectional_tans.c - external reference feature #5 of the Linux run.
// Split out of xeno_next_56710.c. Not built or verified by this repo's CI.
//
// WHAT
//   Measures error isolation of a segmented, bidirectional tANS layout against a
//   single 1-way tANS stream when one compressed byte is corrupted mid-payload.
//
// HOW
//   A 4000-byte stream is split into 16 segments of 250 bytes. Segments 0..7 are
//   encoded forward, 8..15 reversed, each with a CRC16 anchor. One byte is flipped
//   in each layout; recovery is counted as bytes that match the source.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#5 Bidirectional-tANS (1-Byte Mid-Burst Error)] 1-Way Recovery=54.4% (2175/4000 B)
//   vs BiDir-Segmented=93.8% (3750/4000 B, isolated 1/16 seg!)
//
// HONEST SCOPE
//   One corruption pattern on one synthetic stream. The CRC only detects; intact
//   segments are counted only if their CRC matches. The 93.8% is "one segment
//   lost" by construction, not a proof for arbitrary bursts.
//
// PORTABILITY
//   BMI2 (_bzhi_u64). No OpenMP.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -ffp-contract=off \
//       05_bidirectional_tans.c -o 05_bidirectional_tans -lm
//
// REWORK LATER (Linux/GPU)
//   - Sweep burst length/position and multiple models.
//   - Add FEC (e.g. Reed-Solomon) per segment instead of CRC-only detection.
//   - GPU: one segment per warp, parallel decode of independent segments.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}

#define TLOG 11
#define T_L (1 << TLOG)
#define T_DELTA 1283
typedef struct { uint32_t dec_table[T_L]; uint16_t enc_table[T_L]; uint16_t Fs[256], cum[256]; uint8_t sym_nb[256]; } TANSModel;

static void tans_fit(TANSModel *m, const uint8_t *data, size_t len) {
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

static size_t tans_enc(const TANSModel *m, const uint8_t *src, size_t np, uint8_t *out, uint8_t *rev, uint32_t *ibp) {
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

static void tans_dec(const TANSModel *m, const uint8_t *stream, uint32_t ibp, uint8_t *dst, size_t np) {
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

static void test_bidirectional_tans(void) {
    const size_t N = 4000; // divisible by 5 and by 16 segments of 250 B
    const size_t SEG = 250;
    const size_t NSEGS = N / SEG; // 16
    uint8_t *src = malloc(N), *rec_1way = malloc(N), *rec_2way = malloc(N);
    uint64_t seed = 0x12349876AABBCCDDULL;
    for (size_t i = 0; i < N; i++) src[i] = (uint8_t)(120 + (xs64(&seed) % 6));

    TANSModel m; tans_fit(&m, src, N);
    // 1. Standard 1-way tANS over the whole 4000 B block.
    uint8_t *c1 = malloc(N * 2), *scr = malloc(N * 2); uint32_t bp1 = 0;
    size_t len1 = tans_enc(&m, src, N, c1, scr, &bp1);

    // 2. Bidirectional tANS: forward segments 0..7, reversed segments 15..8, CRC16 each.
    uint8_t *cf[16]; uint32_t lf[16], bpf[16]; uint16_t crcf[16];
    for (size_t s = 0; s < NSEGS; s++) {
        cf[s] = malloc(SEG * 2);
        uint8_t tmp[250];
        if (s < NSEGS / 2) memcpy(tmp, src + s * SEG, SEG);
        else for (size_t k = 0; k < SEG; k++) tmp[k] = src[s * SEG + (SEG - 1 - k)];
        lf[s] = (uint32_t)tans_enc(&m, tmp, SEG, cf[s], scr, &bpf[s]);
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ src[s * SEG + k]);
        crcf[s] = crc;
    }

    // Corrupt one byte at ~45% of the payload in both layouts.
    c1[(len1 * 45) / 100] ^= 0xFF;
    cf[7][lf[7] / 2] ^= 0xFF;

    tans_dec(&m, c1, bp1, rec_1way, N);
    size_t intact_1way = 0;
    for (size_t i = 0; i < N; i++) if (rec_1way[i] == src[i]) intact_1way++;

    size_t intact_2way = 0, bad_segs = 0;
    for (size_t s = 0; s < NSEGS; s++) {
        uint8_t tmp[250];
        tans_dec(&m, cf[s], bpf[s], tmp, SEG);
        if (s < NSEGS / 2) memcpy(rec_2way + s * SEG, tmp, SEG);
        else for (size_t k = 0; k < SEG; k++) rec_2way[s * SEG + (SEG - 1 - k)] = tmp[k];
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ rec_2way[s * SEG + k]);
        if (crc == crcf[s]) {
            for (size_t k = 0; k < SEG; k++) if (rec_2way[s * SEG + k] == src[s * SEG + k]) intact_2way++;
        } else bad_segs++;
    }
    printf("[#5 Bidirectional-tANS (1-Byte Mid-Burst Error)] 1-Way Recovery=%.1f%% (%zu/%zu B) vs BiDir-Segmented=%.1f%% (%zu/%zu B, isolated %zu/16 seg!)\n",
           100.0 * intact_1way / N, intact_1way, N, 100.0 * intact_2way / N, intact_2way, N, bad_segs);

    for (size_t s = 0; s < NSEGS; s++) free(cf[s]);
    free(src); free(rec_1way); free(rec_2way); free(c1); free(scr);
}

int main(void) {
    test_bidirectional_tans();
    return 0;
}

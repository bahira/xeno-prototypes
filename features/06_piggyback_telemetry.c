// 06_piggyback_telemetry.c - external reference feature #6 of the Linux run.
// Split out of xeno_next_56710.c. Not built or verified by this repo's CI.
//
// WHAT
//   Hides 256 bytes of telemetry (GPS/IMU/auth) in the LSB of a float32 sensor
//   stream, then compresses the stream losslessly with the Mode 5 pipeline
//   (monotone phi + AR(2) predictor + ZigZag + 4-plane tANS) and checks that the
//   telemetry survives a full roundtrip.
//
// HOW
//   The predictor is c2 = 2cos(w1) on the previous two samples. Telemetry bits are
//   written to mantissa bit 0 starting at sample 100. Decode reconstructs the
//   floats and re-reads the LSBs.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#6 Piggyback-Telemetry (256B Hidden, 0B Header)] Comp=60.53% | SensorSNR=151.1 dB
//   | TelemetryMatch=100% EXACT | Stream_memcmp=OK (0)
//
// HONEST SCOPE
//   LSB steganography survives only because the pipeline is bit-exact lossless;
//   any lossy step (resampling, requantization, denoising) destroys the payload.
//   The SNR is high because the reconstructed stream is bit-identical.
//
// PORTABILITY
//   BMI2 (_bzhi_u64). No OpenMP.
//
// BUILD
//   gcc -O3 -march=native -mavx2 -mbmi2 -ffp-contract=off \
//       06_piggyback_telemetry.c -o 06_piggyback_telemetry -lm
//
// REWORK LATER (Linux/GPU)
//   - Robust embedding (spread-spectrum, ECC) instead of raw LSB.
//   - Real sensor streams, and a check of what survives real-world codecs.
//   - GPU: parallel plane encode/decode.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

static inline int32_t phi_u32(uint32_t u){uint32_t m=u&0x7FFFFFFFu;return(u>>31)?(int32_t)(-m-1u):(int32_t)m;}
static inline uint32_t phi_inv(int32_t v){return(v>=0)?(uint32_t)v:(0x80000000u|(uint32_t)(-(int64_t)v-1));}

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

static void test_piggyback_telemetry(void) {
    const int N = 8195; // divisible by 5
    float *sensor = malloc(N * 4), *tx = malloc(N * 4), *rx = malloc(N * 4);
    double w1 = 0.05, w2 = 0.13;
    for (int t = 0; t < N; t++) sensor[t] = (float)(0.7 * sin(w1 * t) + 0.3 * cos(w2 * t));
    memcpy(tx, sensor, N * 4);

    // 256-byte payload (2048 bits) in float32 mantissa LSB starting at t=100.
    uint8_t telem[256], telem_rx[256] = {0};
    for (int i = 0; i < 256; i++) telem[i] = (uint8_t)((i * 37 + 0xA5) & 0xFF);
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &tx[100 + b], 4);
        u = (u & ~1u) | ((telem[b >> 3] >> (b & 7)) & 1u);
        memcpy(&tx[100 + b], &u, 4);
    }

    // Mode 5: phi + AR(2) + ZigZag + 4-plane tANS.
    double c2 = 2.0 * cos(w1);
    uint8_t *pl[4], *dp[4], *cb[4], *scr = malloc(N * 2);
    for (int p=0; p<4; p++){ pl[p]=malloc(N); dp[p]=malloc(N+16); cb[p]=malloc(N*2); }
    for (int t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * tx[t-1] - tx[t-2]) : 0.0f;
        uint32_t u, up; memcpy(&u, &tx[t], 4); memcpy(&up, &pred, 4);
        int32_t d = (int32_t)((uint32_t)phi_u32(u) - (uint32_t)phi_u32(up));
        uint32_t Z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        pl[0][t]=Z&0xFF; pl[1][t]=(Z>>8)&0xFF; pl[2][t]=(Z>>16)&0xFF; pl[3][t]=(Z>>24)&0xFF;
    }
    TANSModel m[4]; uint32_t bp[4]; size_t comp = 0;
    for (int p=0; p<4; p++){ tans_fit(&m[p], pl[p], N); comp += tans_enc(&m[p], pl[p], N, cb[p], scr, &bp[p]); }
    for (int p=0; p<4; p++) tans_dec(&m[p], cb[p], bp[p], dp[p], N);
    for (int t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * rx[t-1] - rx[t-2]) : 0.0f;
        uint32_t Z = (uint32_t)dp[0][t] | ((uint32_t)dp[1][t]<<8) | ((uint32_t)dp[2][t]<<16) | ((uint32_t)dp[3][t]<<24);
        int32_t d = (int32_t)((Z >> 1) ^ (uint32_t)(-(int32_t)(Z & 1u)));
        uint32_t up; memcpy(&up, &pred, 4);
        uint32_t u = phi_inv((int32_t)((uint32_t)phi_u32(up) + (uint32_t)d));
        memcpy(&rx[t], &u, 4);
    }
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &rx[100 + b], 4);
        telem_rx[b >> 3] |= (uint8_t)((u & 1u) << (b & 7));
    }
    double sig2=0, err2=0;
    for(int t=0;t<N;t++){ sig2+=sensor[t]*sensor[t]; double e=rx[t]-sensor[t]; err2+=e*e; }
    printf("[#6 Piggyback-Telemetry (256B Hidden, 0B Header)] Comp=%.2f%% | SensorSNR=%.1f dB | TelemetryMatch=%s | Stream_memcmp=%s\n",
           100.0 * comp / (N * 4), 10.0 * log10(sig2 / (err2 + 1e-30)),
           memcmp(telem, telem_rx, 256) == 0 ? "100% EXACT" : "FAIL",
           memcmp(tx, rx, N * 4) == 0 ? "OK (0)" : "FAIL");
    for(int p=0;p<4;p++){free(pl[p]);free(dp[p]);free(cb[p]);} free(sensor); free(tx); free(rx); free(scr);
}

int main(void) {
    test_piggyback_telemetry();
    return 0;
}

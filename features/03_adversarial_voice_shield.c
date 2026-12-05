// 03_adversarial_voice_shield.c - external reference feature #3 of the Linux run.
// Split out of xeno_next_1234.c. Not built or verified by this repo's CI.
//
// WHAT
//   An AR(4) "ultrasonic/PGD sanitizer" for float32 audio: it predicts each
//   sample from the 4 previous ones with a fixed harmonic model, and when the
//   residual exceeds 1e-4 it overwrites the sample with the prediction.
//
// HOW
//   A two-tone clean signal (180 Hz + 360 Hz) gets 20 injected spikes. The AR(4)
//   coefficients are derived from the two tones. Detection counts spikes that
//   were scrubbed; any other scrubbed sample counts as a false positive. SNR is
//   computed against the clean signal before and after.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#3 Adversarial-Voice-Shield] Scrubbed=20/20 (FP=0) | CleanSamplesBitExact=YES
//   | SNR: Attacked=46.4 dB -> Sanitized=169.0 dB
//
// HONEST SCOPE
//   The signal is a pure two-tone harmonic, so the AR(4) model is nearly exact and
//   the residual after scrubbing is at float noise. The huge SNR gain is a property
//   of this synthetic signal, not evidence on real speech or real PGD attacks.
//   The "bit exact" check only covers samples below the residual threshold.
//
// PORTABILITY
//   Plain C + libm, no SIMD, no OpenMP. Runs anywhere.
//
// BUILD
//   gcc -O2 -ffp-contract=off 03_adversarial_voice_shield.c -o 03_adversarial_voice_shield -lm
//
// REWORK LATER (Linux/GPU)
//   - Real audio corpus and real gradient-based attacks (PGD on a speech model).
//   - Adaptive AR order / per-frame estimation instead of fixed coefficients.
//   - Vectorize the predictor on GPU for long streams.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void test_adversarial_voice_shield(void) {
    const int N = 32768; // 16 kHz ~ 2 s of float32 audio
    float *clean = malloc(N * 4), *attacked = malloc(N * 4), *sanitized = malloc(N * 4);
    double w1 = 2.0 * M_PI * 180.0 / 16000.0, w2 = 2.0 * M_PI * 360.0 / 16000.0;
    for (int t = 0; t < N; t++) clean[t] = (float)(0.5 * sin(w1 * t) + 0.3 * cos(w2 * t));
    memcpy(attacked, clean, N * 4);

    // Inject 20 high-frequency/PGD adversarial perturbations.
    int bad[20];
    for (int k = 0; k < 20; k++) { bad[k] = 500 + k * 1500; attacked[bad[k]] += (k % 2 ? 0.08f : -0.08f); }

    double a1 = 2*cos(w1)+2*cos(w2), a2 = -(2+4*cos(w1)*cos(w2)), a3 = a1, a4 = -1.0;
    memcpy(sanitized, attacked, N * 4);
    int det = 0, fp = 0, clean_untouched = 1;
    double sig2 = 0, err2_atk = 0, err2_san = 0;

    for (int t = 4; t < N; t++) {
        double pred = a1*sanitized[t-1] + a2*sanitized[t-2] + a3*sanitized[t-3] + a4*sanitized[t-4];
        if (fabs((double)sanitized[t] - pred) > 1e-4) {
            sanitized[t] = (float)pred;
            int is_b = 0; for (int k=0; k<20; k++) if (bad[k] == t) is_b = 1;
            if (is_b) det++; else fp++;
        } else {
            // Below threshold: the sample must be untouched.
            if (memcmp(&sanitized[t], &clean[t], 4) != 0) clean_untouched = 0;
        }
    }
    for (int t = 0; t < N; t++) {
        sig2 += (double)clean[t] * clean[t];
        double ea = attacked[t] - clean[t], es = sanitized[t] - clean[t];
        err2_atk += ea * ea; err2_san += es * es;
    }
    double snr_atk = 10.0 * log10(sig2 / (err2_atk + 1e-30));
    double snr_san = 10.0 * log10(sig2 / (err2_san + 1e-30));
    printf("[#3 Adversarial-Voice-Shield] Scrubbed=%d/20 (FP=%d) | CleanSamplesBitExact=%s | SNR: Attacked=%.1f dB -> Sanitized=%.1f dB\n",
           det, fp, clean_untouched ? "YES" : "NO", snr_atk, snr_san);
    free(clean); free(attacked); free(sanitized);
}

int main(void) {
    test_adversarial_voice_shield();
    return 0;
}

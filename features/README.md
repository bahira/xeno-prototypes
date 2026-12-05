# Feature split

One file per prototype from the Linux run, so each can be reworked alone. These
are **reference sources, not verified by this repo's CI**. Each file carries a
header with: what it does, how, the reported result, its honest scope, its
portability, its build command and rework directions.

Layout: `NN_<name>.c`, with `NN` matching the prototype number of the original
run. `../xeno.h` is the shared AVX2 v7 codec header (used by #1, #2, #8); the
`tANS` helpers are duplicated inside #4, #5 and #6 so each file stays standalone.

## What each file is

| File | Prototype | Deps | Runs on Windows |
|---|---|---|---|
| `01_repo_forge_avx2_encoder.c` | #1 scalar vs AVX2 v7 encoder + ctypes entrypoint | `../xeno.h`, OpenMP | yes |
| `02_ddp_gradsync.c` | #2 AllReduce gradient compression simulation | `../xeno.h`, OpenMP | yes |
| `03_adversarial_voice_shield.c` | #3 AR(4) audio sanitizer | libm | yes |
| `04_fractal_l1_tans.c` | #4 four L1-resident tANS tables | BMI2, OpenMP | yes |
| `05_bidirectional_tans.c` | #5 segmented bidirectional tANS error isolation | BMI2 | yes |
| `06_piggyback_telemetry.c` | #6 telemetry in float LSBs + Mode 5 | BMI2 | yes |
| `07_kv_semantic_eviction.c` | #7 FIFO vs exponent-norm KV eviction | libm | yes |
| `08_lazy_safetensors.c` | #8 SIGSEGV demand paging of a compressed tensor | POSIX `mmap`, `../xeno.h` | **no** (Linux only) |
| `09_3dgs_1m_splats.c` | #9 1M-splat Top7-3bit packer | AVX2, OpenMP | yes |
| `10_subbotin_8way_simd.c` | #10 8-lane Subbotin range coder | AVX2, OpenMP | yes |

The companion WebGPU decoder for #9 stays at `../xeno_3dgs_webgpu.html`.

## Reported on the Linux 8-core run

| # | Result |
|---|---|
| 1 | scalar 6.18 → AVX2 10.48 GB/s (1.69x); ctypes 2 MiB 75.03 % in 2.56 ms |
| 2 | 75.05 %, 0.74x on simulated 10GbE (a loss) |
| 3 | 20/20 scrubbed, 0 FP, SNR 46.4 → 169.0 dB |
| 4 | global tANS 55.96 % → 4-table 31.34 %, decode 757.2 MiB/s |
| 5 | 1-way recovery 54.4 % → segmented 93.8 %, 1/16 segment isolated |
| 6 | 60.53 %, SNR 151.1 dB, 256 B telemetry exact |
| 7 | FIFO recall 0/10 vs exponent-norm 10/10 |
| 8 | 200/2048 pages touched, 69.2 us/fault |
| 9 | 28.00 → 20.44 MB (73.00 %), decode 7.75 GB/s |
| 10 | ratio 38.09 %, decode 1.28x (encode slower) |

## Re-checked on this 2C/4T Windows rig

Compile-only with MinGW: all except #8 (`sys/mman.h` is POSIX). Executed here:
#3, #4, #5, #6, #7 and #10. Their ratio/quality numbers match the run exactly
(#4 55.96/31.34, #10 38.09, #3 20/20, #5 54.4/93.8, #6 60.53, #7 0/10 vs 10/10).
Throughput does not: #4 decode is 220 MiB/s here vs 757, and #10 is faster in
8-way on this rig (encode 31.0 vs 18.0, decode 3.49x) than on the 8-core run
(encode slower, decode 1.28x). Treat all GB/s and MiB/s figures as machine-specific.

#1, #2, #9 were not executed (multi-second to minute workloads) and #8 could not
be built here.

## Build

Linux / GPU machines:

```
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp NN_name.c -o NN_name -lm
```

Windows (MinGW): same flags; #8 is excluded.

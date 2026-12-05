# XENO prototypes

Ten research prototypes from the XENO program, one file each: compression,
adversarial audio, KV eviction, telemetry, 3DGS packing, a SIMD range coder.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Each file has its own `main`, minimal dependencies and a header documenting
purpose, algorithm, reported result, honest scope, portability, build command
and rework directions.

| # | File | What |
|---|---|---|
| 01 | `01_repo_forge_avx2_encoder.c` | scalar vs AVX2 v7 encoder |
| 02 | `02_ddp_gradsync.c` | AllReduce gradient compression |
| 03 | `03_adversarial_voice_shield.c` | AR(4) audio sanitizer |
| 04 | `04_fractal_l1_tans.c` | four L1-resident tANS tables |
| 05 | `05_bidirectional_tans.c` | segmented bidirectional tANS |
| 06 | `06_piggyback_telemetry.c` | telemetry hidden in float LSBs |
| 07 | `07_kv_semantic_eviction.c` | FIFO vs exponent-norm KV eviction |
| 08 | `08_lazy_safetensors.c` | SIGSEGV demand paging (Linux) |
| 09 | `09_3dgs_1m_splats.c` | 1M-splat Top7-3Bit packer |
| 10 | `10_subbotin_8way_simd.c` | 8-lane Subbotin range coder |

## Re-checked on Windows (2C/4T, MinGW)

9 of 10 build and run here (#8 is POSIX-only). Ratios match the original Linux
run exactly:

```
#2 75.05% and 0.74x on 10GbE (a loss)   #4 55.96 -> 31.34%
#3 20/20, SNR 46.4 -> 169.0 dB          #5 54.4 -> 93.8% recovery
#6 60.53%, 151.1 dB, telemetry 100%     #7 0/10 vs 10/10 recall
#9 73.00%                               #10 38.09%
```

Throughput is machine-specific (#1 6.00x here vs 1.69x on the 8-core run).

Re-checked here (WSL Ubuntu, 2 cores, gcc 13.3): **all ten** build and run,
including #8 on its POSIX path. The deterministic outputs match exactly:

```
#1 8.68x (scalar 0.91 vs AVX2 7.93 GB/s), memcmp OK   #2 75.05%, AllReduce 0.31x
#3 20/20, 46.4 -> 169.0 dB                            #4 55.96 -> 31.34%, memcmp OK
#5 54.4 -> 93.8% recovery                             #6 60.53%, 151.1 dB, 100%
#7 0/10 vs 10/10 recall                              #8 200/2048 pages, memcmp OK
#9 73.00%, memcmp OK                                 #10 38.09%, memcmp OK
```

#2's AllReduce is a loss at 0.31x here (the README reports 0.74x on 10GbE):
it depends on the network model, and it is a loss in both.

## Build

```bash
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp NN_name.c -lm -o NN_name
```

## Honest limits

- These are prototypes, not a library: each is standalone, no shared API.
- #8 is Linux-only. #2 is a loss on fast networks. #3's SNR gain is on a
  synthetic two-tone signal.
- Reported GB/s and MiB/s are machine-specific; ratios and `memcmp` are not.

## License

MIT.

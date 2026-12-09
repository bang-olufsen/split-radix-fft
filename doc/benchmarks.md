# Benchmarks

All measurements below were captured on an **i.MX8M ARM Cortex-A53** target (1.5 GHz, 32 KiB 4-way L1D, 512 KiB 16-way L2, 64 B cache lines) compiled with **GCC 11.5.0** using:

```bash
aarch64-linux-gnu-g++ -mcpu=cortex-a53 -march=armv8-a+crc+crypto -O3 -std=gnu++20 -DNDEBUG
```

Times are median µs over 5 steady-state batches (lower is better).

---

## Baseline vs Optimized Portable C++20

Baseline is commit `58a155d` (recursive split-radix `transformRecursion`).
The current engine selects the best cache- and vectorization-friendly algorithm per transform size in portable C++20:
- **Small/medium `float` (`N ≤ 4,096` RFFT / `N ≤ 2,048` CFFT)**: Auto-sort Stockham radix-8/4 (100% NEON Stage 0 and subsequent stages, zero bit-reversal) + zero-spill forward-loaded NEON unscramble/pack.
- **Small `double` (`N ≤ 2,048` RFFT / CFFT)**: In-place L1-resident radix-8/4 with `constexpr` digit-reversal tables + zero-spill NEON `2d` unscramble/pack.
- **L2-resident medium (`8,192–32,768` `float` RFFT; `4,096–16,384` `double` RFFT)**: Direct (zero-strip-copy) fused Four-Step with `constexpr` digit-reversal tables and in-register RFFT unscramble/pack.
- **Large (`≥ 65,536` `float` RFFT; `≥ 32,768` `double` RFFT)**: L2-strip-blocked fused Four-Step with L1-resident factorized 2D RFFT twiddles and zero-cost `normalize = true` (`1/N` scaling) on inverse RFFT.

### RFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 23.53 | **9.95** | **2.36×** | 22.59 | **10.09** | **2.24×** | 4.77e-7 |
| 2,048 | 52.88 | **24.1–26.7** | **1.98–2.19×** | 53.15 | **25.49** | **2.09×** | 4.77e-7 |
| 4,096 | 119.19 | **61.58** | **1.94×** | 115.89 | **64.14** | **1.81×** | 5.06e-7 |
| 8,192 | 302.98 | **155.30** | **1.95×** | 297.09 | **156.63** | **1.90×** | 8.94e-7 |
| 16,384 | 658.48 | **400.97** | **1.64×** | 680.92 | **407.55** | **1.67×** | 9.54e-7 |
| 32,768 | 1,500.70 | **975–1,050** | **1.43–1.54×** | 1,576.04 | **996.50** | **1.58×** | 9.54e-7 |
| **65,536** | 4,802.06 | **2,436.20** | **1.97×** | 4,908.94 | **2,400.11** | **2.05×** | 1.07e-6 |
| 131,072 | 13,542.25 | **5,463.30** | **2.48×** | 14,172.56 | **5,381.98** | **2.63×** | 1.19e-6 |
| 262,144 | 32,130.50 | **12,536.88** | **2.56×** | 33,493.12 | **12,004.50** | **2.79×** | 1.25e-6 |
| **524,288** | 73,627.38 | **24,555.75** | **3.00×** | 77,378.38 | **23,584.50** | **3.28×** | 1.43e-6 |
| **1,048,576** | 183,563.25 | **57,247.62** | **3.21×** | 194,030.62 | **55,729.62** | **3.48×** | 1.31e-6 |

Twiddle setup (`populateRfftTwiddleFactorsForward` + `Backward`):
- `N = 65,536`: 16,065 µs → **669 µs** (**24.0× faster**)
- `N = 524,288`: 129,044 µs → **4,448 µs** (**29.0× faster**)

### RFFT `double`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 11.12 | **7.48** | 1.49× | 10.76 | **7.66** | 1.40× | 8.88e-16 |
| **1,024** | 25.33 | **16.74** | **1.51×** | 26.45 | **18.26** | **1.45×** | 1.22e-15 |
| **2,048** | 58.20 | **44.56** | **1.31×** | 58.74 | **45.90** | **1.28×** | 2.22e-15 |
| 4,096 | 145.53 | **133.53** | 1.09× | 149.95 | **132.09** | 1.14× | 3.11e-15 |
| 8,192 | 318.27 | **273.69** | 1.16× | 320.17 | **268.78** | 1.19× | 2.44e-15 |
| 16,384 | 785.92 | **619.09** | 1.27× | 871.97 | **602.97** | 1.45× | 2.78e-15 |
| 32,768 | 2,756.78 | **1,956.96** | 1.41× | 2,588.34 | **1,855.87** | 1.39× | 3.11e-15 |
| 65,536 | 8,243.25 | **4,869.31** | 1.69× | 8,161.46 | **4,655.15** | 1.75× | 3.77e-15 |

### CFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 40.01 | **17.41** | **2.30×** | 39.29 | **17.53** | **2.24×** | 3.63e-7 |
| 4,096 | 244.20 | **127.86** | 1.91× | 242.28 | **123.68** | 1.96× | 8.37e-7 |
| 16,384 | 1,239.10 | **893.16** | 1.39× | 1,245.06 | **846.51** | 1.47× | 1.07e-6 |
| 65,536 | 12,713.50 | **5,713.93** | 2.22× | 13,150.12 | **4,941.02** | 2.66× | 9.42e-7 |
| 262,144 | 65,883.88 | **30,940.75** | 2.13× | 68,988.88 | **23,868.50** | 2.89× | 1.39e-6 |
| 524,288 | 164,238.50 | **83,217.50** | 1.97× | 168,786.25 | **71,277.38** | 2.37× | 1.32e-6 |

### Hardware Counters (`perf stat`, 8 × fwd+inv of `524,288` `float` RFFT)

| Counter | Baseline (`58a155d`) | Four-Step (`b5dee0c`) | Fused Four-Step | Total Change |
|---|---:|---:|---:|---:|
| Cycles | 2,146,201,854 | 828,232,764 | **756,169,018** | **2.84× fewer** |
| Instructions | 695,561,626 | 364,286,350 | **317,761,793** | **2.19× fewer** |
| IPC | 0.32 | 0.44 | **0.42** | **+31%** |
| L1D load misses | 15,917,596 (7.64%) | 4,882,695 (3.07%) | **5,537,317 (3.95%)** | **2.87× fewer** |
| dTLB load misses | 2,519,630 | 183,854 | **193,545** | **13.0× fewer** |

---

## Comparison Against NE10 (C and NEON)

Measured against `libNE10` (`ne10_fft_r2c_1d_float32_{c,neon}`, `ne10_fft_c2r_1d_float32_{c,neon}`, `ne10_fft_c2c_1d_float32_{c,neon}`). Inverse RFFT passes `normalize = true` so both libraries produce `1/N`-normalized output. Values > 1.0× mean `split-radix-fft` (portable C++20) is faster than NE10-NEON.

### RFFT `float` (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON (Fwd) | SR Inv (`1/N`) | NE10-C Inv | NE10-NEON Inv | SR vs NEON (Inv) | Rel L2 Diff vs NE10-C (SR / NEON) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 9.9 | 17.7 | 8.3 | 0.84× | 10.1 | 21.2 | 8.4 | 0.83× | 1.4e-7 / 1.2e-7 |
| 2,048 | 24.1 | 37.3 | 18.5 | 0.77× | 25.4 | 49.7 | 18.4 | 0.73× | 1.3e-7 / 1.1e-7 |
| 4,096 | 62.0 | 96.8 | 46.1 | 0.74× | 68.5 | 108.5 | 47.5 | 0.69× | 1.6e-7 / 1.3e-7 |
| 8,192 | 153.2 | 233.9 | 130.6 | 0.85× | 153.7 | 268.7 | 119.1 | 0.77× | 2.6e-7 / 1.3e-7 |
| 16,384 | 400.6 | 598.7 | 319.7 | 0.80× | 406.6 | 639.3 | 283.3 | 0.70× | 2.4e-7 / 1.1e-7 |
| 32,768 | 975.4 | 1,417.3 | 811.5 | 0.83× | 990.2 | 2,063.5 | 691.1 | 0.70× | 2.5e-7 / 1.2e-7 |
| **65,536** | **2,406.5** | 5,343.5 | 3,507.1 | **1.46×** | **2,398.9** | 4,822.6 | 3,287.9 | **1.37×** | 2.4e-7 / 1.5e-7 |
| 131,072 | **5,487.3** | 12,858.4 | 11,546.0 | **2.10×** | **5,315.9** | 14,538.9 | 10,731.8 | **2.02×** | 2.6e-7 / 1.5e-7 |
| 262,144 | **12,783.2** | 31,017.9 | 26,142.4 | **2.05×** | **11,813.2** | 29,414.8 | 25,301.5 | **2.14×** | 2.7e-7 / 1.5e-7 |
| **524,288** | **25,208.4** | 65,823.5 | 56,098.1 | **2.23×** | **23,485.0** | 83,160.5 | 54,216.1 | **2.31×** | 2.9e-7 / 1.5e-7 |
| **1,048,576** | **59,585.8** | 162,813.9 | 123,742.8 | **2.08×** | **54,938.4** | 155,282.5 | 122,058.1 | **2.22×** | 2.8e-7 / 1.7e-7 |

### CFFT `float` Forward (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON |
|---:|---:|---:|---:|---:|
| 1,024 | **17.4** | 35.0 | 20.4 | **1.17×** |
| 4,096 | **121.6** | 208.1 | 130.2 | **1.07×** |
| 16,384 | **834.4** | 1,826.4 | 906.5 | **1.09×** |
| 65,536 | **4,703.8** | 13,646.3 | 12,557.0 | **2.67×** |
| 262,144 | **23,315.6** | 77,521.6 | 66,014.6 | **2.83×** |
| 524,288 | **68,125.2** | 173,111.0 | 141,933.4 | **2.08×** |

### Why Performance Scales Across Sizes

- **Large sizes (`N ≥ 65,536` `float` RFFT)**: NE10 uses breadth-first Stockham radix-4/8, sweeping the full 2 MiB buffer across DRAM 8–9 times on large transforms (stalling at ~0.27 IPC on Cortex-A53). Our Fused Four-Step + L2-strip algorithm reduces total DRAM traffic for a `524,288` `float` RFFT (including `1/N` normalization) to just **2 DRAM passes (8 MiB total)**, keeps all RFFT and sub-FFT twiddles inside L1D (~8 KiB), and auto-vectorizes all inner radix-8/4 stages into 4-wide SoA NEON — beating hand-written NE10-NEON by **1.37×–2.31×**.
- **Small/medium sizes (`1,024–32,768` `float` RFFT)**: Portable C++20 beats **NE10-C by 1.45×–2.10×** at every size and beats **NE10-NEON on every CFFT size (`1.07×–2.83×`)**. The remaining ~15–25% gap to NE10-NEON on L1/L2-resident `float` RFFT comes from NE10's hand-written assembly native real-valued FFT (which folds the real-to-complex symmetry into a native real Stage-0 butterfly with no separate unscramble/pack pass).

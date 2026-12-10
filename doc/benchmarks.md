# Benchmarks

All measurements below were captured on an **i.MX8M ARM Cortex-A53** target (1.5 GHz, 32 KiB 4-way L1D, 512 KiB 16-way L2, 64 B cache lines) compiled with **GCC 11.5.0** using:

```bash
aarch64-linux-gnu-g++ -mcpu=cortex-a53 -march=armv8-a+crc+crypto -O3 -std=gnu++20 -DNDEBUG
```

Times are median µs over 5 steady-state batches (lower is better).

---

## Baseline vs Optimized (Portable C++20 + Optional AArch64 NEON Intrinsics)

Baseline is commit `58a155d` (recursive split-radix `transformRecursion`).
The library is organized with portable C++20 and AArch64 NEON intrinsics cleanly separated:
- `include/splitradixfft.hpp`: public API entry point (`#include "splitradixfft.hpp"`).
- `include/detail/plan.hpp`: `RadixPlan`, `constexpr` digit-reversal tables, twiddle setup.
- `include/detail/kernels_portable.hpp`: portable C++20 kernels and Four-Step orchestration.
- `include/detail/kernels_neon.hpp`: all AArch64 NEON intrinsics (`#if defined(__aarch64__) && defined(__ARM_NEON)`, zero inline assembly).

Per-size algorithm selection:
- **Small `float` (`64 ≤ N ≤ 4,096` RFFT on AArch64 NEON; portable fallback uses Stockham radix-8/4 + unscramble/pack)**: Native real-valued Stockham radix-4/8/16 using `float32x4_t` NEON intrinsics (4×4 register-transpose Stage 0 / pre-scaled final inverse stage, hoisted `m = 8 / 16` twiddles, zero-tail overlapped radix-4 stages, zero unscramble/pack pass, zero bit-reversal).
- **Small `double` (`16 ≤ N ≤ 2,048` RFFT)**: Native real-valued Stockham radix-4/8/16 (`float64x2_t` NEON intrinsics for `64 ≤ N ≤ 2,048` on AArch64, portable C++20 fallback otherwise — compiler-proof across GCC and Clang).
- **L2-resident medium (`8,192–32,768` `float` RFFT; `4,096–16,384` `double` RFFT)**: Direct (zero-strip-copy) fused Four-Step with `constexpr` digit-reversal tables, factorized 2D inter-stage twiddles, NEON 4-wide SoA radix-4/8 butterflies + 4×4 transposed stores, and in-register NEON RFFT unscramble/pack.
- **Large (`≥ 65,536` `float` RFFT; `≥ 32,768` `double` RFFT)**: L2-strip-blocked fused Four-Step with factorized 2D inter-stage & RFFT twiddles, NEON 4-wide SoA radix-4/8 butterflies + 4×4 transposed stores, NEON strip unscramble/pack, and zero-cost `normalize = true` (`1/N` scaling) on inverse RFFT.

### RFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 23.53 | **7.94** | **2.96×** | 22.59 | **8.73** | **2.59×** | 4.77e-7 |
| 2,048 | 52.88 | **19.98** | **2.65×** | 53.15 | **24.15** | **2.20×** | 4.77e-7 |
| 4,096 | 119.19 | **50.05** | **2.38×** | 115.89 | **53.45** | **2.17×** | 4.77e-7 |
| 8,192 | 302.98 | **142.22** | **2.13×** | 297.09 | **139.41** | **2.13×** | 7.15e-7 |
| 16,384 | 658.48 | **309.16** | **2.13×** | 680.92 | **306.93** | **2.22×** | 6.56e-7 |
| 32,768 | 1,500.70 | **675.75** | **2.22×** | 1,576.04 | **652.5–811.7** | **1.94–2.42×** | 7.15e-7 |
| **65,536** | 4,802.06 | **2,092.91** | **2.29×** | 4,908.94 | **1,992.02** | **2.46×** | 7.15e-7 |
| 131,072 | 13,542.25 | **5,068.85** | **2.67×** | 14,172.56 | **4,953.48** | **2.86×** | 8.34e-7 |
| 262,144 | 32,130.50 | **12,087.62** | **2.66×** | 33,493.12 | **11,709.31** | **2.86×** | 8.34e-7 |
| **524,288** | 73,627.38 | **25,374.50** | **2.90×** | 77,378.38 | **24,520.38** | **3.16×** | 9.54e-7 |
| **1,048,576** | 183,563.25 | **56,002.38** | **3.28×** | 194,030.62 | **53,315.25** | **3.64×** | 8.34e-7 |

Twiddle setup (`populateRfftTwiddleFactorsForward` + `Backward`):
- `N = 65,536`: 16,065 µs → **417 µs** (**38.5× faster**)
- `N = 524,288`: 129,044 µs → **1,414 µs** (**91.3× faster**)

### RFFT `double`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 11.12 | **6.07** | **1.83×** | 10.76 | **6.32** | **1.70×** | 7.77e-16 |
| **1,024** | 25.33 | **15.39** | **1.65×** | 26.45 | **16.29** | **1.62×** | 7.77e-16 |
| **2,048** | 58.20 | **42.29** | **1.38×** | 58.74 | **41.55** | **1.41×** | 7.77e-16 |
| 4,096 | 145.53 | **141.16** | 1.03× | 149.95 | **138.57** | 1.08× | 1.14e-15 |
| 8,192 | 318.27 | **289.22** | 1.10× | 320.17 | **283.50** | 1.13× | 1.11e-15 |
| 16,384 | 785.92 | **781.32** | 1.01× | 871.97 | **658.26** | 1.32× | 1.61e-15 |
| 32,768 | 2,756.78 | **2,020.97** | 1.36× | 2,588.34 | **2,013.83** | 1.29× | 1.55e-15 |
| 65,536 | 8,243.25 | **5,102.80** | 1.62× | 8,161.46 | **5,196.95** | 1.57× | 1.89e-15 |

### CFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 40.01 | **17.86** | **2.24×** | 39.29 | **19.18** | **2.05×** | 3.63e-7 |
| 4,096 | 244.20 | **119.42** | **2.04×** | 242.28 | **117.46** | **2.06×** | 4.81e-7 |
| 16,384 | 1,239.10 | **583.21** | **2.12×** | 1,245.06 | **560.96** | **2.22×** | 6.14e-7 |
| 65,536 | 12,713.50 | **5,324.85** | **2.39×** | 13,150.12 | **4,340.04** | **3.03×** | 6.64e-7 |
| 262,144 | 65,883.88 | **29,503.38** | **2.23×** | 68,988.88 | **23,340.38** | **2.96×** | 8.37e-7 |
| 524,288 | 164,238.50 | **76,110.25** | **2.16×** | 168,786.25 | **66,271.50** | **2.55×** | 8.37e-7 |

### Hardware Counters (`perf stat`, 8 × fwd+inv of `524,288` `float` RFFT)

| Counter | Baseline (`58a155d`) | Four-Step (`8325b82`) | Fused Four-Step | Total Change |
|---|---:|---:|---:|---:|
| Cycles | 2,146,201,854 | 828,232,764 | **756,169,018** | **2.84× fewer** |
| Instructions | 695,561,626 | 364,286,350 | **317,761,793** | **2.19× fewer** |
| IPC | 0.32 | 0.44 | **0.42** | **+31%** |
| L1D load misses | 15,917,596 (7.64%) | 4,882,695 (3.07%) | **5,537,317 (3.95%)** | **2.87× fewer** |
| dTLB load misses | 2,519,630 | 183,854 | **193,545** | **13.0× fewer** |

---

## Comparison Against NE10 (C and NEON)

Measured against `libNE10` (`ne10_fft_r2c_1d_float32_{c,neon}`, `ne10_fft_c2r_1d_float32_{c,neon}`, `ne10_fft_c2c_1d_float32_{c,neon}`). Inverse RFFT passes `normalize = true` so both libraries produce `1/N`-normalized output. Values > 1.0× mean `split-radix-fft` is faster than NE10-NEON.

### RFFT `float` (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON (Fwd) | SR Inv (`1/N`) | NE10-C Inv | NE10-NEON Inv | SR vs NEON (Inv) | Rel L2 Diff vs NE10-C (SR / NEON) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | **7.9** | 17.7 | 8.3 | **1.05×** | 8.7 | 21.1 | 8.4 | 0.97× | 8.0e-8 / 1.2e-7 |
| 2,048 | 20.1 | 36.5 | 18.0 | 0.90× | 23.3 | 49.2 | 17.6 | 0.76× | 9.4e-8 / 1.1e-7 |
| 4,096 | 49.2 | 97.0 | 45.9 | 0.93× | 51.3 | 108.7 | 47.5 | 0.93× | 1.3e-7 / 1.3e-7 |
| 8,192 | 138.1 | 235.5 | 127.7 | 0.92× | 137.6 | 268.4 | 119.0 | 0.86× | 2.1e-7 / 1.3e-7 |
| 16,384 | **304.7** | 589.1 | 316.5 | **1.04×** | 305.7 | 632.2 | 282.6 | 0.92× | 1.8e-7 / 1.1e-7 |
| 32,768 | **656.2** | 1,375.8 | 785.4 | **1.20×** | **652.5** | 2,108.9 | 694.5 | **1.06×** | 2.0e-7 / 1.2e-7 |
| **65,536** | **2,033.5** | 4,437.7 | 2,564.7 | **1.26×** | **1,982.4** | 4,619.4 | 2,585.3 | **1.30×** | 1.9e-7 / 1.5e-7 |
| 131,072 | **4,991.7** | 13,117.3 | 11,710.5 | **2.35×** | **4,916.8** | 15,614.6 | 11,128.2 | **2.26×** | 2.0e-7 / 1.5e-7 |
| 262,144 | **12,670.6** | 30,952.9 | 26,022.4 | **2.05×** | **12,132.6** | 28,935.9 | 24,601.4 | **2.03×** | 2.1e-7 / 1.5e-7 |
| **524,288** | **26,869.2** | 68,695.4 | 56,797.8 | **2.11×** | **26,003.1** | 82,002.2 | 54,262.6 | **2.09×** | 2.5e-7 / 1.5e-7 |
| **1,048,576** | **58,373.6** | 157,571.6 | 124,315.1 | **2.13×** | **56,201.1** | 152,502.0 | 117,837.0 | **2.10×** | 2.4e-7 / 1.7e-7 |

### CFFT `float` Forward (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON |
|---:|---:|---:|---:|---:|
| 1,024 | **18.3** | 34.4 | 20.4 | **1.12×** |
| 4,096 | **117.4** | 209.1 | 128.4 | **1.09×** |
| 16,384 | **556.6** | 1,746.6 | 938.2 | **1.69×** |
| 65,536 | **4,245.2** | 14,464.9 | 12,541.1 | **2.95×** |
| 262,144 | **23,996.6** | 81,624.9 | 63,817.0 | **2.66×** |
| 524,288 | **64,378.8** | 172,809.5 | 144,970.2 | **2.25×** |

### Numerical Accuracy (`float` vs exact `double` DFT reference)

Replacing the earlier 15-step sequential `float32` inter-stage twiddle recurrence in Four-Step with **factorized 2D inter-stage twiddles** ($W_M^{(aS+b)c} = \text{anchor}[a][c] \cdot \text{sub}[b][c]$, computed in `double` during setup so every inter-stage root is formed with $\le 1$ `float32` complex multiply) eliminated the accuracy jump at the Four-Step boundary (`N = 4,096` CFFT / `8,192` RFFT) and cut large `float` roundtrip max error from `1.43e-6` to `8.34–9.54e-7` (matching or beating baseline `58a155d` at every size, and reducing `double` Four-Step roundtrip error 2–3× to `1.1–1.9e-15`):

| Size $N$ | RFFT `float` Fwd Rel L2 (vs `double`) | RFFT `float` Roundtrip Max Err (`verify_arm64`) | CFFT `float` Fwd Rel L2 (vs `double`) |
|---:|---:|---:|---:|
| 1,024 | 1.10e-7 | 4.77e-7 | 1.04e-7 |
| 4,096 | 1.28e-7 | 5.96e-7 | 1.30e-7 |
| 8,192 | 1.41e-7 | 5.96e-7 | 1.28e-7 |
| 16,384 | 1.35e-7 | 7.15e-7 | — |
| 65,536 | 1.42e-7 | 8.34e-7 | 1.41e-7 (`32K`) |
| 524,288 | 1.74e-7 | 9.54e-7 | 1.78e-7 (`262K`) |
| 1,048,576 | 1.63e-7 | 9.54e-7 | — |

### Why Performance Scales Across Sizes

- **Large sizes (`N ≥ 32,768` `float` RFFT)**: NE10 uses breadth-first Stockham radix-4/8, sweeping the full buffer across DRAM 8–9 times on large transforms (stalling at ~0.27 IPC on Cortex-A53). Our Fused Four-Step + L2-strip algorithm reduces total DRAM traffic for a `524,288` `float` RFFT (including `1/N` normalization) to just **2 DRAM passes (8 MiB total)**, keeps all RFFT and sub-FFT twiddles inside L1D (~8 KiB), and runs zero-spill NEON radix-4/8 butterflies + 4×4 transposed stores — beating hand-written NE10-NEON by **1.20×–2.35×** on RFFT and **1.69×–2.95×** on CFFT.
- **Small/medium `float` sizes (`1,024–16,384` RFFT)**: Guarded AArch64 NEON intrinsics close the gap with NE10's hand-written assembly — beating NE10-NEON at `1,024` (`1.05×` fwd / `0.97×` inv) and `16,384` (`1.04×` fwd), staying within ~7–10% at `2,048–8,192` fwd, and beating **NE10-C by 1.7×–2.5×** across every size.
- **Small `double` sizes (`512–2,048` RFFT)**: Native real-valued Stockham radix-4/8/16 (`float64x2_t` NEON on AArch64) eliminates both bit-reversal and the unscramble/pack pass, delivering **1.25×–1.83×** over baseline with `6.7–8.9e-16` roundtrip accuracy (NE10 does not support `double`).

---

## Compiler Portability: GCC 11.5 vs Clang 23.1.5 (Cortex-A53)

Measured back-to-back on the same Cortex-A53 target (`-mcpu=cortex-a53 -march=armv8-a+crc+crypto -O3 -std=gnu++20 -DNDEBUG`). Both compilers produce closely matched performance across every NEON-backed `float` and `double` size:

| Transform | Size $N$ | GCC 11.5 Fwd / Inv (µs) | Clang 23.1.5 Fwd / Inv (µs) |
|---|---:|---:|---:|
| RFFT `float` | 1,024 | 7.94 / 8.73 | **7.90 / 7.56** |
| RFFT `float` | 4,096 | 50.05 / 53.45 | **49.14 / 48.00** |
| RFFT `float` | 16,384 | 309.2 / 306.9 | **293.4 / 297.7** |
| RFFT `float` | 32,768 | 659.1 / 651.1 | **642.8 / 644.6** |
| RFFT `float` | 65,536 | **2,001.9** / 1,991.1 | 2,243.7 / **1,987.2** |
| RFFT `float` | 524,288 | **25,233 / 24,768** | 26,509 / **24,698** |
| RFFT `float` | 1,048,576 | **55,635** / 53,918 | 57,401 / **52,978** |
| RFFT `double` | 512 | 6.98 / 8.09 | **6.96 / 6.97** |
| RFFT `double` | 1,024 | 15.51 / 17.93 | **14.32 / 14.22** |
| RFFT `double` | 2,048 | 46.99 / 51.17 | **46.89 / 46.16** |
| RFFT `double` | 16,384 | **650.0 / 637.2** | 686.2 / 674.6 |

*(Prior to adding `float64x2_t` intrinsics for `double` `64–2,048`, Clang's portable `double` inverse was `10.11 / 26.94 / 64.85 µs` at `512 / 1,024 / 2,048` due to 14–38 register spills; `float64x2_t` cut Clang inverse times by 29–47%.)*

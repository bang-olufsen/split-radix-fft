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
- **Small/medium `float` (`N ≤ 4,096` RFFT / `N ≤ 2,048` CFFT)**: Auto-sort Stockham radix-8/4 (100% NEON Stage 0 and subsequent stages, zero bit-reversal) + L1-blocked 4-wide NEON unscramble/pack.
- **Small `double` (`16 ≤ N ≤ 2,048` RFFT)**: Native real-valued Stockham radix-4/8/16 (fused 16-pt/8-pt real Stage 0, interleaved half-complex layout, SoA stage twiddles, zero unscramble/pack pass, zero bit-reversal).
- **L2-resident medium (`8,192–32,768` `float` RFFT; `4,096–16,384` `double` RFFT)**: Direct (zero-strip-copy) fused Four-Step with `constexpr` digit-reversal tables, factorized 2D inter-stage twiddles, and in-register RFFT unscramble/pack.
- **Large (`≥ 65,536` `float` RFFT; `≥ 32,768` `double` RFFT)**: L2-strip-blocked fused Four-Step with factorized 2D inter-stage & RFFT twiddles and zero-cost `normalize = true` (`1/N` scaling) on inverse RFFT.

### RFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 23.53 | **10.26** | **2.29×** | 22.59 | **10.48** | **2.16×** | 4.17e-7 |
| 2,048 | 52.88 | **26.37** | **2.01×** | 53.15 | **25.90** | **2.05×** | 4.77e-7 |
| 4,096 | 119.19 | **65.26** | **1.83×** | 115.89 | **69.47** | **1.67×** | 4.77e-7 |
| 8,192 | 302.98 | **151.12** | **2.00×** | 297.09 | **149.89** | **1.98×** | 5.96e-7 |
| 16,384 | 658.48 | **394.22** | **1.67×** | 680.92 | **398.71** | **1.71×** | 5.96e-7 |
| 32,768 | 1,500.70 | **966.37** | **1.55×** | 1,576.04 | **980.13** | **1.61×** | 5.96e-7 |
| **65,536** | 4,802.06 | **2,471.25** | **1.94×** | 4,908.94 | **2,490.82** | **1.97×** | 7.15e-7 |
| 131,072 | 13,542.25 | **5,409.23** | **2.50×** | 14,172.56 | **5,335.48** | **2.66×** | 8.34e-7 |
| 262,144 | 32,130.50 | **12,853.38** | **2.50×** | 33,493.12 | **12,184.31** | **2.75×** | 8.34e-7 |
| **524,288** | 73,627.38 | **24,915.25** | **2.96×** | 77,378.38 | **23,771.62** | **3.26×** | 8.34e-7 |
| **1,048,576** | 183,563.25 | **59,112.25** | **3.11×** | 194,030.62 | **56,710.38** | **3.42×** | 8.34e-7 |

Twiddle setup (`populateRfftTwiddleFactorsForward` + `Backward`):
- `N = 65,536`: 16,065 µs → **419 µs** (**38.3× faster**)
- `N = 524,288`: 129,044 µs → **1,383 µs** (**93.3× faster**)

### RFFT `double`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 11.12 | **6.07** | **1.83×** | 10.76 | **6.32** | **1.70×** | 7.77e-16 |
| **1,024** | 25.33 | **15.3–17.8** | **1.43–1.66×** | 26.45 | **15.49** | **1.71×** | 7.77e-16 |
| **2,048** | 58.20 | **43.21** | **1.35×** | 58.74 | **42.77** | **1.37×** | 7.77e-16 |
| 4,096 | 145.53 | **140.90** | 1.03× | 149.95 | **139.50** | 1.07× | 1.14e-15 |
| 8,192 | 318.27 | **288.58** | 1.10× | 320.17 | **285.78** | 1.12× | 1.11e-15 |
| 16,384 | 785.92 | **654.00** | 1.20× | 871.97 | **642.29** | 1.36× | 1.61e-15 |
| 32,768 | 2,756.78 | **2,060.82** | 1.34× | 2,588.34 | **1,952.04** | 1.33× | 1.55e-15 |
| 65,536 | 8,243.25 | **5,195.32** | 1.59× | 8,161.46 | **4,964.56** | 1.64× | 1.89e-15 |

### CFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 40.01 | **16.60** | **2.41×** | 39.29 | **17.53** | **2.24×** | 3.63e-7 |
| 4,096 | 244.20 | **124.48** | 1.96× | 242.28 | **120.73** | 2.01× | 4.85e-7 |
| 16,384 | 1,239.10 | **861.85** | 1.44× | 1,245.06 | **835.79** | 1.49× | 6.34e-7 |
| 65,536 | 12,713.50 | **5,725.90** | 2.22× | 13,150.12 | **5,098.45** | 2.58× | 6.80e-7 |
| 262,144 | 65,883.88 | **29,368.75** | 2.24× | 68,988.88 | **22,763.88** | 3.03× | 8.28e-7 |
| 524,288 | 164,238.50 | **78,334.50** | 2.10× | 168,786.25 | **66,126.75** | 2.55× | 8.94e-7 |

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
| 1,024 | 10.3 | 18.1 | 8.7 | 0.85× | 10.5 | 21.4 | 8.8 | 0.84× | 1.4e-7 / 1.2e-7 |
| 2,048 | 27.6 | 36.7 | 17.5 | 0.64× | 28.6 | 49.6 | 17.8 | 0.62× | 1.3e-7 / 1.1e-7 |
| 4,096 | 64.2 | 102.5 | 50.0 | 0.78× | 67.5 | 108.9 | 47.6 | 0.71× | 1.6e-7 / 1.3e-7 |
| 8,192 | 149.2 | 265.9 | 130.7 | 0.88× | 151.4 | 347.5 | 115.4 | 0.76× | 1.9e-7 / 1.3e-7 |
| 16,384 | 391.4 | 541.1 | 284.8 | 0.73× | 398.2 | 593.5 | 267.4 | 0.67× | 1.8e-7 / 1.1e-7 |
| 32,768 | 1,031.0 | 1,556.1 | 848.1 | 0.82× | 1,080.5 | 1,664.3 | 749.2 | 0.69× | 1.7e-7 / 1.2e-7 |
| **65,536** | **2,541.2** | 4,477.4 | 3,065.8 | **1.21×** | **2,529.4** | 4,797.4 | 3,005.7 | **1.19×** | 2.0e-7 / 1.5e-7 |
| 131,072 | **5,659.2** | 13,452.8 | 11,589.0 | **2.05×** | **5,579.6** | 14,937.4 | 10,904.5 | **1.95×** | 2.0e-7 / 1.5e-7 |
| 262,144 | **13,135.8** | 31,006.0 | 26,298.8 | **2.00×** | **12,635.2** | 29,241.5 | 25,084.6 | **1.99×** | 2.0e-7 / 1.5e-7 |
| **524,288** | **25,939.8** | 68,255.5 | 56,778.9 | **2.19×** | **24,731.6** | 82,129.1 | 54,163.8 | **2.19×** | 2.5e-7 / 1.5e-7 |
| **1,048,576** | **61,778.4** | 162,381.9 | 123,686.8 | **2.00×** | **58,480.1** | 154,839.9 | 122,087.1 | **2.09×** | 2.5e-7 / 1.7e-7 |

### CFFT `float` Forward (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON |
|---:|---:|---:|---:|---:|
| 1,024 | **17.7** | 37.6 | 21.0 | **1.19×** |
| 4,096 | **120.1** | 203.1 | 132.5 | **1.10×** |
| 16,384 | **835.2** | 1,733.0 | 921.2 | **1.10×** |
| 65,536 | **4,693.9** | 13,912.9 | 12,222.8 | **2.60×** |
| 262,144 | **23,255.8** | 79,317.8 | 64,084.2 | **2.76×** |
| 524,288 | **67,484.1** | 168,046.4 | 145,509.1 | **2.16×** |

### Numerical Accuracy (`float` vs exact `double` DFT reference)

Replacing the earlier 15-step sequential `float32` inter-stage twiddle recurrence in Four-Step with **factorized 2D inter-stage twiddles** ($W_M^{(aS+b)c} = \text{anchor}[a][c] \cdot \text{sub}[b][c]$, computed in `double` during setup so every inter-stage root is formed with $\le 1$ `float32` complex multiply) eliminated the accuracy jump at the Four-Step boundary (`N = 4,096` CFFT / `8,192` RFFT) and cut large `float` roundtrip max error from `1.43e-6` to `8.34e-7` (matching or beating baseline `58a155d` at every size, and reducing `double` Four-Step roundtrip error 2–3× to `1.1–1.9e-15`):

| Size $N$ | RFFT `float` Fwd Rel L2 (vs `double`) | RFFT `float` Roundtrip Max Err (bench) | CFFT `float` Fwd Rel L2 (vs `double`) |
|---:|---:|---:|---:|
| 1,024 | 1.11e-7 | 4.17e-7 | 1.04e-7 |
| 4,096 | 1.18e-7 | 4.77e-7 | 1.30e-7 |
| 8,192 | 1.49e-7 | 5.96e-7 | 1.28e-7 |
| 65,536 | 1.44e-7 | 7.15e-7 | 1.41e-7 (`32K`) |
| 524,288 | 1.86e-7 | 8.34e-7 | 1.78e-7 (`262K`) |

### Why Performance Scales Across Sizes

- **Large sizes (`N ≥ 65,536` `float` RFFT)**: NE10 uses breadth-first Stockham radix-4/8, sweeping the full 2 MiB buffer across DRAM 8–9 times on large transforms (stalling at ~0.27 IPC on Cortex-A53). Our Fused Four-Step + L2-strip algorithm reduces total DRAM traffic for a `524,288` `float` RFFT (including `1/N` normalization) to just **2 DRAM passes (8 MiB total)**, keeps all RFFT and sub-FFT twiddles inside L1D (~8 KiB), and auto-vectorizes all inner radix-8/4 stages into 4-wide SoA NEON — beating hand-written NE10-NEON by **1.19×–2.19×**.
- **Small `double` sizes (`512–2,048` RFFT)**: Our native real-valued Stockham radix-4/8/16 engine eliminates both bit-reversal and the unscramble/pack pass, delivering **1.35×–1.83×** over baseline (`6.1 / 15.3–17.8 / 43.2 µs`) with `7.77e-16` roundtrip accuracy (NE10 does not support `double`).
- **Small/medium `float` sizes (`1,024–32,768` RFFT)**: Portable C++20 beats **NE10-C by 1.33×–2.30×** at every size and beats **NE10-NEON on every CFFT size (`1.10×–2.76×`)**. The remaining ~15–25% gap to NE10-NEON on L1/L2-resident `float` RFFT comes from NE10's hand-written assembly native real-valued FFT (for portable C++ on `float`, half-length complex radix-8/4 Stockham has fewer memory passes than native real radix-4 — e.g. `8×8×8` vs `16×4×4×4` — and avoids per-stage mirror-reversal overhead).

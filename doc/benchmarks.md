# Benchmarks

All measurements below were captured on an **i.MX8M ARM Cortex-A53** target (1.5 GHz, 32 KiB 4-way L1D, 512 KiB 16-way L2, 64 B cache lines) compiled with **GCC 11.5.0** using:

```bash
aarch64-linux-gnu-g++ -mcpu=cortex-a53 -march=armv8-a+crc+crypto -O3 -std=gnu++20 -DNDEBUG
```

Times are median µs over 5 steady-state batches (lower is better).

---

## Baseline vs Optimized Portable C++20 (Fused Four-Step + L2 Strip Blocking + Radix-8/4)

Baseline is commit `58a155d` (recursive split-radix `transformRecursion`).
"Four-Step" is commit `b5dee0c`; "Fused" adds fused RFFT unscramble/pack into Four-Step Step 2/Step 1 with L1-resident factorized 2D RFFT twiddles and zero-cost `normalize = true` (`1/N` scaling) on inverse RFFT.

### RFFT `float`

| Size $N$ | Baseline Fwd (µs) | Fused Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Fused Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 23.53 | **13.36** | 1.76× | 22.59 | **13.63** | 1.66× | 4.17e-7 |
| 2,048 | 52.88 | **31.62** | 1.67× | 53.15 | **31.91** | 1.67× | 4.77e-7 |
| 4,096 | 119.19 | **70.94** | 1.68× | 115.89 | **70.88** | 1.63× | 4.77e-7 |
| 8,192 | 302.98 | **173.69** | 1.74× | 297.09 | **173.13** | 1.72× | 8.94e-7 |
| 16,384 | 658.48 | **442.74** | 1.49× | 680.92 | **450.09** | 1.51× | 9.54e-7 |
| 32,768 | 1,500.70 | **1,137.48** | 1.32× | 1,576.04 | **1,166.31** | 1.35× | 1.01e-6 |
| **65,536** | 4,802.06 | **2,415.48** | **1.99×** | 4,908.94 | **2,383.26** | **2.06×** | 1.07e-6 |
| 131,072 | 13,542.25 | **5,350.85** | 2.53× | 14,172.56 | **5,514.90** | 2.57× | 1.31e-6 |
| 262,144 | 32,130.50 | **12,669.62** | 2.54× | 33,493.12 | **12,123.56** | 2.76× | 1.31e-6 |
| **524,288** | 73,627.38 | **24,761.00** | **2.97×** | 77,378.38 | **23,784.62** | **3.25×** | 1.43e-6 |
| **1,048,576** | 183,563.25 | **57,384.62** | **3.20×** | 194,030.62 | **55,775.12** | **3.48×** | 1.31e-6 |

Twiddle setup (`populateRfftTwiddleFactorsForward` + `Backward`):
- `N = 65,536`: 16,065 µs → **670 µs** (**24.0× faster**)
- `N = 524,288`: 129,044 µs → **4,449 µs** (**29.0× faster**)

### RFFT `double`

| Size $N$ | Baseline Fwd (µs) | Fused Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Fused Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 11.12 | **7.40** | 1.50× | 10.76 | **7.27** | 1.48× | 8.88e-16 |
| **1,024** | 25.33 | **16.36** | **1.55×** | 26.45 | **16.40** | **1.61×** | 1.22e-15 |
| **2,048** | 58.20 | **44.70** | **1.30×** | 58.74 | **44.58** | **1.32×** | 2.66e-15 |
| 4,096 | 145.53 | **119.98** | 1.21× | 149.95 | **108.74** | 1.38× | 3.32e-15 |
| 8,192 | 318.27 | **289.21** | 1.10× | 320.17 | **294.92** | 1.09× | 3.44e-15 |
| 16,384 | 785.92 | **662.35** | 1.19× | 871.97 | **703.23** | 1.24× | 1.29e-14 |
| 32,768 | 2,756.78 | **1,915.74** | 1.44× | 2,588.34 | **1,806.53** | 1.43× | 3.11e-15 |
| 65,536 | 8,243.25 | **4,910.45** | 1.68× | 8,161.46 | **4,713.31** | 1.73× | 3.77e-15 |

### CFFT `float`

| Size $N$ | Baseline Fwd (µs) | Optimized Fwd (µs) | Fwd Speedup | Baseline Inv (µs) | Optimized Inv (µs) | Inv Speedup | Roundtrip Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 40.01 | **19.79** | 2.02× | 39.29 | **19.80** | 1.98× | 3.63e-7 |
| 4,096 | 244.20 | **126.58** | 1.93× | 242.28 | **121.83** | 1.99× | 8.37e-7 |
| 16,384 | 1,239.10 | **905.67** | 1.37× | 1,245.06 | **920.72** | 1.35× | 1.07e-6 |
| 65,536 | 12,713.50 | **5,865.65** | 2.17× | 13,150.12 | **4,971.52** | 2.65× | 9.42e-7 |
| 262,144 | 65,883.88 | **29,583.00** | 2.23× | 68,988.88 | **23,019.38** | 3.00× | 1.39e-6 |
| 524,288 | 164,238.50 | **80,527.75** | 2.04× | 168,786.25 | **68,722.50** | 2.46× | 1.32e-6 |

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
| 1,024 | 13.7 | 17.7 | 8.4 | 0.61× | 13.5 | 21.1 | 8.5 | 0.63× | 1.4e-7 / 1.2e-7 |
| 2,048 | 31.7 | 36.4 | 17.7 | 0.56× | 31.5 | 49.4 | 17.8 | 0.56× | 1.3e-7 / 1.1e-7 |
| 4,096 | 70.0 | 96.1 | 47.7 | 0.68× | 75.6 | 108.7 | 46.8 | 0.62× | 1.6e-7 / 1.3e-7 |
| 8,192 | 172.7 | 213.1 | 115.0 | 0.67× | 173.7 | 284.7 | 110.8 | 0.64× | 2.6e-7 / 1.3e-7 |
| 16,384 | 442.2 | 523.1 | 265.6 | 0.60× | 444.0 | 569.8 | 258.7 | 0.58× | 2.5e-7 / 1.1e-7 |
| 32,768 | 1,059.0 | 1,392.3 | 740.5 | 0.70× | 1,167.3 | 1,638.9 | 690.5 | 0.59× | 2.5e-7 / 1.2e-7 |
| **65,536** | **2,392.9** | 4,769.6 | 2,764.6 | **1.16×** | **2,359.8** | 4,746.2 | 2,898.2 | **1.23×** | 2.4e-7 / 1.5e-7 |
| 131,072 | **5,469.6** | 13,355.7 | 11,596.2 | **2.12×** | **5,464.6** | 14,832.5 | 10,881.7 | **1.99×** | 2.6e-7 / 1.5e-7 |
| 262,144 | **13,180.1** | 31,127.5 | 26,152.2 | **1.98×** | **12,228.1** | 29,197.0 | 25,316.4 | **2.07×** | 2.7e-7 / 1.5e-7 |
| **524,288** | **25,576.5** | 65,948.2 | 55,869.2 | **2.18×** | **23,893.5** | 84,047.8 | 54,259.5 | **2.27×** | 2.9e-7 / 1.5e-7 |
| **1,048,576** | **60,763.6** | 161,408.8 | 122,707.6 | **2.02×** | **55,847.6** | 154,294.8 | 117,747.1 | **2.11×** | 2.8e-7 / 1.7e-7 |

### CFFT `float` Forward (µs)

| Size $N$ | SR Fwd | NE10-C Fwd | NE10-NEON Fwd | SR vs NEON |
|---:|---:|---:|---:|---:|
| 1,024 | **20.0** | 35.0 | 20.2 | **1.01×** |
| 4,096 | **121.5** | 213.3 | 132.4 | **1.09×** |
| 16,384 | **825.7** | 1,685.0 | 857.3 | **1.04×** |
| 65,536 | **4,646.9** | 13,984.0 | 12,230.2 | **2.63×** |
| 262,144 | **22,445.6** | 74,441.0 | 65,596.8 | **2.92×** |
| 524,288 | **65,806.6** | 171,091.6 | 140,247.2 | **2.13×** |

### Why Fused Four-Step Beats NE10-NEON by >2× on Large Sizes

NE10 uses breadth-first Stockham radix-4/8, sweeping the full 2 MiB buffer across DRAM 8–9 times on large transforms (stalling at ~0.27 IPC on Cortex-A53). Our Fused Four-Step + L2-strip algorithm reduces total DRAM traffic for a `524,288` `float` RFFT (including `1/N` normalization) to just **2 DRAM passes (8 MiB total)**, keeps all RFFT and sub-FFT twiddles inside L1D (~8 KiB), and auto-vectorizes all inner radix-8/4 stages into 4-wide SoA NEON.

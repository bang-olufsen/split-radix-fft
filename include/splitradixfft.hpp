/*
 * MIT License
 *
 * Copyright (c) 2023 [Your Name]
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * ==============================================================================
 *
 * splitradixfft.hpp
 * Portable, allocation-free 1D real & complex power-of-2 FFT library.
 * Uses an L1-resident mixed radix-8/4 engine for small/medium transforms and
 * a cache-blocked Four-Step (Bailey's) SoA-vectorized algorithm for large
 * transforms.
 *
 * ==============================================================================
 */

#pragma once
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define SRFFT_USE_AARCH64_NEON 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SRFFT_NOINLINE __attribute__((noinline))
#define SRFFT_PREFETCH_R(addr) __builtin_prefetch((addr), 0, 0)
#define SRFFT_PREFETCH_W(addr) __builtin_prefetch((addr), 1, 0)
#else
#define SRFFT_NOINLINE
#define SRFFT_PREFETCH_R(addr) ((void)0)
#define SRFFT_PREFETCH_W(addr) ((void)0)
#endif

namespace splitradixfft {
/*
 * ==============================================================================
 *
 * Internal API
 * We split the library in an internal part and an external part in order to
 * separate the implementation from the interface.
 *
 * ==============================================================================
 */
namespace internal {

constexpr double kPi = 3.141592653589793238462643383279502884;

#if defined(SRFFT_USE_AARCH64_NEON)
inline float32x4_t neonRev4(float32x4_t v) noexcept
{
    v = vrev64q_f32(v);
    return vextq_f32(v, v, 2);
}

inline void neonTranspose4x4(float32x4_t& r0, float32x4_t& r1,
                             float32x4_t& r2, float32x4_t& r3) noexcept
{
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    r0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    r3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

inline void neonStore4x4Strided(float* __restrict dst, std::size_t stride,
                                float32x4_t r0, float32x4_t r1,
                                float32x4_t r2, float32x4_t r3) noexcept
{
    neonTranspose4x4(r0, r1, r2, r3);
    vst1q_f32(dst, r0);
    vst1q_f32(dst + stride, r1);
    vst1q_f32(dst + 2 * stride, r2);
    vst1q_f32(dst + 3 * stride, r3);
}

inline void neonLoad4x4Strided(const float* __restrict src, std::size_t stride,
                               float32x4_t& r0, float32x4_t& r1,
                               float32x4_t& r2, float32x4_t& r3) noexcept
{
    r0 = vld1q_f32(src);
    r1 = vld1q_f32(src + stride);
    r2 = vld1q_f32(src + 2 * stride);
    r3 = vld1q_f32(src + 3 * stride);
    neonTranspose4x4(r0, r1, r2, r3);
}
#endif

template <typename T>
constexpr T invSqrt2 = static_cast<T>(0.707106781186547524400844362104849039);

template <typename T>
constexpr T cosPi8 = static_cast<T>(0.9238795325112867561281831893967882868);

template <typename T>
constexpr T sinPi8 = static_cast<T>(0.3826834323650897717284599840303988668);

template <typename T>
constexpr T sqrt2 = static_cast<T>(1.414213562373095048801688724209698079);

// SIMD tile lane width: 32 bytes per Vec<T> (2 x 128-bit NEON registers)
template <typename T>
constexpr int kSimdWidth = (sizeof(T) == 4) ? 4 : 2;

// Complex FFT size threshold at which Four-Step cache blocking kicks in.
// Chosen for Cortex-A53's 32 KiB L1D cache:
//   float : M <= 2048 (16 KiB) stays L1-resident; M >= 4096 uses Four-Step.
//   double: M <= 2048 (32 KiB) stays L1-resident; M >= 4096 uses Four-Step.
template <typename T>
constexpr std::size_t kFourStepMinN = 4096;

constexpr std::size_t kFourStepMaxSubN = 1024;
constexpr std::size_t kFourStepMaxN = kFourStepMaxSubN * kFourStepMaxSubN;
constexpr std::size_t kPrefetchRows = 8;

constexpr std::size_t fourStepAnchorStep(std::size_t R) noexcept
{
    if (R <= 64) {
        return 8;
    }
    if (R <= 256) {
        return 16;
    }
    return 32;
}

template <typename T>
struct alignas(16) Vec {
    static constexpr int W = kSimdWidth<T>;
    T re[W];
    T im[W];
};

constexpr unsigned log2Pow2(std::size_t n) noexcept
{
    unsigned e = 0;
    while (n > 1) {
        n >>= 1;
        ++e;
    }
    return e;
}

struct RadixPlan {
    int numStages = 0;
    int radices[8] = {};
};

constexpr RadixPlan makeRadixPlan(std::size_t n) noexcept
{
    RadixPlan plan;
    unsigned e = log2Pow2(n);
    while (e > 0) {
        if (e == 2) {
            plan.radices[plan.numStages++] = 4;
            e -= 2;
        } else if (e == 4) {
            plan.radices[plan.numStages++] = 4;
            plan.radices[plan.numStages++] = 4;
            e -= 4;
        } else if (e == 1) {
            plan.radices[plan.numStages++] = 2;
            e -= 1;
        } else {
            plan.radices[plan.numStages++] = 8;
            e -= 3;
        }
    }
    return plan;
}

inline void chooseFourStepFactors(std::size_t n, std::size_t& R,
                                  std::size_t& C) noexcept
{
    const unsigned e = log2Pow2(n);
    const unsigned eR = e / 2;
    const unsigned eC = e - eR;
    R = std::size_t(1) << eR;
    C = std::size_t(1) << eC;
}

constexpr void buildDigitRevPerm(const RadixPlan& plan, std::size_t n,
                                 std::uint16_t* perm) noexcept
{
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t v = i;
        std::size_t p = 0;
        for (int s = plan.numStages - 1; s >= 0; --s) {
            const unsigned bits =
                (plan.radices[s] == 8) ? 3u : (plan.radices[s] == 4) ? 2u : 1u;
            p = (p << bits) | (v & ((std::size_t(1) << bits) - 1));
            v >>= bits;
        }
        perm[i] = static_cast<std::uint16_t>(p);
    }
}

template <std::size_t N>
struct DigitRevTable {
    std::uint16_t perm[N]{};
    constexpr DigitRevTable() noexcept
    {
        const RadixPlan plan = makeRadixPlan(N);
        buildDigitRevPerm(plan, N, perm);
    }
};

inline const std::uint16_t* getDigitRevPerm(std::size_t n) noexcept
{
    static constexpr DigitRevTable<16> kPerm16{};
    static constexpr DigitRevTable<32> kPerm32{};
    static constexpr DigitRevTable<64> kPerm64{};
    static constexpr DigitRevTable<128> kPerm128{};
    static constexpr DigitRevTable<256> kPerm256{};
    static constexpr DigitRevTable<512> kPerm512{};
    static constexpr DigitRevTable<1024> kPerm1024{};
    switch (n) {
    case 16:
        return kPerm16.perm;
    case 32:
        return kPerm32.perm;
    case 64:
        return kPerm64.perm;
    case 128:
        return kPerm128.perm;
    case 256:
        return kPerm256.perm;
    case 512:
        return kPerm512.perm;
    case 1024:
        return kPerm1024.perm;
    default:
        return kPerm16.perm;
    }
}

constexpr std::size_t revUpperDigits(const RadixPlan& plan,
                                     std::size_t j) noexcept
{
    std::size_t v = j;
    std::size_t out = 0;
    for (int s = 1; s < plan.numStages; ++s) {
        const unsigned bits =
            (plan.radices[s] == 8) ? 3u : (plan.radices[s] == 4) ? 2u : 1u;
        out = (out << bits) | (v & ((std::size_t(1) << bits) - 1));
        v >>= bits;
    }
    return out;
}

template <std::size_t N>
struct RevUpperTable {
    static constexpr RadixPlan kPlan = makeRadixPlan(N);
    static constexpr std::size_t kBlocks =
        N / static_cast<std::size_t>(kPlan.radices[0]);
    std::uint16_t idx[kBlocks]{};
    constexpr RevUpperTable() noexcept
    {
        for (std::size_t j = 0; j < kBlocks; ++j) {
            idx[j] = static_cast<std::uint16_t>(revUpperDigits(kPlan, j));
        }
    }
};

inline const std::uint16_t* getRevUpperTable(std::size_t n) noexcept
{
    static constexpr RevUpperTable<16> kT16{};
    static constexpr RevUpperTable<32> kT32{};
    static constexpr RevUpperTable<64> kT64{};
    static constexpr RevUpperTable<128> kT128{};
    static constexpr RevUpperTable<256> kT256{};
    static constexpr RevUpperTable<512> kT512{};
    static constexpr RevUpperTable<1024> kT1024{};
    static constexpr RevUpperTable<2048> kT2048{};
    switch (n) {
    case 16:
        return kT16.idx;
    case 32:
        return kT32.idx;
    case 64:
        return kT64.idx;
    case 128:
        return kT128.idx;
    case 256:
        return kT256.idx;
    case 512:
        return kT512.idx;
    case 1024:
        return kT1024.idx;
    case 2048:
        return kT2048.idx;
    default:
        return nullptr;
    }
}

// =============================================================================
// Scalar & complex helpers (for base cases and fallback)
// =============================================================================

template <typename T>
inline std::complex<T> cmul(std::complex<T> a, std::complex<T> b) noexcept
{
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}

template <typename T>
inline std::complex<T> cmulConj(std::complex<T> a, std::complex<T> b) noexcept
{
    return {a.real() * b.real() + a.imag() * b.imag(),
            a.imag() * b.real() - a.real() * b.imag()};
}

template <typename C, bool F>
inline C rot90(C input) noexcept
{
    return F ? C(-input.imag(), input.real()) : C(input.imag(), -input.real());
}

template <typename T, typename C, bool F>
inline C rot45(C input) noexcept
{
    return F ? C((input.real() - input.imag()) * invSqrt2<T>,
                 (input.real() + input.imag()) * invSqrt2<T>)
             : C((input.real() + input.imag()) * invSqrt2<T>,
                 (-input.real() + input.imag()) * invSqrt2<T>);
}

template <typename T, typename C, bool F>
inline C rot135(C input) noexcept
{
    return F ? C((-input.real() - input.imag()) * invSqrt2<T>,
                 (input.real() - input.imag()) * invSqrt2<T>)
             : C((-input.real() + input.imag()) * invSqrt2<T>,
                 (-input.real() - input.imag()) * invSqrt2<T>);
}

// =============================================================================
// Twiddle Table Population (Opaque Internal Layouts)
// =============================================================================

// Populates branch-contiguous SoA twiddles for an iterative radix-8/4/2 plan:
// For each stage s >= 1 with radix r and sub-size m:
//   For each branch b = 1 .. r - 1:
//     tw_re[0..m-1], tw_im[0..m-1] for W_{r*m}^{b*k}
// Returns total number of T scalars written: 2 * (n - plan.radices[0]).
template <typename T>
std::size_t populateRadixPlanTwiddles(T* tw, std::size_t n,
                                      bool inverseTransform) noexcept
{
    if (n <= 8) {
        return 0;
    }
    const RadixPlan plan = makeRadixPlan(n);
    const double sign = inverseTransform ? 1.0 : -1.0;
    std::size_t offset = 0;
    std::size_t m = static_cast<std::size_t>(plan.radices[0]);

    for (int s = 1; s < plan.numStages; ++s) {
        const std::size_t r = static_cast<std::size_t>(plan.radices[s]);
        const std::size_t step = m * r;
        const double baseAngle = sign * 2.0 * kPi / static_cast<double>(step);

        for (std::size_t b = 1; b < r; ++b) {
            T* twRe = tw + offset;
            T* twIm = tw + offset + m;
            offset += 2 * m;

            const double bAngle = baseAngle * static_cast<double>(b);
            for (std::size_t k = 0; k < m; ++k) {
                const double ang = bAngle * static_cast<double>(k);
                twRe[k] = static_cast<T>(std::cos(ang));
                twIm[k] = static_cast<T>(std::sin(ang));
            }
        }
        m = step;
    }
    return offset;
}

template <typename T>
void populateFourStepCfftTwiddles(T* tw, std::size_t nfft,
                                  bool inverseTransform) noexcept
{
    const double sign = inverseTransform ? 1.0 : -1.0;
    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(nfft, R, C);

    std::size_t off = populateRadixPlanTwiddles<T>(tw, R, inverseTransform);
    off += populateRadixPlanTwiddles<T>(tw + off, C, inverseTransform);

    const double twoPiOverN = sign * 2.0 * kPi / static_cast<double>(nfft);
    const std::size_t S = fourStepAnchorStep(R);

    // Factorized 2D inter-stage twiddles: W_N^{(a*S + b)*c} = anchor[a][c] * sub[b][c]
    // Every twiddle is formed with <= 1 complex multiply from exact double-precision
    // angles (eliminating sequential recurrence drift) while using only O(sqrt(R)*C) memory.
    T* subBuf = tw + off;
    const std::size_t numAnchors = (R > S) ? (R / S - 1) : 0;
    T* anchorBuf = subBuf + (S - 1) * (2 * C);

    if constexpr (sizeof(T) == 4) {
        for (std::size_t c = 0; c < C; ++c) {
            const double ang = twoPiOverN * static_cast<double>(c);
            const double stepR = std::cos(ang);
            const double stepI = std::sin(ang);
            double curR = stepR;
            double curI = stepI;
            for (std::size_t b = 1; b < S; ++b) {
                T* sRe = subBuf + (b - 1) * (2 * C);
                T* sIm = sRe + C;
                sRe[c] = static_cast<T>(curR);
                sIm[c] = static_cast<T>(curI);
                const double nr = curR * stepR - curI * stepI;
                const double ni = curR * stepI + curI * stepR;
                curR = nr;
                curI = ni;
            }
            if (numAnchors > 0) {
                const double aAng = twoPiOverN * static_cast<double>(S * c);
                const double aStepR = std::cos(aAng);
                const double aStepI = std::sin(aAng);
                double aR = aStepR;
                double aI = aStepI;
                for (std::size_t a = 0; a < numAnchors; ++a) {
                    T* aRe = anchorBuf + a * (2 * C);
                    T* aIm = aRe + C;
                    aRe[c] = static_cast<T>(aR);
                    aIm[c] = static_cast<T>(aI);
                    const double nr = aR * aStepR - aI * aStepI;
                    const double ni = aR * aStepI + aI * aStepR;
                    aR = nr;
                    aI = ni;
                }
            }
        }
    } else {
        for (std::size_t b = 1; b < S; ++b) {
            T* sRe = subBuf + (b - 1) * (2 * C);
            T* sIm = sRe + C;
            for (std::size_t c = 0; c < C; ++c) {
                const std::size_t idx = (b * c) & (nfft - 1);
                const double ang = twoPiOverN * static_cast<double>(idx);
                sRe[c] = static_cast<T>(std::cos(ang));
                sIm[c] = static_cast<T>(std::sin(ang));
            }
        }
        for (std::size_t a = 0; a < numAnchors; ++a) {
            const std::size_t k1 = (a + 1) * S;
            T* aRe = anchorBuf + a * (2 * C);
            T* aIm = aRe + C;
            for (std::size_t c = 0; c < C; ++c) {
                const std::size_t idx = (k1 * c) & (nfft - 1);
                const double ang = twoPiOverN * static_cast<double>(idx);
                aRe[c] = static_cast<T>(std::cos(ang));
                aIm[c] = static_cast<T>(std::sin(ang));
            }
        }
    }
}

// Populates opaque CFFT twiddles for size nfft into buffer of nfft complex<T>
// (= 2 * nfft scalars of T).
template <typename T>
void populateCfftTwiddles(std::complex<T>* twiddleFactors, std::size_t nfft,
                          bool inverseTransform) noexcept
{
    T* tw = reinterpret_cast<T*>(twiddleFactors);
    const double sign = inverseTransform ? 1.0 : -1.0;

    if (nfft <= 8) {
        return;
    }

    if (nfft < kFourStepMinN<T>) {
        populateRadixPlanTwiddles<T>(tw, nfft, inverseTransform);
        return;
    }

    if (nfft <= kFourStepMaxN) {
        populateFourStepCfftTwiddles<T>(tw, nfft, inverseTransform);
        return;
    }

    // Fallback for gigantic sizes (N > 1048576): standard W_N^k table
    const double twoPiOverN = sign * 2.0 * kPi / static_cast<double>(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        const double ang = twoPiOverN * static_cast<double>(i);
        tw[2 * i + 0] = static_cast<T>(std::cos(ang));
        tw[2 * i + 1] = static_cast<T>(std::sin(ang));
    }
}

// Minimum inner CFFT size M = nfft/2 at which fused Four-Step RFFT is used.
//   float : M <= 2048 (RFFT <= 4096) uses Stockham radix-8/4; M >= 4096 uses fused Four-Step.
//   double: M <= 1024 (RFFT <= 2048) uses in-place L1 radix-8/4; M >= 2048 uses fused Four-Step.
template <typename T>
constexpr std::size_t kL2BlockedMinN = (sizeof(T) == 4) ? 4096 : 2048;

// Minimum inner CFFT size M = nfft/2 at which L2 strip blocking (via scratch)
// is used inside Four-Step; below this (M <= 16384 float / 8192 double, <= 128 KiB),
// arrays fit in L2 and direct stack-tile fused Four-Step avoids strip-copy overhead.
template <typename T>
constexpr std::size_t kL2StripMinN = (sizeof(T) == 4) ? 32768 : 16384;

// Populates opaque twiddles for the native real-valued Stockham radix-4/8/16 FFT
// of length nfft >= 16. Each radix-4 stage at sub-size m = r0, 4*r0, ..., nfft/4
// stores SoA W_{4m}^{±b*k} (w1r, w1i, w2r, w2i, w3r, w3i; each length m/2) at
// offset (m - r0), using only (nfft - r0) scalars (< nfft/2 complex).
template <typename T>
void populateNativeRfftTwiddles(T* tw, std::size_t nfft,
                                bool inverseTransform) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : ((e >= 6u) ? 16 : 4);
    const double sign = inverseTransform ? 1.0 : -1.0;

    for (std::size_t m = r0; m < nfft; m *= 4) {
        const std::size_t halfM = m / 2;
        const std::size_t step = 4 * m;
        const double baseAngle = sign * 2.0 * kPi / static_cast<double>(step);
        T* stageTw = tw + (m - r0);

        for (std::size_t b = 1; b <= 3; ++b) {
            T* wbRe = stageTw + (2 * (b - 1)) * halfM;
            T* wbIm = stageTw + (2 * (b - 1) + 1) * halfM;
            const double bAngle = baseAngle * static_cast<double>(b);
            for (std::size_t k = 0; k < halfM; ++k) {
                const double ang = bAngle * static_cast<double>(k);
                wbRe[k] = static_cast<T>(std::cos(ang));
                wbIm[k] = static_cast<T>(std::sin(ang));
            }
        }
    }
}

// Use native real-valued Stockham radix-4/8/16 FFT for:
//   - double small/medium RFFTs (16 <= N <= 2048): eliminates bit-reversal &
//     unscramble/pack passes (10-20% faster, ~3x lower error).
//   - float small/medium RFFTs on AArch64 NEON (64 <= N <= 4096): register-only
//     4-wide NEON with hoisted StageM16 twiddles & zero scalar tail.
template <typename T>
constexpr bool useNativeRfft(std::size_t nfft) noexcept
{
#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        return (nfft >= 64) && (nfft / 2 < kL2BlockedMinN<T>);
    }
#endif
    return (sizeof(T) == 8) && (nfft >= 16) && (nfft / 2 < kL2BlockedMinN<T>);
}

// Populates opaque RFFT twiddles for real FFT size nfft = 2 * M:
//   - For double small/medium native real FFT (16 <= nfft <= 2048):
//       Compact native real Stockham radix-4/8/16 twiddles (<= nfft/2 complex).
//   - For large fused Four-Step (kL2BlockedMinN <= M <= kFourStepMaxN):
//       [0..M-1]: Four-Step CFFT twiddles; [M..]: <= 8 KiB factorized 2D RFFT twiddles.
//   - Otherwise (float <= 4096, nfft <= 8, or M > kFourStepMaxN):
//       [0..M-1]: CFFT twiddles; [M..]: flat SoA unscramble/pack twiddles W_{nfft}^k.
template <typename T>
void populateRfftTwiddles(std::complex<T>* twiddleFactors,
                          const std::size_t nfft,
                          bool inverseTransform) noexcept
{
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

    if (useNativeRfft<T>(nfft)) {
        populateNativeRfftTwiddles<T>(reinterpret_cast<T*>(twiddleFactors),
                                      nfft, inverseTransform);
        return;
    }

    if (halfN >= kL2BlockedMinN<T> && halfN <= kFourStepMaxN) {
        populateFourStepCfftTwiddles<T>(reinterpret_cast<T*>(twiddleFactors),
                                        halfN, inverseTransform);

        if (quarterN == 0) {
            return;
        }
        T* rfftTw = reinterpret_cast<T*>(twiddleFactors + halfN);
        const double sign = inverseTransform ? 1.0 : -1.0;

        std::size_t R = 0;
        std::size_t C = 0;
        chooseFourStepFactors(halfN, R, C);
        const std::size_t numRows = inverseTransform ? R : C;
        const std::size_t numCols = inverseTransform ? C : R;

        T* rowRe = rfftTw;
        T* rowIm = rowRe + numRows;
        T* colRe = rowIm + numRows;
        T* colIm = colRe + numCols;

        const double dRow = sign * kPi / static_cast<double>(numRows);
        for (std::size_t r = 0; r < numRows; ++r) {
            const double ang = dRow * static_cast<double>(r);
            rowRe[r] = static_cast<T>(std::cos(ang));
            rowIm[r] = static_cast<T>(std::sin(ang));
        }

        const double dCol = sign * 2.0 * kPi / static_cast<double>(nfft);
        for (std::size_t c = 0; c < numCols; ++c) {
            const double ang = dCol * static_cast<double>(c);
            colRe[c] = static_cast<T>(std::cos(ang));
            colIm[c] = static_cast<T>(std::sin(ang));
        }
        return;
    }

    if (halfN < kL2BlockedMinN<T>) {
        // RFFT small/medium path uses Stockham radix-8/4 (needs radix-plan twiddles)
        populateRadixPlanTwiddles<T>(reinterpret_cast<T*>(twiddleFactors),
                                     halfN, inverseTransform);
    } else {
        populateCfftTwiddles<T>(twiddleFactors, halfN, inverseTransform);
    }

    if (quarterN == 0) {
        return;
    }

    T* rfftTw = reinterpret_cast<T*>(twiddleFactors + halfN);
    const double sign = inverseTransform ? 1.0 : -1.0;

    T* twRe = rfftTw;
    T* twIm = rfftTw + quarterN;

    const double dTheta = sign * 2.0 * kPi / static_cast<double>(nfft);
    const double stepR = std::cos(dTheta);
    const double stepI = std::sin(dTheta);

    constexpr std::size_t kAnchor = 256;
    for (std::size_t base = 0; base < quarterN; base += kAnchor) {
        const double ang = dTheta * static_cast<double>(base);
        double cr = std::cos(ang);
        double ci = std::sin(ang);
        const std::size_t end =
            (base + kAnchor < quarterN) ? (base + kAnchor) : quarterN;
        for (std::size_t k = base; k < end; ++k) {
            twRe[k] = static_cast<T>(cr);
            twIm[k] = static_cast<T>(ci);
            const double nr = cr * stepR - ci * stepI;
            const double ni = cr * stepI + ci * stepR;
            cr = nr;
            ci = ni;
        }
    }
}

// =============================================================================
// Small Base Cases (N = 1, 2, 4, 8) Operating Directly on Raw T* Pairs
// =============================================================================

template <typename T, bool F>
inline void cfftBase1(const T* __restrict in, T* __restrict out) noexcept
{
    out[0] = in[0];
    out[1] = in[1];
}

template <typename T, bool F>
inline void cfftBase2(const T* __restrict in, T* __restrict out) noexcept
{
    const T r0 = in[0], i0 = in[1];
    const T r1 = in[2], i1 = in[3];
    out[0] = r0 + r1;
    out[1] = i0 + i1;
    out[2] = r0 - r1;
    out[3] = i0 - i1;
}

template <typename T, bool F>
inline void cfftBase4(const T* __restrict in, T* __restrict out) noexcept
{
    const T r0 = in[0], i0 = in[1];
    const T r1 = in[2], i1 = in[3];
    const T r2 = in[4], i2 = in[5];
    const T r3 = in[6], i3 = in[7];

    const T a0r = r0 + r2, a0i = i0 + i2;
    const T a1r = r0 - r2, a1i = i0 - i2;
    const T b0r = r1 + r3, b0i = i1 + i3;
    const T d1r = r1 - r3, d1i = i1 - i3;
    const T b1r = F ? -d1i : d1i;
    const T b1i = F ? d1r : -d1r;

    out[0] = a0r + b0r;
    out[1] = a0i + b0i;
    out[2] = a1r + b1r;
    out[3] = a1i + b1i;
    out[4] = a0r - b0r;
    out[5] = a0i - b0i;
    out[6] = a1r - b1r;
    out[7] = a1i - b1i;
}

template <typename T, bool F>
inline void cfftBase8(const T* __restrict in, T* __restrict out) noexcept
{
    const T r0 = in[0], i0 = in[1];
    const T r1 = in[2], i1 = in[3];
    const T r2 = in[4], i2 = in[5];
    const T r3 = in[6], i3 = in[7];
    const T r4 = in[8], i4 = in[9];
    const T r5 = in[10], i5 = in[11];
    const T r6 = in[12], i6 = in[13];
    const T r7 = in[14], i7 = in[15];

    const T s0r = r0 + r4, s0i = i0 + i4;
    const T d0r = r0 - r4, d0i = i0 - i4;
    const T s1r = r1 + r5, s1i = i1 + i5;
    const T d1r = r1 - r5, d1i = i1 - i5;
    const T s2r = r2 + r6, s2i = i2 + i6;
    const T d2r = r2 - r6, d2i = i2 - i6;
    const T s3r = r3 + r7, s3i = i3 + i7;
    const T d3r = r3 - r7, d3i = i3 - i7;

    const T e0r = s0r + s2r, e0i = s0i + s2i;
    const T e1r = s0r - s2r, e1i = s0i - s2i;
    const T e2r = s1r + s3r, e2i = s1i + s3i;
    const T esr = s1r - s3r, esi = s1i - s3i;
    const T e3r = F ? -esi : esi;
    const T e3i = F ? esr : -esr;

    out[0] = e0r + e2r;
    out[1] = e0i + e2i;
    out[8] = e0r - e2r;
    out[9] = e0i - e2i;
    out[4] = e1r + e3r;
    out[5] = e1i + e3i;
    out[12] = e1r - e3r;
    out[13] = e1i - e3i;

    constexpr T c = invSqrt2<T>;
    const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
    const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
    const T t2r = F ? -d2i : d2i;
    const T t2i = F ? d2r : -d2r;
    const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
    const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

    const T o0r = d0r + t2r, o0i = d0i + t2i;
    const T o1r = d0r - t2r, o1i = d0i - t2i;
    const T o2r = t1r + t3r, o2i = t1i + t3i;
    const T osr = t1r - t3r, osi = t1i - t3i;
    const T o3r = F ? -osi : osi;
    const T o3i = F ? osr : -osr;

    out[2] = o0r + o2r;
    out[3] = o0i + o2i;
    out[10] = o0r - o2r;
    out[11] = o0i - o2i;
    out[6] = o1r + o3r;
    out[7] = o1i + o3i;
    out[14] = o1r - o3r;
    out[15] = o1i - o3i;
}

// =============================================================================
// L1-Resident Iterative Mixed Radix-8/4 1D Engine (16 <= N < kFourStepMinN)
// =============================================================================

template <typename T, bool F>
SRFFT_NOINLINE void radix4Block_1D(T* __restrict p0, T* __restrict p1,
                                   T* __restrict p2, T* __restrict p3,
                                   const T* __restrict tw,
                                   std::size_t m) noexcept
{
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;

    for (std::size_t k = 0; k < m; ++k) {
        const T y0r = p0[2 * k], y0i = p0[2 * k + 1];

        const T x1r = p1[2 * k], x1i = p1[2 * k + 1];
        const T tw1r = w1r[k], tw1i = w1i[k];
        const T y1r = x1r * tw1r - x1i * tw1i;
        const T y1i = x1r * tw1i + x1i * tw1r;

        const T x2r = p2[2 * k], x2i = p2[2 * k + 1];
        const T tw2r = w2r[k], tw2i = w2i[k];
        const T y2r = x2r * tw2r - x2i * tw2i;
        const T y2i = x2r * tw2i + x2i * tw2r;

        const T x3r = p3[2 * k], x3i = p3[2 * k + 1];
        const T tw3r = w3r[k], tw3i = w3i[k];
        const T y3r = x3r * tw3r - x3i * tw3i;
        const T y3i = x3r * tw3i + x3i * tw3r;

        const T a0r = y0r + y2r, a0i = y0i + y2i;
        const T a1r = y0r - y2r, a1i = y0i - y2i;
        const T b0r = y1r + y3r, b0i = y1i + y3i;
        const T d1r = y1r - y3r, d1i = y1i - y3i;
        const T b1r = F ? -d1i : d1i;
        const T b1i = F ? d1r : -d1r;

        p0[2 * k] = a0r + b0r;
        p0[2 * k + 1] = a0i + b0i;
        p1[2 * k] = a1r + b1r;
        p1[2 * k + 1] = a1i + b1i;
        p2[2 * k] = a0r - b0r;
        p2[2 * k + 1] = a0i - b0i;
        p3[2 * k] = a1r - b1r;
        p3[2 * k + 1] = a1i - b1i;
    }
}

template <typename T, bool F>
inline void stageRadix4_1D(T* __restrict out, std::size_t n, std::size_t m,
                           const T* __restrict tw) noexcept
{
    const std::size_t step = 4 * m;
    for (std::size_t base = 0; base < n; base += step) {
        T* p0 = out + 2 * base;
        radix4Block_1D<T, F>(p0, p0 + 2 * m, p0 + 4 * m, p0 + 6 * m, tw, m);
    }
}

template <typename T, bool F>
SRFFT_NOINLINE void
radix8Block_1D(T* __restrict p0, T* __restrict p1, T* __restrict p2,
               T* __restrict p3, T* __restrict p4, T* __restrict p5,
               T* __restrict p6, T* __restrict p7, const T* __restrict tw,
               std::size_t m) noexcept
{
    constexpr T c = invSqrt2<T>;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;
    const T* __restrict w4r = tw + 6 * m;
    const T* __restrict w4i = tw + 7 * m;
    const T* __restrict w5r = tw + 8 * m;
    const T* __restrict w5i = tw + 9 * m;
    const T* __restrict w6r = tw + 10 * m;
    const T* __restrict w6i = tw + 11 * m;
    const T* __restrict w7r = tw + 12 * m;
    const T* __restrict w7i = tw + 13 * m;

    for (std::size_t k = 0; k < m; ++k) {
        const T y0r = p0[2 * k], y0i = p0[2 * k + 1];

        const T x1r = p1[2 * k], x1i = p1[2 * k + 1];
        const T y1r = x1r * w1r[k] - x1i * w1i[k];
        const T y1i = x1r * w1i[k] + x1i * w1r[k];

        const T x2r = p2[2 * k], x2i = p2[2 * k + 1];
        const T y2r = x2r * w2r[k] - x2i * w2i[k];
        const T y2i = x2r * w2i[k] + x2i * w2r[k];

        const T x3r = p3[2 * k], x3i = p3[2 * k + 1];
        const T y3r = x3r * w3r[k] - x3i * w3i[k];
        const T y3i = x3r * w3i[k] + x3i * w3r[k];

        const T x4r = p4[2 * k], x4i = p4[2 * k + 1];
        const T y4r = x4r * w4r[k] - x4i * w4i[k];
        const T y4i = x4r * w4i[k] + x4i * w4r[k];

        const T x5r = p5[2 * k], x5i = p5[2 * k + 1];
        const T y5r = x5r * w5r[k] - x5i * w5i[k];
        const T y5i = x5r * w5i[k] + x5i * w5r[k];

        const T x6r = p6[2 * k], x6i = p6[2 * k + 1];
        const T y6r = x6r * w6r[k] - x6i * w6i[k];
        const T y6i = x6r * w6i[k] + x6i * w6r[k];

        const T x7r = p7[2 * k], x7i = p7[2 * k + 1];
        const T y7r = x7r * w7r[k] - x7i * w7i[k];
        const T y7i = x7r * w7i[k] + x7i * w7r[k];

        const T s0r = y0r + y4r, s0i = y0i + y4i;
        const T d0r = y0r - y4r, d0i = y0i - y4i;
        const T s1r = y1r + y5r, s1i = y1i + y5i;
        const T d1r = y1r - y5r, d1i = y1i - y5i;
        const T s2r = y2r + y6r, s2i = y2i + y6i;
        const T d2r = y2r - y6r, d2i = y2i - y6i;
        const T s3r = y3r + y7r, s3i = y3i + y7i;
        const T d3r = y3r - y7r, d3i = y3i - y7i;

        const T e0r = s0r + s2r, e0i = s0i + s2i;
        const T e1r = s0r - s2r, e1i = s0i - s2i;
        const T e2r = s1r + s3r, e2i = s1i + s3i;
        const T esr = s1r - s3r, esi = s1i - s3i;
        const T e3r = F ? -esi : esi;
        const T e3i = F ? esr : -esr;

        p0[2 * k] = e0r + e2r;
        p0[2 * k + 1] = e0i + e2i;
        p4[2 * k] = e0r - e2r;
        p4[2 * k + 1] = e0i - e2i;
        p2[2 * k] = e1r + e3r;
        p2[2 * k + 1] = e1i + e3i;
        p6[2 * k] = e1r - e3r;
        p6[2 * k + 1] = e1i - e3i;

        const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
        const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
        const T t2r = F ? -d2i : d2i;
        const T t2i = F ? d2r : -d2r;
        const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
        const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

        const T o0r = d0r + t2r, o0i = d0i + t2i;
        const T o1r = d0r - t2r, o1i = d0i - t2i;
        const T o2r = t1r + t3r, o2i = t1i + t3i;
        const T osr = t1r - t3r, osi = t1i - t3i;
        const T o3r = F ? -osi : osi;
        const T o3i = F ? osr : -osr;

        p1[2 * k] = o0r + o2r;
        p1[2 * k + 1] = o0i + o2i;
        p5[2 * k] = o0r - o2r;
        p5[2 * k + 1] = o0i - o2i;
        p3[2 * k] = o1r + o3r;
        p3[2 * k + 1] = o1i + o3i;
        p7[2 * k] = o1r - o3r;
        p7[2 * k + 1] = o1i - o3i;
    }
}

template <typename T, bool F>
inline void stageRadix8_1D(T* __restrict out, std::size_t n, std::size_t m,
                           const T* __restrict tw) noexcept
{
    const std::size_t step = 8 * m;
    for (std::size_t base = 0; base < n; base += step) {
        T* p0 = out + 2 * base;
        radix8Block_1D<T, F>(p0, p0 + 2 * m, p0 + 4 * m, p0 + 6 * m, p0 + 8 * m,
                             p0 + 10 * m, p0 + 12 * m, p0 + 14 * m, tw, m);
    }
}

template <typename T, bool F>
void cfftL1Iterative(const T* __restrict in, T* __restrict out,
                     const T* __restrict tw, std::size_t n) noexcept
{
    const RadixPlan plan = makeRadixPlan(n);
    const std::size_t r0 = static_cast<std::size_t>(plan.radices[0]);
    const std::size_t numBlocks = n / r0;
    const std::uint16_t* __restrict revTab = getRevUpperTable(n);

    // Stage 0: fused digit-reversed load from `in` + radix-r0 butterfly -> `out`
    if (r0 == 8) {
        constexpr T c = invSqrt2<T>;
        for (std::size_t j = 0; j < numBlocks; ++j) {
            const std::size_t base =
                revTab ? static_cast<std::size_t>(revTab[j])
                       : revUpperDigits(plan, j);
            const T* p0 = in + 2 * base;
            const T* p1 = in + 2 * (base + numBlocks);
            const T* p2 = in + 2 * (base + 2 * numBlocks);
            const T* p3 = in + 2 * (base + 3 * numBlocks);
            const T* p4 = in + 2 * (base + 4 * numBlocks);
            const T* p5 = in + 2 * (base + 5 * numBlocks);
            const T* p6 = in + 2 * (base + 6 * numBlocks);
            const T* p7 = in + 2 * (base + 7 * numBlocks);

            const T s0r = p0[0] + p4[0], s0i = p0[1] + p4[1];
            const T d0r = p0[0] - p4[0], d0i = p0[1] - p4[1];
            const T s1r = p1[0] + p5[0], s1i = p1[1] + p5[1];
            const T d1r = p1[0] - p5[0], d1i = p1[1] - p5[1];
            const T s2r = p2[0] + p6[0], s2i = p2[1] + p6[1];
            const T d2r = p2[0] - p6[0], d2i = p2[1] - p6[1];
            const T s3r = p3[0] + p7[0], s3i = p3[1] + p7[1];
            const T d3r = p3[0] - p7[0], d3i = p3[1] - p7[1];

            T* dst = out + 16 * j;
            const T e0r = s0r + s2r, e0i = s0i + s2i;
            const T e1r = s0r - s2r, e1i = s0i - s2i;
            const T e2r = s1r + s3r, e2i = s1i + s3i;
            const T esr = s1r - s3r, esi = s1i - s3i;
            const T e3r = F ? -esi : esi;
            const T e3i = F ? esr : -esr;

            dst[0] = e0r + e2r;
            dst[1] = e0i + e2i;
            dst[8] = e0r - e2r;
            dst[9] = e0i - e2i;
            dst[4] = e1r + e3r;
            dst[5] = e1i + e3i;
            dst[12] = e1r - e3r;
            dst[13] = e1i - e3i;

            const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
            const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
            const T t2r = F ? -d2i : d2i;
            const T t2i = F ? d2r : -d2r;
            const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
            const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

            const T o0r = d0r + t2r, o0i = d0i + t2i;
            const T o1r = d0r - t2r, o1i = d0i - t2i;
            const T o2r = t1r + t3r, o2i = t1i + t3i;
            const T osr = t1r - t3r, osi = t1i - t3i;
            const T o3r = F ? -osi : osi;
            const T o3i = F ? osr : -osr;

            dst[2] = o0r + o2r;
            dst[3] = o0i + o2i;
            dst[10] = o0r - o2r;
            dst[11] = o0i - o2i;
            dst[6] = o1r + o3r;
            dst[7] = o1i + o3i;
            dst[14] = o1r - o3r;
            dst[15] = o1i - o3i;
        }
    } else {
        // r0 == 4 (e.g. N == 16)
        for (std::size_t j = 0; j < numBlocks; ++j) {
            const std::size_t base =
                revTab ? static_cast<std::size_t>(revTab[j])
                       : revUpperDigits(plan, j);
            const T* p0 = in + 2 * base;
            const T* p1 = in + 2 * (base + numBlocks);
            const T* p2 = in + 2 * (base + 2 * numBlocks);
            const T* p3 = in + 2 * (base + 3 * numBlocks);

            const T a0r = p0[0] + p2[0], a0i = p0[1] + p2[1];
            const T a1r = p0[0] - p2[0], a1i = p0[1] - p2[1];
            const T b0r = p1[0] + p3[0], b0i = p1[1] + p3[1];
            const T d1r = p1[0] - p3[0], d1i = p1[1] - p3[1];
            const T b1r = F ? -d1i : d1i;
            const T b1i = F ? d1r : -d1r;

            T* dst = out + 8 * j;
            dst[0] = a0r + b0r;
            dst[1] = a0i + b0i;
            dst[2] = a1r + b1r;
            dst[3] = a1i + b1i;
            dst[4] = a0r - b0r;
            dst[5] = a0i - b0i;
            dst[6] = a1r - b1r;
            dst[7] = a1i - b1i;
        }
    }

    // Remaining stages s = 1 .. numStages - 1
    std::size_t m = r0;
    std::size_t twOff = 0;
    for (int s = 1; s < plan.numStages; ++s) {
        const int r = plan.radices[s];
        if (r == 8) {
            stageRadix8_1D<T, F>(out, n, m, tw + twOff);
            twOff += 14 * m;
            m *= 8;
        } else {
            stageRadix4_1D<T, F>(out, n, m, tw + twOff);
            twOff += 6 * m;
            m *= 4;
        }
    }
}

// =============================================================================
// SoA-Vectorized L1-Resident Radix-8/4 Engine (Used Inside Four-Step FFT)
// Operates on W independent FFTs in parallel in Vec<T>[M], where every
// butterfly broadcasts scalar twiddles across all W lanes (100% NEON).
// =============================================================================

template <typename T, bool F>
inline void vecStage0Radix8(Vec<T>* __restrict data, std::size_t n) noexcept
{
#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        const float32x4_t vc = vdupq_n_f32(invSqrt2<float>);
        const float32x4_t vnc = vdupq_n_f32(-invSqrt2<float>);
        for (std::size_t base = 0; base < n; base += 8) {
            const float32x4_t r0 = vld1q_f32(data[base + 0].re);
            const float32x4_t i0 = vld1q_f32(data[base + 0].im);
            const float32x4_t r4 = vld1q_f32(data[base + 4].re);
            const float32x4_t i4 = vld1q_f32(data[base + 4].im);
            const float32x4_t s0r = vaddq_f32(r0, r4);
            const float32x4_t s0i = vaddq_f32(i0, i4);
            const float32x4_t d0r = vsubq_f32(r0, r4);
            const float32x4_t d0i = vsubq_f32(i0, i4);

            const float32x4_t r1 = vld1q_f32(data[base + 1].re);
            const float32x4_t i1 = vld1q_f32(data[base + 1].im);
            const float32x4_t r5 = vld1q_f32(data[base + 5].re);
            const float32x4_t i5 = vld1q_f32(data[base + 5].im);
            const float32x4_t s1r = vaddq_f32(r1, r5);
            const float32x4_t s1i = vaddq_f32(i1, i5);
            const float32x4_t d1r = vsubq_f32(r1, r5);
            const float32x4_t d1i = vsubq_f32(i1, i5);

            const float32x4_t r2 = vld1q_f32(data[base + 2].re);
            const float32x4_t i2 = vld1q_f32(data[base + 2].im);
            const float32x4_t r6 = vld1q_f32(data[base + 6].re);
            const float32x4_t i6 = vld1q_f32(data[base + 6].im);
            const float32x4_t s2r = vaddq_f32(r2, r6);
            const float32x4_t s2i = vaddq_f32(i2, i6);
            const float32x4_t d2r = vsubq_f32(r2, r6);
            const float32x4_t d2i = vsubq_f32(i2, i6);

            const float32x4_t r3 = vld1q_f32(data[base + 3].re);
            const float32x4_t i3 = vld1q_f32(data[base + 3].im);
            const float32x4_t r7 = vld1q_f32(data[base + 7].re);
            const float32x4_t i7 = vld1q_f32(data[base + 7].im);
            const float32x4_t s3r = vaddq_f32(r3, r7);
            const float32x4_t s3i = vaddq_f32(i3, i7);
            const float32x4_t d3r = vsubq_f32(r3, r7);
            const float32x4_t d3i = vsubq_f32(i3, i7);

            const float32x4_t e0r = vaddq_f32(s0r, s2r);
            const float32x4_t e0i = vaddq_f32(s0i, s2i);
            const float32x4_t e1r = vsubq_f32(s0r, s2r);
            const float32x4_t e1i = vsubq_f32(s0i, s2i);
            const float32x4_t e2r = vaddq_f32(s1r, s3r);
            const float32x4_t e2i = vaddq_f32(s1i, s3i);
            const float32x4_t esr = vsubq_f32(s1r, s3r);
            const float32x4_t esi = vsubq_f32(s1i, s3i);

            vst1q_f32(data[base + 0].re, vaddq_f32(e0r, e2r));
            vst1q_f32(data[base + 0].im, vaddq_f32(e0i, e2i));
            vst1q_f32(data[base + 4].re, vsubq_f32(e0r, e2r));
            vst1q_f32(data[base + 4].im, vsubq_f32(e0i, e2i));
            if constexpr (F) {
                vst1q_f32(data[base + 2].re, vsubq_f32(e1r, esi));
                vst1q_f32(data[base + 2].im, vaddq_f32(e1i, esr));
                vst1q_f32(data[base + 6].re, vaddq_f32(e1r, esi));
                vst1q_f32(data[base + 6].im, vsubq_f32(e1i, esr));
            } else {
                vst1q_f32(data[base + 2].re, vaddq_f32(e1r, esi));
                vst1q_f32(data[base + 2].im, vsubq_f32(e1i, esr));
                vst1q_f32(data[base + 6].re, vsubq_f32(e1r, esi));
                vst1q_f32(data[base + 6].im, vaddq_f32(e1i, esr));
            }

            float32x4_t t1r, t1i, t3r, t3i, o0r, o0i, o1r, o1i;
            if constexpr (F) {
                t1r = vmulq_f32(vsubq_f32(d1r, d1i), vc);
                t1i = vmulq_f32(vaddq_f32(d1r, d1i), vc);
                t3r = vmulq_f32(vaddq_f32(d3r, d3i), vnc);
                t3i = vmulq_f32(vsubq_f32(d3r, d3i), vc);
                o0r = vsubq_f32(d0r, d2i);
                o0i = vaddq_f32(d0i, d2r);
                o1r = vaddq_f32(d0r, d2i);
                o1i = vsubq_f32(d0i, d2r);
            } else {
                t1r = vmulq_f32(vaddq_f32(d1r, d1i), vc);
                t1i = vmulq_f32(vsubq_f32(d1i, d1r), vc);
                t3r = vmulq_f32(vsubq_f32(d3i, d3r), vc);
                t3i = vmulq_f32(vaddq_f32(d3r, d3i), vnc);
                o0r = vaddq_f32(d0r, d2i);
                o0i = vsubq_f32(d0i, d2r);
                o1r = vsubq_f32(d0r, d2i);
                o1i = vaddq_f32(d0i, d2r);
            }
            const float32x4_t o2r = vaddq_f32(t1r, t3r);
            const float32x4_t o2i = vaddq_f32(t1i, t3i);
            const float32x4_t osr = vsubq_f32(t1r, t3r);
            const float32x4_t osi = vsubq_f32(t1i, t3i);

            vst1q_f32(data[base + 1].re, vaddq_f32(o0r, o2r));
            vst1q_f32(data[base + 1].im, vaddq_f32(o0i, o2i));
            vst1q_f32(data[base + 5].re, vsubq_f32(o0r, o2r));
            vst1q_f32(data[base + 5].im, vsubq_f32(o0i, o2i));
            if constexpr (F) {
                vst1q_f32(data[base + 3].re, vsubq_f32(o1r, osi));
                vst1q_f32(data[base + 3].im, vaddq_f32(o1i, osr));
                vst1q_f32(data[base + 7].re, vaddq_f32(o1r, osi));
                vst1q_f32(data[base + 7].im, vsubq_f32(o1i, osr));
            } else {
                vst1q_f32(data[base + 3].re, vaddq_f32(o1r, osi));
                vst1q_f32(data[base + 3].im, vsubq_f32(o1i, osr));
                vst1q_f32(data[base + 7].re, vsubq_f32(o1r, osi));
                vst1q_f32(data[base + 7].im, vaddq_f32(o1i, osr));
            }
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;

    for (std::size_t base = 0; base < n; base += 8) {
        Vec<T>& v0 = data[base + 0];
        Vec<T>& v1 = data[base + 1];
        Vec<T>& v2 = data[base + 2];
        Vec<T>& v3 = data[base + 3];
        Vec<T>& v4 = data[base + 4];
        Vec<T>& v5 = data[base + 5];
        Vec<T>& v6 = data[base + 6];
        Vec<T>& v7 = data[base + 7];

        for (int l = 0; l < W; ++l) {
            const T r0 = v0.re[l], i0 = v0.im[l];
            const T r1 = v1.re[l], i1 = v1.im[l];
            const T r2 = v2.re[l], i2 = v2.im[l];
            const T r3 = v3.re[l], i3 = v3.im[l];
            const T r4 = v4.re[l], i4 = v4.im[l];
            const T r5 = v5.re[l], i5 = v5.im[l];
            const T r6 = v6.re[l], i6 = v6.im[l];
            const T r7 = v7.re[l], i7 = v7.im[l];

            const T s0r = r0 + r4, s0i = i0 + i4;
            const T d0r = r0 - r4, d0i = i0 - i4;
            const T s1r = r1 + r5, s1i = i1 + i5;
            const T d1r = r1 - r5, d1i = i1 - i5;
            const T s2r = r2 + r6, s2i = i2 + i6;
            const T d2r = r2 - r6, d2i = i2 - i6;
            const T s3r = r3 + r7, s3i = i3 + i7;
            const T d3r = r3 - r7, d3i = i3 - i7;

            const T e0r = s0r + s2r, e0i = s0i + s2i;
            const T e1r = s0r - s2r, e1i = s0i - s2i;
            const T e2r = s1r + s3r, e2i = s1i + s3i;
            const T esr = s1r - s3r, esi = s1i - s3i;
            const T e3r = F ? -esi : esi;
            const T e3i = F ? esr : -esr;

            v0.re[l] = e0r + e2r;
            v0.im[l] = e0i + e2i;
            v4.re[l] = e0r - e2r;
            v4.im[l] = e0i - e2i;
            v2.re[l] = e1r + e3r;
            v2.im[l] = e1i + e3i;
            v6.re[l] = e1r - e3r;
            v6.im[l] = e1i - e3i;

            const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
            const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
            const T t2r = F ? -d2i : d2i;
            const T t2i = F ? d2r : -d2r;
            const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
            const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

            const T o0r = d0r + t2r, o0i = d0i + t2i;
            const T o1r = d0r - t2r, o1i = d0i - t2i;
            const T o2r = t1r + t3r, o2i = t1i + t3i;
            const T osr = t1r - t3r, osi = t1i - t3i;
            const T o3r = F ? -osi : osi;
            const T o3i = F ? osr : -osr;

            v1.re[l] = o0r + o2r;
            v1.im[l] = o0i + o2i;
            v5.re[l] = o0r - o2r;
            v5.im[l] = o0i - o2i;
            v3.re[l] = o1r + o3r;
            v3.im[l] = o1i + o3i;
            v7.re[l] = o1r - o3r;
            v7.im[l] = o1i - o3i;
        }
    }
}

template <typename T, bool F>
inline void vecStage0Radix4(Vec<T>* __restrict data, std::size_t n) noexcept
{
#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        for (std::size_t base = 0; base < n; base += 4) {
            const float32x4_t r0 = vld1q_f32(data[base + 0].re);
            const float32x4_t i0 = vld1q_f32(data[base + 0].im);
            const float32x4_t r1 = vld1q_f32(data[base + 1].re);
            const float32x4_t i1 = vld1q_f32(data[base + 1].im);
            const float32x4_t r2 = vld1q_f32(data[base + 2].re);
            const float32x4_t i2 = vld1q_f32(data[base + 2].im);
            const float32x4_t r3 = vld1q_f32(data[base + 3].re);
            const float32x4_t i3 = vld1q_f32(data[base + 3].im);

            const float32x4_t a0r = vaddq_f32(r0, r2);
            const float32x4_t a0i = vaddq_f32(i0, i2);
            const float32x4_t a1r = vsubq_f32(r0, r2);
            const float32x4_t a1i = vsubq_f32(i0, i2);
            const float32x4_t b0r = vaddq_f32(r1, r3);
            const float32x4_t b0i = vaddq_f32(i1, i3);
            const float32x4_t d1r = vsubq_f32(r1, r3);
            const float32x4_t d1i = vsubq_f32(i1, i3);

            vst1q_f32(data[base + 0].re, vaddq_f32(a0r, b0r));
            vst1q_f32(data[base + 0].im, vaddq_f32(a0i, b0i));
            vst1q_f32(data[base + 2].re, vsubq_f32(a0r, b0r));
            vst1q_f32(data[base + 2].im, vsubq_f32(a0i, b0i));
            if constexpr (F) {
                vst1q_f32(data[base + 1].re, vsubq_f32(a1r, d1i));
                vst1q_f32(data[base + 1].im, vaddq_f32(a1i, d1r));
                vst1q_f32(data[base + 3].re, vaddq_f32(a1r, d1i));
                vst1q_f32(data[base + 3].im, vsubq_f32(a1i, d1r));
            } else {
                vst1q_f32(data[base + 1].re, vaddq_f32(a1r, d1i));
                vst1q_f32(data[base + 1].im, vsubq_f32(a1i, d1r));
                vst1q_f32(data[base + 3].re, vsubq_f32(a1r, d1i));
                vst1q_f32(data[base + 3].im, vaddq_f32(a1i, d1r));
            }
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;

    for (std::size_t base = 0; base < n; base += 4) {
        Vec<T>& v0 = data[base + 0];
        Vec<T>& v1 = data[base + 1];
        Vec<T>& v2 = data[base + 2];
        Vec<T>& v3 = data[base + 3];

        for (int l = 0; l < W; ++l) {
            const T r0 = v0.re[l], i0 = v0.im[l];
            const T r1 = v1.re[l], i1 = v1.im[l];
            const T r2 = v2.re[l], i2 = v2.im[l];
            const T r3 = v3.re[l], i3 = v3.im[l];

            const T a0r = r0 + r2, a0i = i0 + i2;
            const T a1r = r0 - r2, a1i = i0 - i2;
            const T b0r = r1 + r3, b0i = i1 + i3;
            const T d1r = r1 - r3, d1i = i1 - i3;
            const T b1r = F ? -d1i : d1i;
            const T b1i = F ? d1r : -d1r;

            v0.re[l] = a0r + b0r;
            v0.im[l] = a0i + b0i;
            v1.re[l] = a1r + b1r;
            v1.im[l] = a1i + b1i;
            v2.re[l] = a0r - b0r;
            v2.im[l] = a0i - b0i;
            v3.re[l] = a1r - b1r;
            v3.im[l] = a1i - b1i;
        }
    }
}

template <typename T, bool F>
SRFFT_NOINLINE void vecStageRadix4(Vec<T>* __restrict data, std::size_t n,
                                   std::size_t m,
                                   const T* __restrict tw) noexcept
{
    const std::size_t step = 4 * m;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;

#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        for (std::size_t base = 0; base < n; base += step) {
            Vec<float>* __restrict p0 = data + base;
            Vec<float>* __restrict p1 = p0 + m;
            Vec<float>* __restrict p2 = p0 + 2 * m;
            Vec<float>* __restrict p3 = p0 + 3 * m;

            for (std::size_t k = 0; k < m; ++k) {
                const float32x4_t y0r = vld1q_f32(p0[k].re);
                const float32x4_t y0i = vld1q_f32(p0[k].im);

                const float32x4_t x1r = vld1q_f32(p1[k].re);
                const float32x4_t x1i = vld1q_f32(p1[k].im);
                const float tw1r = w1r[k], tw1i = w1i[k];
                const float32x4_t y1r =
                    vfmsq_n_f32(vmulq_n_f32(x1r, tw1r), x1i, tw1i);
                const float32x4_t y1i =
                    vfmaq_n_f32(vmulq_n_f32(x1r, tw1i), x1i, tw1r);

                const float32x4_t x2r = vld1q_f32(p2[k].re);
                const float32x4_t x2i = vld1q_f32(p2[k].im);
                const float tw2r = w2r[k], tw2i = w2i[k];
                const float32x4_t y2r =
                    vfmsq_n_f32(vmulq_n_f32(x2r, tw2r), x2i, tw2i);
                const float32x4_t y2i =
                    vfmaq_n_f32(vmulq_n_f32(x2r, tw2i), x2i, tw2r);

                const float32x4_t x3r = vld1q_f32(p3[k].re);
                const float32x4_t x3i = vld1q_f32(p3[k].im);
                const float tw3r = w3r[k], tw3i = w3i[k];
                const float32x4_t y3r =
                    vfmsq_n_f32(vmulq_n_f32(x3r, tw3r), x3i, tw3i);
                const float32x4_t y3i =
                    vfmaq_n_f32(vmulq_n_f32(x3r, tw3i), x3i, tw3r);

                const float32x4_t a0r = vaddq_f32(y0r, y2r);
                const float32x4_t a0i = vaddq_f32(y0i, y2i);
                const float32x4_t a1r = vsubq_f32(y0r, y2r);
                const float32x4_t a1i = vsubq_f32(y0i, y2i);
                const float32x4_t b0r = vaddq_f32(y1r, y3r);
                const float32x4_t b0i = vaddq_f32(y1i, y3i);
                const float32x4_t d1r = vsubq_f32(y1r, y3r);
                const float32x4_t d1i = vsubq_f32(y1i, y3i);

                vst1q_f32(p0[k].re, vaddq_f32(a0r, b0r));
                vst1q_f32(p0[k].im, vaddq_f32(a0i, b0i));
                vst1q_f32(p2[k].re, vsubq_f32(a0r, b0r));
                vst1q_f32(p2[k].im, vsubq_f32(a0i, b0i));
                if constexpr (F) {
                    vst1q_f32(p1[k].re, vsubq_f32(a1r, d1i));
                    vst1q_f32(p1[k].im, vaddq_f32(a1i, d1r));
                    vst1q_f32(p3[k].re, vaddq_f32(a1r, d1i));
                    vst1q_f32(p3[k].im, vsubq_f32(a1i, d1r));
                } else {
                    vst1q_f32(p1[k].re, vaddq_f32(a1r, d1i));
                    vst1q_f32(p1[k].im, vsubq_f32(a1i, d1r));
                    vst1q_f32(p3[k].re, vsubq_f32(a1r, d1i));
                    vst1q_f32(p3[k].im, vaddq_f32(a1i, d1r));
                }
            }
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;

    for (std::size_t base = 0; base < n; base += step) {
        Vec<T>* __restrict p0 = data + base;
        Vec<T>* __restrict p1 = p0 + m;
        Vec<T>* __restrict p2 = p0 + 2 * m;
        Vec<T>* __restrict p3 = p0 + 3 * m;

        for (std::size_t k = 0; k < m; ++k) {
            const T tw1r = w1r[k], tw1i = w1i[k];
            const T tw2r = w2r[k], tw2i = w2i[k];
            const T tw3r = w3r[k], tw3i = w3i[k];

            Vec<T>& v0 = p0[k];
            Vec<T>& v1 = p1[k];
            Vec<T>& v2 = p2[k];
            Vec<T>& v3 = p3[k];

            for (int l = 0; l < W; ++l) {
                const T y0r = v0.re[l], y0i = v0.im[l];
                const T y1r = v1.re[l] * tw1r - v1.im[l] * tw1i;
                const T y1i = v1.re[l] * tw1i + v1.im[l] * tw1r;
                const T y2r = v2.re[l] * tw2r - v2.im[l] * tw2i;
                const T y2i = v2.re[l] * tw2i + v2.im[l] * tw2r;
                const T y3r = v3.re[l] * tw3r - v3.im[l] * tw3i;
                const T y3i = v3.re[l] * tw3i + v3.im[l] * tw3r;

                const T a0r = y0r + y2r, a0i = y0i + y2i;
                const T a1r = y0r - y2r, a1i = y0i - y2i;
                const T b0r = y1r + y3r, b0i = y1i + y3i;
                const T d1r = y1r - y3r, d1i = y1i - y3i;
                const T b1r = F ? -d1i : d1i;
                const T b1i = F ? d1r : -d1r;

                v0.re[l] = a0r + b0r;
                v0.im[l] = a0i + b0i;
                v1.re[l] = a1r + b1r;
                v1.im[l] = a1i + b1i;
                v2.re[l] = a0r - b0r;
                v2.im[l] = a0i - b0i;
                v3.re[l] = a1r - b1r;
                v3.im[l] = a1i - b1i;
            }
        }
    }
}

template <typename T, bool F>
SRFFT_NOINLINE void vecStageRadix8(Vec<T>* __restrict data, std::size_t n,
                                   std::size_t m,
                                   const T* __restrict tw) noexcept
{
    const std::size_t step = 8 * m;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;
    const T* __restrict w4r = tw + 6 * m;
    const T* __restrict w4i = tw + 7 * m;
    const T* __restrict w5r = tw + 8 * m;
    const T* __restrict w5i = tw + 9 * m;
    const T* __restrict w6r = tw + 10 * m;
    const T* __restrict w6i = tw + 11 * m;
    const T* __restrict w7r = tw + 12 * m;
    const T* __restrict w7i = tw + 13 * m;

#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        const float32x4_t vc = vdupq_n_f32(invSqrt2<float>);
        const float32x4_t vnc = vdupq_n_f32(-invSqrt2<float>);
        for (std::size_t base = 0; base < n; base += step) {
            Vec<float>* __restrict p0 = data + base;
            Vec<float>* __restrict p1 = p0 + m;
            Vec<float>* __restrict p2 = p0 + 2 * m;
            Vec<float>* __restrict p3 = p0 + 3 * m;
            Vec<float>* __restrict p4 = p0 + 4 * m;
            Vec<float>* __restrict p5 = p0 + 5 * m;
            Vec<float>* __restrict p6 = p0 + 6 * m;
            Vec<float>* __restrict p7 = p0 + 7 * m;

            for (std::size_t k = 0; k < m; ++k) {
                const float32x4_t y0r = vld1q_f32(p0[k].re);
                const float32x4_t y0i = vld1q_f32(p0[k].im);
                const float32x4_t x4r = vld1q_f32(p4[k].re);
                const float32x4_t x4i = vld1q_f32(p4[k].im);
                const float tw4r = w4r[k], tw4i = w4i[k];
                const float32x4_t y4r =
                    vfmsq_n_f32(vmulq_n_f32(x4r, tw4r), x4i, tw4i);
                const float32x4_t y4i =
                    vfmaq_n_f32(vmulq_n_f32(x4r, tw4i), x4i, tw4r);
                const float32x4_t s0r = vaddq_f32(y0r, y4r);
                const float32x4_t s0i = vaddq_f32(y0i, y4i);
                const float32x4_t d0r = vsubq_f32(y0r, y4r);
                const float32x4_t d0i = vsubq_f32(y0i, y4i);

                const float32x4_t x2r = vld1q_f32(p2[k].re);
                const float32x4_t x2i = vld1q_f32(p2[k].im);
                const float tw2r = w2r[k], tw2i = w2i[k];
                const float32x4_t y2r =
                    vfmsq_n_f32(vmulq_n_f32(x2r, tw2r), x2i, tw2i);
                const float32x4_t y2i =
                    vfmaq_n_f32(vmulq_n_f32(x2r, tw2i), x2i, tw2r);
                const float32x4_t x6r = vld1q_f32(p6[k].re);
                const float32x4_t x6i = vld1q_f32(p6[k].im);
                const float tw6r = w6r[k], tw6i = w6i[k];
                const float32x4_t y6r =
                    vfmsq_n_f32(vmulq_n_f32(x6r, tw6r), x6i, tw6i);
                const float32x4_t y6i =
                    vfmaq_n_f32(vmulq_n_f32(x6r, tw6i), x6i, tw6r);
                const float32x4_t s2r = vaddq_f32(y2r, y6r);
                const float32x4_t s2i = vaddq_f32(y2i, y6i);
                const float32x4_t d2r = vsubq_f32(y2r, y6r);
                const float32x4_t d2i = vsubq_f32(y2i, y6i);

                const float32x4_t x1r = vld1q_f32(p1[k].re);
                const float32x4_t x1i = vld1q_f32(p1[k].im);
                const float tw1r = w1r[k], tw1i = w1i[k];
                const float32x4_t y1r =
                    vfmsq_n_f32(vmulq_n_f32(x1r, tw1r), x1i, tw1i);
                const float32x4_t y1i =
                    vfmaq_n_f32(vmulq_n_f32(x1r, tw1i), x1i, tw1r);
                const float32x4_t x5r = vld1q_f32(p5[k].re);
                const float32x4_t x5i = vld1q_f32(p5[k].im);
                const float tw5r = w5r[k], tw5i = w5i[k];
                const float32x4_t y5r =
                    vfmsq_n_f32(vmulq_n_f32(x5r, tw5r), x5i, tw5i);
                const float32x4_t y5i =
                    vfmaq_n_f32(vmulq_n_f32(x5r, tw5i), x5i, tw5r);
                const float32x4_t s1r = vaddq_f32(y1r, y5r);
                const float32x4_t s1i = vaddq_f32(y1i, y5i);
                const float32x4_t d1r = vsubq_f32(y1r, y5r);
                const float32x4_t d1i = vsubq_f32(y1i, y5i);

                const float32x4_t x3r = vld1q_f32(p3[k].re);
                const float32x4_t x3i = vld1q_f32(p3[k].im);
                const float tw3r = w3r[k], tw3i = w3i[k];
                const float32x4_t y3r =
                    vfmsq_n_f32(vmulq_n_f32(x3r, tw3r), x3i, tw3i);
                const float32x4_t y3i =
                    vfmaq_n_f32(vmulq_n_f32(x3r, tw3i), x3i, tw3r);
                const float32x4_t x7r = vld1q_f32(p7[k].re);
                const float32x4_t x7i = vld1q_f32(p7[k].im);
                const float tw7r = w7r[k], tw7i = w7i[k];
                const float32x4_t y7r =
                    vfmsq_n_f32(vmulq_n_f32(x7r, tw7r), x7i, tw7i);
                const float32x4_t y7i =
                    vfmaq_n_f32(vmulq_n_f32(x7r, tw7i), x7i, tw7r);
                const float32x4_t s3r = vaddq_f32(y3r, y7r);
                const float32x4_t s3i = vaddq_f32(y3i, y7i);
                const float32x4_t d3r = vsubq_f32(y3r, y7r);
                const float32x4_t d3i = vsubq_f32(y3i, y7i);

                const float32x4_t e0r = vaddq_f32(s0r, s2r);
                const float32x4_t e0i = vaddq_f32(s0i, s2i);
                const float32x4_t e1r = vsubq_f32(s0r, s2r);
                const float32x4_t e1i = vsubq_f32(s0i, s2i);
                const float32x4_t e2r = vaddq_f32(s1r, s3r);
                const float32x4_t e2i = vaddq_f32(s1i, s3i);
                const float32x4_t esr = vsubq_f32(s1r, s3r);
                const float32x4_t esi = vsubq_f32(s1i, s3i);

                vst1q_f32(p0[k].re, vaddq_f32(e0r, e2r));
                vst1q_f32(p0[k].im, vaddq_f32(e0i, e2i));
                vst1q_f32(p4[k].re, vsubq_f32(e0r, e2r));
                vst1q_f32(p4[k].im, vsubq_f32(e0i, e2i));
                if constexpr (F) {
                    vst1q_f32(p2[k].re, vsubq_f32(e1r, esi));
                    vst1q_f32(p2[k].im, vaddq_f32(e1i, esr));
                    vst1q_f32(p6[k].re, vaddq_f32(e1r, esi));
                    vst1q_f32(p6[k].im, vsubq_f32(e1i, esr));
                } else {
                    vst1q_f32(p2[k].re, vaddq_f32(e1r, esi));
                    vst1q_f32(p2[k].im, vsubq_f32(e1i, esr));
                    vst1q_f32(p6[k].re, vsubq_f32(e1r, esi));
                    vst1q_f32(p6[k].im, vaddq_f32(e1i, esr));
                }

                float32x4_t t1r, t1i, t3r, t3i, o0r, o0i, o1r, o1i;
                if constexpr (F) {
                    t1r = vmulq_f32(vsubq_f32(d1r, d1i), vc);
                    t1i = vmulq_f32(vaddq_f32(d1r, d1i), vc);
                    t3r = vmulq_f32(vaddq_f32(d3r, d3i), vnc);
                    t3i = vmulq_f32(vsubq_f32(d3r, d3i), vc);
                    o0r = vsubq_f32(d0r, d2i);
                    o0i = vaddq_f32(d0i, d2r);
                    o1r = vaddq_f32(d0r, d2i);
                    o1i = vsubq_f32(d0i, d2r);
                } else {
                    t1r = vmulq_f32(vaddq_f32(d1r, d1i), vc);
                    t1i = vmulq_f32(vsubq_f32(d1i, d1r), vc);
                    t3r = vmulq_f32(vsubq_f32(d3i, d3r), vc);
                    t3i = vmulq_f32(vaddq_f32(d3r, d3i), vnc);
                    o0r = vaddq_f32(d0r, d2i);
                    o0i = vsubq_f32(d0i, d2r);
                    o1r = vsubq_f32(d0r, d2i);
                    o1i = vaddq_f32(d0i, d2r);
                }
                const float32x4_t o2r = vaddq_f32(t1r, t3r);
                const float32x4_t o2i = vaddq_f32(t1i, t3i);
                const float32x4_t osr = vsubq_f32(t1r, t3r);
                const float32x4_t osi = vsubq_f32(t1i, t3i);

                vst1q_f32(p1[k].re, vaddq_f32(o0r, o2r));
                vst1q_f32(p1[k].im, vaddq_f32(o0i, o2i));
                vst1q_f32(p5[k].re, vsubq_f32(o0r, o2r));
                vst1q_f32(p5[k].im, vsubq_f32(o0i, o2i));
                if constexpr (F) {
                    vst1q_f32(p3[k].re, vsubq_f32(o1r, osi));
                    vst1q_f32(p3[k].im, vaddq_f32(o1i, osr));
                    vst1q_f32(p7[k].re, vaddq_f32(o1r, osi));
                    vst1q_f32(p7[k].im, vsubq_f32(o1i, osr));
                } else {
                    vst1q_f32(p3[k].re, vaddq_f32(o1r, osi));
                    vst1q_f32(p3[k].im, vsubq_f32(o1i, osr));
                    vst1q_f32(p7[k].re, vsubq_f32(o1r, osi));
                    vst1q_f32(p7[k].im, vaddq_f32(o1i, osr));
                }
            }
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;

    for (std::size_t base = 0; base < n; base += step) {
        Vec<T>* __restrict p0 = data + base;
        Vec<T>* __restrict p1 = p0 + m;
        Vec<T>* __restrict p2 = p0 + 2 * m;
        Vec<T>* __restrict p3 = p0 + 3 * m;
        Vec<T>* __restrict p4 = p0 + 4 * m;
        Vec<T>* __restrict p5 = p0 + 5 * m;
        Vec<T>* __restrict p6 = p0 + 6 * m;
        Vec<T>* __restrict p7 = p0 + 7 * m;

        for (std::size_t k = 0; k < m; ++k) {
            const T tw1r = w1r[k], tw1i = w1i[k];
            const T tw2r = w2r[k], tw2i = w2i[k];
            const T tw3r = w3r[k], tw3i = w3i[k];
            const T tw4r = w4r[k], tw4i = w4i[k];
            const T tw5r = w5r[k], tw5i = w5i[k];
            const T tw6r = w6r[k], tw6i = w6i[k];
            const T tw7r = w7r[k], tw7i = w7i[k];

            Vec<T>& v0 = p0[k];
            Vec<T>& v1 = p1[k];
            Vec<T>& v2 = p2[k];
            Vec<T>& v3 = p3[k];
            Vec<T>& v4 = p4[k];
            Vec<T>& v5 = p5[k];
            Vec<T>& v6 = p6[k];
            Vec<T>& v7 = p7[k];

            for (int l = 0; l < W; ++l) {
                const T y0r = v0.re[l], y0i = v0.im[l];
                const T y1r = v1.re[l] * tw1r - v1.im[l] * tw1i;
                const T y1i = v1.re[l] * tw1i + v1.im[l] * tw1r;
                const T y2r = v2.re[l] * tw2r - v2.im[l] * tw2i;
                const T y2i = v2.re[l] * tw2i + v2.im[l] * tw2r;
                const T y3r = v3.re[l] * tw3r - v3.im[l] * tw3i;
                const T y3i = v3.re[l] * tw3i + v3.im[l] * tw3r;
                const T y4r = v4.re[l] * tw4r - v4.im[l] * tw4i;
                const T y4i = v4.re[l] * tw4i + v4.im[l] * tw4r;
                const T y5r = v5.re[l] * tw5r - v5.im[l] * tw5i;
                const T y5i = v5.re[l] * tw5i + v5.im[l] * tw5r;
                const T y6r = v6.re[l] * tw6r - v6.im[l] * tw6i;
                const T y6i = v6.re[l] * tw6i + v6.im[l] * tw6r;
                const T y7r = v7.re[l] * tw7r - v7.im[l] * tw7i;
                const T y7i = v7.re[l] * tw7i + v7.im[l] * tw7r;

                const T s0r = y0r + y4r, s0i = y0i + y4i;
                const T d0r = y0r - y4r, d0i = y0i - y4i;
                const T s1r = y1r + y5r, s1i = y1i + y5i;
                const T d1r = y1r - y5r, d1i = y1i - y5i;
                const T s2r = y2r + y6r, s2i = y2i + y6i;
                const T d2r = y2r - y6r, d2i = y2i - y6i;
                const T s3r = y3r + y7r, s3i = y3i + y7i;
                const T d3r = y3r - y7r, d3i = y3i - y7i;

                const T e0r = s0r + s2r, e0i = s0i + s2i;
                const T e1r = s0r - s2r, e1i = s0i - s2i;
                const T e2r = s1r + s3r, e2i = s1i + s3i;
                const T esr = s1r - s3r, esi = s1i - s3i;
                const T e3r = F ? -esi : esi;
                const T e3i = F ? esr : -esr;

                v0.re[l] = e0r + e2r;
                v0.im[l] = e0i + e2i;
                v4.re[l] = e0r - e2r;
                v4.im[l] = e0i - e2i;
                v2.re[l] = e1r + e3r;
                v2.im[l] = e1i + e3i;
                v6.re[l] = e1r - e3r;
                v6.im[l] = e1i - e3i;

                const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
                const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
                const T t2r = F ? -d2i : d2i;
                const T t2i = F ? d2r : -d2r;
                const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
                const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

                const T o0r = d0r + t2r, o0i = d0i + t2i;
                const T o1r = d0r - t2r, o1i = d0i - t2i;
                const T o2r = t1r + t3r, o2i = t1i + t3i;
                const T osr = t1r - t3r, osi = t1i - t3i;
                const T o3r = F ? -osi : osi;
                const T o3i = F ? osr : -osr;

                v1.re[l] = o0r + o2r;
                v1.im[l] = o0i + o2i;
                v5.re[l] = o0r - o2r;
                v5.im[l] = o0i - o2i;
                v3.re[l] = o1r + o3r;
                v3.im[l] = o1i + o3i;
                v7.re[l] = o1r - o3r;
                v7.im[l] = o1i - o3i;
            }
        }
    }
}

template <typename T, bool F>
void fftVecInPlace(Vec<T>* __restrict data, std::size_t n,
                   const RadixPlan& plan, const T* __restrict tw) noexcept
{
    if (plan.radices[0] == 8) {
        vecStage0Radix8<T, F>(data, n);
    } else {
        vecStage0Radix4<T, F>(data, n);
    }

    std::size_t m = static_cast<std::size_t>(plan.radices[0]);
    std::size_t twOff = 0;
    for (int s = 1; s < plan.numStages; ++s) {
        if (plan.radices[s] == 8) {
            vecStageRadix8<T, F>(data, n, m, tw + twOff);
            twOff += 14 * m;
            m *= 8;
        } else {
            vecStageRadix4<T, F>(data, n, m, tw + twOff);
            twOff += 6 * m;
            m *= 4;
        }
    }
}

// =============================================================================
// Cache-Blocked Four-Step (Bailey's) FFT (kFourStepMinN <= N <= kFourStepMaxN)
// Uses a bounded 32 KiB stack tile buffer (zero heap allocation) and performs
// only 2 passes over the large array with 100% cache-line utilization.
// =============================================================================

template <typename T>
inline void vecCmul(const Vec<T>& a, const Vec<T>& b, Vec<T>& out) noexcept
{
    constexpr int W = Vec<T>::W;
    for (int l = 0; l < W; ++l) {
        out.re[l] = a.re[l] * b.re[l] - a.im[l] * b.im[l];
        out.im[l] = a.re[l] * b.im[l] + a.im[l] * b.re[l];
    }
}

template <typename T>
inline void vecApplyW(Vec<T>& v, const Vec<T>& w) noexcept
{
    constexpr int W = Vec<T>::W;
    for (int l = 0; l < W; ++l) {
        const T vr = v.re[l], vi = v.im[l];
        v.re[l] = vr * w.re[l] - vi * w.im[l];
        v.im[l] = vr * w.im[l] + vi * w.re[l];
    }
}

// Factorized inter-stage twiddle application: W_N^{(a*S + b)*c} = anchor[a][c] * sub[b][c].
// Every element uses <= 1 complex multiply from exact precomputed roots (zero drift)
// with zero loop-carried dependency chains.
template <typename T>
inline void applyTwiddleInPlace(Vec<T>* __restrict tile, std::size_t R,
                                std::size_t C, std::size_t c0,
                                const T* __restrict subBuf,
                                const T* __restrict anchorBuf) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t S = fourStepAnchorStep(R);

    alignas(64) Vec<T> sub[32];
    for (std::size_t b = 1; b < S; ++b) {
        const T* __restrict sRe = subBuf + (b - 1) * (2 * C);
        const T* __restrict sIm = sRe + C;
        for (int l = 0; l < W; ++l) {
            sub[b].re[l] = sRe[c0 + static_cast<std::size_t>(l)];
            sub[b].im[l] = sIm[c0 + static_cast<std::size_t>(l)];
        }
    }

    // Segment a = 0: k1 == 0 has W == 1 (skip), k1 = 1..S-1 use exact sub[b]
    for (std::size_t b = 1; b < S; ++b) {
        vecApplyW<T>(tile[b], sub[b]);
    }

    for (std::size_t segStart = S; segStart < R; segStart += S) {
        const std::size_t aIdx = segStart / S - 1;
        const T* __restrict aRe = anchorBuf + aIdx * (2 * C);
        const T* __restrict aIm = aRe + C;
        Vec<T> initW;
        for (int l = 0; l < W; ++l) {
            initW.re[l] = aRe[c0 + static_cast<std::size_t>(l)];
            initW.im[l] = aIm[c0 + static_cast<std::size_t>(l)];
        }
        vecApplyW<T>(tile[segStart], initW);
        for (std::size_t b = 1; b < S; ++b) {
            Vec<T> w;
            vecCmul<T>(initW, sub[b], w);
            vecApplyW<T>(tile[segStart + b], w);
        }
    }
}

template <typename T>
inline void applyTwiddleCols(Vec<T>* __restrict tile, std::size_t R,
                             std::size_t C, const std::size_t* cols,
                             const T* __restrict subBuf,
                             const T* __restrict anchorBuf) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t S = fourStepAnchorStep(R);

    alignas(64) Vec<T> sub[32];
    for (std::size_t b = 1; b < S; ++b) {
        const T* __restrict sRe = subBuf + (b - 1) * (2 * C);
        const T* __restrict sIm = sRe + C;
        for (int l = 0; l < W; ++l) {
            sub[b].re[l] = sRe[cols[l]];
            sub[b].im[l] = sIm[cols[l]];
        }
    }

    for (std::size_t b = 1; b < S; ++b) {
        vecApplyW<T>(tile[b], sub[b]);
    }

    for (std::size_t segStart = S; segStart < R; segStart += S) {
        const std::size_t aIdx = segStart / S - 1;
        const T* __restrict aRe = anchorBuf + aIdx * (2 * C);
        const T* __restrict aIm = aRe + C;
        Vec<T> initW;
        for (int l = 0; l < W; ++l) {
            initW.re[l] = aRe[cols[l]];
            initW.im[l] = aIm[cols[l]];
        }
        vecApplyW<T>(tile[segStart], initW);
        for (std::size_t b = 1; b < S; ++b) {
            Vec<T> w;
            vecCmul<T>(initW, sub[b], w);
            vecApplyW<T>(tile[segStart + b], w);
        }
    }
}

template <typename T>
inline void storeTransposedTileCols(const Vec<T>* __restrict tile,
                                    T* __restrict out, std::size_t R,
                                    const std::size_t* cols) noexcept
{
#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        float* __restrict d0 = out + 2 * (cols[0] * R);
        float* __restrict d1 = out + 2 * (cols[1] * R);
        float* __restrict d2 = out + 2 * (cols[2] * R);
        float* __restrict d3 = out + 2 * (cols[3] * R);
        for (std::size_t k1 = 0; k1 < R; k1 += 4) {
            float32x4_t r0 = vld1q_f32(tile[k1 + 0].re);
            float32x4_t r1 = vld1q_f32(tile[k1 + 1].re);
            float32x4_t r2 = vld1q_f32(tile[k1 + 2].re);
            float32x4_t r3 = vld1q_f32(tile[k1 + 3].re);
            neonTranspose4x4(r0, r1, r2, r3);
            float32x4_t i0 = vld1q_f32(tile[k1 + 0].im);
            float32x4_t i1 = vld1q_f32(tile[k1 + 1].im);
            float32x4_t i2 = vld1q_f32(tile[k1 + 2].im);
            float32x4_t i3 = vld1q_f32(tile[k1 + 3].im);
            neonTranspose4x4(i0, i1, i2, i3);
            vst2q_f32(d0 + 2 * k1, float32x4x2_t{{r0, i0}});
            vst2q_f32(d1 + 2 * k1, float32x4x2_t{{r1, i1}});
            vst2q_f32(d2 + 2 * k1, float32x4x2_t{{r2, i2}});
            vst2q_f32(d3 + 2 * k1, float32x4x2_t{{r3, i3}});
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;
    for (int l = 0; l < W; ++l) {
        T* __restrict dst = out + 2 * (cols[l] * R);
        for (std::size_t k1 = 0; k1 < R; k1 += 4) {
            dst[2 * k1 + 0] = tile[k1 + 0].re[l];
            dst[2 * k1 + 1] = tile[k1 + 0].im[l];
            dst[2 * k1 + 2] = tile[k1 + 1].re[l];
            dst[2 * k1 + 3] = tile[k1 + 1].im[l];
            dst[2 * k1 + 4] = tile[k1 + 2].re[l];
            dst[2 * k1 + 5] = tile[k1 + 2].im[l];
            dst[2 * k1 + 6] = tile[k1 + 3].re[l];
            dst[2 * k1 + 7] = tile[k1 + 3].im[l];
        }
    }
}

template <typename T>
inline void storeTransposedTile(const Vec<T>* __restrict tile,
                                T* __restrict out, std::size_t R,
                                std::size_t c0) noexcept
{
#if defined(SRFFT_USE_AARCH64_NEON)
    if constexpr (sizeof(T) == 4) {
        float* __restrict d0 = out + 2 * ((c0 + 0) * R);
        float* __restrict d1 = out + 2 * ((c0 + 1) * R);
        float* __restrict d2 = out + 2 * ((c0 + 2) * R);
        float* __restrict d3 = out + 2 * ((c0 + 3) * R);
        for (std::size_t k1 = 0; k1 < R; k1 += 4) {
            float32x4_t r0 = vld1q_f32(tile[k1 + 0].re);
            float32x4_t r1 = vld1q_f32(tile[k1 + 1].re);
            float32x4_t r2 = vld1q_f32(tile[k1 + 2].re);
            float32x4_t r3 = vld1q_f32(tile[k1 + 3].re);
            neonTranspose4x4(r0, r1, r2, r3);
            float32x4_t i0 = vld1q_f32(tile[k1 + 0].im);
            float32x4_t i1 = vld1q_f32(tile[k1 + 1].im);
            float32x4_t i2 = vld1q_f32(tile[k1 + 2].im);
            float32x4_t i3 = vld1q_f32(tile[k1 + 3].im);
            neonTranspose4x4(i0, i1, i2, i3);
            vst2q_f32(d0 + 2 * k1, float32x4x2_t{{r0, i0}});
            vst2q_f32(d1 + 2 * k1, float32x4x2_t{{r1, i1}});
            vst2q_f32(d2 + 2 * k1, float32x4x2_t{{r2, i2}});
            vst2q_f32(d3 + 2 * k1, float32x4x2_t{{r3, i3}});
        }
        return;
    }
#endif
    constexpr int W = Vec<T>::W;
    for (int l = 0; l < W; ++l) {
        T* __restrict dst =
            out + 2 * ((c0 + static_cast<std::size_t>(l)) * R);
        for (std::size_t k1 = 0; k1 < R; k1 += 4) {
            dst[2 * k1 + 0] = tile[k1 + 0].re[l];
            dst[2 * k1 + 1] = tile[k1 + 0].im[l];
            dst[2 * k1 + 2] = tile[k1 + 1].re[l];
            dst[2 * k1 + 3] = tile[k1 + 1].im[l];
            dst[2 * k1 + 4] = tile[k1 + 2].re[l];
            dst[2 * k1 + 5] = tile[k1 + 2].im[l];
            dst[2 * k1 + 6] = tile[k1 + 3].re[l];
            dst[2 * k1 + 7] = tile[k1 + 3].im[l];
        }
    }
}

template <typename T, std::size_t B>
inline void copyComplexRow(T* __restrict dst, const T* __restrict src) noexcept
{
    std::memcpy(dst, src, 2 * B * sizeof(T));
}

template <typename T, std::size_t B, bool Write>
inline void prefetchComplexRow(const T* ptr) noexcept
{
    constexpr std::size_t kBytes = 2 * B * sizeof(T);
    constexpr std::size_t kLineElems = 64 / sizeof(T);
    constexpr std::size_t kNumLines = (kBytes + 63) / 64;
    for (std::size_t l = 0; l < kNumLines; ++l) {
        if constexpr (Write) {
            SRFFT_PREFETCH_W(ptr + l * kLineElems);
        } else {
            SRFFT_PREFETCH_R(ptr + l * kLineElems);
        }
    }
}

template <typename T, bool F, std::size_t B>
inline void fourStep1L2Strip(const T* __restrict in, T* __restrict out,
                             T* __restrict stripBuf, Vec<T>* __restrict tile,
                             std::size_t R, std::size_t C,
                             const RadixPlan& planR,
                             const std::uint16_t* __restrict permR,
                             const T* __restrict twR,
                             const T* __restrict stepBuf,
                             const T* __restrict anchorBuf) noexcept
{
    constexpr int W = Vec<T>::W;
    for (std::size_t c0 = 0; c0 < C; c0 += B) {
        for (std::size_t r = 0; r < R; ++r) {
            if (r + kPrefetchRows < R) {
                prefetchComplexRow<T, B, false>(
                    in + 2 * ((r + kPrefetchRows) * C + c0));
            }
            copyComplexRow<T, B>(stripBuf + r * (2 * B),
                                 in + 2 * (r * C + c0));
        }

        for (std::size_t bOff = 0; bOff < B;
             bOff += static_cast<std::size_t>(W)) {
            for (std::size_t r = 0; r < R; ++r) {
                const T* __restrict src = stripBuf + r * (2 * B) + 2 * bOff;
                Vec<T>& v = tile[permR[r]];
                for (int l = 0; l < W; ++l) {
                    v.re[l] = src[2 * l];
                    v.im[l] = src[2 * l + 1];
                }
            }
            fftVecInPlace<T, F>(tile, R, planR, twR);
            applyTwiddleInPlace<T>(tile, R, C, c0 + bOff, stepBuf, anchorBuf);
            storeTransposedTile<T>(tile, out, R, c0 + bOff);
        }
    }
}

template <typename T, bool F, std::size_t B>
inline void fourStep2L2Strip(T* __restrict out, T* __restrict stripBuf,
                             Vec<T>* __restrict tile, std::size_t R,
                             std::size_t C, const RadixPlan& planC,
                             const std::uint16_t* __restrict permC,
                             const T* __restrict twC) noexcept
{
    constexpr int W = Vec<T>::W;
    for (std::size_t k1Base = 0; k1Base < R; k1Base += B) {
        for (std::size_t c = 0; c < C; ++c) {
            if (c + kPrefetchRows < C) {
                prefetchComplexRow<T, B, false>(
                    out + 2 * ((c + kPrefetchRows) * R + k1Base));
            }
            copyComplexRow<T, B>(stripBuf + c * (2 * B),
                                 out + 2 * (c * R + k1Base));
        }

        for (std::size_t bOff = 0; bOff < B;
             bOff += static_cast<std::size_t>(W)) {
            for (std::size_t c = 0; c < C; ++c) {
                const T* __restrict src = stripBuf + c * (2 * B) + 2 * bOff;
                Vec<T>& v = tile[permC[c]];
                for (int l = 0; l < W; ++l) {
                    v.re[l] = src[2 * l];
                    v.im[l] = src[2 * l + 1];
                }
            }
            fftVecInPlace<T, F>(tile, C, planC, twC);
            for (std::size_t k2 = 0; k2 < C; ++k2) {
                T* __restrict dst = stripBuf + k2 * (2 * B) + 2 * bOff;
                const Vec<T>& v = tile[k2];
                for (int l = 0; l < W; ++l) {
                    dst[2 * l] = v.re[l];
                    dst[2 * l + 1] = v.im[l];
                }
            }
        }

        for (std::size_t k2 = 0; k2 < C; ++k2) {
            if (k2 + kPrefetchRows < C) {
                prefetchComplexRow<T, B, true>(
                    out + 2 * ((k2 + kPrefetchRows) * R + k1Base));
            }
            copyComplexRow<T, B>(out + 2 * (k2 * R + k1Base),
                                 stripBuf + k2 * (2 * B));
        }
    }
}

// L2-blocked Four-Step FFT using a caller-provided scratch buffer (length >= n
// complex<T>) as a <=256 KiB L2 strip buffer. Reading/writing 256-512 B bursts
// (4-8 cache lines per 4 KiB DRAM row) cuts DRAM row misses & TLB misses up to 8x.
template <typename T, bool F>
void cfftFourStepL2Blocked(const T* __restrict in, T* __restrict out,
                           T* __restrict stripBuf, const T* __restrict tw,
                           std::size_t n) noexcept
{
    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(n, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = tw;
    const T* __restrict twC = tw + twRSize;
    const T* __restrict stepBuf = tw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    alignas(64) Vec<T> tile[kFourStepMaxSubN];

    // Use B = 32 (float) / B = 16 (double): 256 B/row (4 cache lines per 4 KiB
    // DRAM page) keeping the strip buffer at 128 KiB (1/4 of A53's 512 KiB L2)
    // for subN <= 512 so it stays 100% L2-resident without evicting itself.
    if constexpr (sizeof(T) == 4) {
        fourStep1L2Strip<T, F, 32>(in, out, stripBuf, tile, R, C, planR, permR,
                                   twR, stepBuf, anchorBuf);
        fourStep2L2Strip<T, F, 32>(out, stripBuf, tile, R, C, planC, permC,
                                   twC);
    } else {
        fourStep1L2Strip<T, F, 16>(in, out, stripBuf, tile, R, C, planR, permR,
                                   twR, stepBuf, anchorBuf);
        fourStep2L2Strip<T, F, 16>(out, stripBuf, tile, R, C, planC, permC,
                                   twC);
    }
}

template <typename T, bool F>
void cfftFourStep(const T* __restrict in, T* __restrict out,
                  const T* __restrict tw, std::size_t n) noexcept
{
    constexpr int W = Vec<T>::W;

    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(n, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = tw;
    const T* __restrict twC = tw + twRSize;
    const T* __restrict stepBuf = tw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    // Bounded 32 KiB stack tile buffer (1024 * 32 B = 32 KiB)
    alignas(64) Vec<T> tiles[kFourStepMaxSubN];

    // -------------------------------------------------------------------------
    // Step 1: Column FFTs of length R along stride C, multiply by W_N^{k1*c},
    //         and store transposed into out[c * R + k1].
    // -------------------------------------------------------------------------
    if (R <= kFourStepMaxSubN / 2) {
        Vec<T>* __restrict tile0 = tiles;
        Vec<T>* __restrict tile1 = tiles + R;
        constexpr std::size_t B = static_cast<std::size_t>(2 * W);

        for (std::size_t c0 = 0; c0 < C; c0 += B) {
            for (std::size_t r = 0; r < R; ++r) {
                if (r + kPrefetchRows < R) {
                    SRFFT_PREFETCH_R(in + 2 * ((r + kPrefetchRows) * C + c0));
                }
                const T* __restrict src = in + 2 * (r * C + c0);
                const std::size_t d = permR[r];
                Vec<T>& v0 = tile0[d];
                Vec<T>& v1 = tile1[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
                for (int l = 0; l < W; ++l) {
                    v1.re[l] = src[2 * (W + l)];
                    v1.im[l] = src[2 * (W + l) + 1];
                }
            }

            fftVecInPlace<T, F>(tile0, R, planR, twR);
            applyTwiddleInPlace<T>(tile0, R, C, c0, stepBuf, anchorBuf);
            storeTransposedTile<T>(tile0, out, R, c0);

            fftVecInPlace<T, F>(tile1, R, planR, twR);
            applyTwiddleInPlace<T>(tile1, R, C, c0 + W, stepBuf, anchorBuf);
            storeTransposedTile<T>(tile1, out, R, c0 + W);
        }
    } else {
        Vec<T>* __restrict tile0 = tiles;
        constexpr std::size_t B = static_cast<std::size_t>(W);

        for (std::size_t c0 = 0; c0 < C; c0 += B) {
            for (std::size_t r = 0; r < R; ++r) {
                if (r + kPrefetchRows < R) {
                    SRFFT_PREFETCH_R(in + 2 * ((r + kPrefetchRows) * C + c0));
                }
                const T* __restrict src = in + 2 * (r * C + c0);
                const std::size_t d = permR[r];
                Vec<T>& v0 = tile0[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
            }

            fftVecInPlace<T, F>(tile0, R, planR, twR);
            applyTwiddleInPlace<T>(tile0, R, C, c0, stepBuf, anchorBuf);
            storeTransposedTile<T>(tile0, out, R, c0);
        }
    }

    // -------------------------------------------------------------------------
    // Step 2: In-place column FFTs of length C on out[c * R + k1], writing
    //         directly back to out[k2 * R + k1] (natural order, no transpose).
    // -------------------------------------------------------------------------
    if (C <= kFourStepMaxSubN / 2) {
        Vec<T>* __restrict tile0 = tiles;
        Vec<T>* __restrict tile1 = tiles + C;
        constexpr std::size_t B = static_cast<std::size_t>(2 * W);

        for (std::size_t k1Base = 0; k1Base < R; k1Base += B) {
            for (std::size_t c = 0; c < C; ++c) {
                if (c + kPrefetchRows < C) {
                    SRFFT_PREFETCH_R(
                        out + 2 * ((c + kPrefetchRows) * R + k1Base));
                }
                const T* __restrict src = out + 2 * (c * R + k1Base);
                const std::size_t d = permC[c];
                Vec<T>& v0 = tile0[d];
                Vec<T>& v1 = tile1[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
                for (int l = 0; l < W; ++l) {
                    v1.re[l] = src[2 * (W + l)];
                    v1.im[l] = src[2 * (W + l) + 1];
                }
            }

            fftVecInPlace<T, F>(tile0, C, planC, twC);
            fftVecInPlace<T, F>(tile1, C, planC, twC);

            for (std::size_t k2 = 0; k2 < C; ++k2) {
                if (k2 + kPrefetchRows < C) {
                    SRFFT_PREFETCH_W(
                        out + 2 * ((k2 + kPrefetchRows) * R + k1Base));
                }
                T* __restrict dst = out + 2 * (k2 * R + k1Base);
                const Vec<T>& v0 = tile0[k2];
                const Vec<T>& v1 = tile1[k2];
                for (int l = 0; l < W; ++l) {
                    dst[2 * l] = v0.re[l];
                    dst[2 * l + 1] = v0.im[l];
                }
                for (int l = 0; l < W; ++l) {
                    dst[2 * (W + l)] = v1.re[l];
                    dst[2 * (W + l) + 1] = v1.im[l];
                }
            }
        }
    } else {
        Vec<T>* __restrict tile0 = tiles;
        constexpr std::size_t B = static_cast<std::size_t>(W);

        for (std::size_t k1Base = 0; k1Base < R; k1Base += B) {
            for (std::size_t c = 0; c < C; ++c) {
                if (c + kPrefetchRows < C) {
                    SRFFT_PREFETCH_R(
                        out + 2 * ((c + kPrefetchRows) * R + k1Base));
                }
                const T* __restrict src = out + 2 * (c * R + k1Base);
                const std::size_t d = permC[c];
                Vec<T>& v0 = tile0[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
            }

            fftVecInPlace<T, F>(tile0, C, planC, twC);

            for (std::size_t k2 = 0; k2 < C; ++k2) {
                if (k2 + kPrefetchRows < C) {
                    SRFFT_PREFETCH_W(
                        out + 2 * ((k2 + kPrefetchRows) * R + k1Base));
                }
                T* __restrict dst = out + 2 * (k2 * R + k1Base);
                const Vec<T>& v0 = tile0[k2];
                for (int l = 0; l < W; ++l) {
                    dst[2 * l] = v0.re[l];
                    dst[2 * l + 1] = v0.im[l];
                }
            }
        }
    }
}

// =============================================================================
// Fallback Split-Radix Recursion (Only for N > kFourStepMaxN = 1048576)
// =============================================================================

template <typename T, bool F>
void transformRecursionFallback(const T* __restrict in, T* __restrict out,
                                const T* __restrict twiddle, std::size_t offset,
                                std::size_t stride, std::size_t N,
                                std::size_t mask) noexcept
{
    using C = std::complex<T>;
    auto loadC = [&](std::size_t idx) noexcept -> C {
        const std::size_t m = idx & mask;
        return C(in[2 * m], in[2 * m + 1]);
    };
    auto storeC = [&](std::size_t idx, C v) noexcept {
        out[2 * idx] = v.real();
        out[2 * idx + 1] = v.imag();
    };

    switch (N) {
    case 1:
        storeC(0, loadC(offset));
        break;
    case 2: {
        const C y0 = loadC(offset);
        const C y1 = loadC(offset + stride);
        storeC(0, y0 + y1);
        storeC(1, y0 - y1);
        break;
    }
    case 4: {
        const C y0 = loadC(offset);
        const C y1 = loadC(offset + stride);
        const C y2 = loadC(offset + 2 * stride);
        const C y3 = loadC(offset + 3 * stride);
        const C a0 = y0 + y2;
        const C a1 = y0 - y2;
        const C b0 = y1 + y3;
        const C b1 = rot90<C, F>(y1 - y3);
        storeC(0, a0 + b0);
        storeC(1, a1 + b1);
        storeC(2, a0 - b0);
        storeC(3, a1 - b1);
        break;
    }
    case 8: {
        const C y0 = loadC(offset);
        const C y1 = loadC(offset + stride);
        const C y2 = loadC(offset + 2 * stride);
        const C y3 = loadC(offset + 3 * stride);
        const C y4 = loadC(offset + 4 * stride);
        const C y5 = loadC(offset + 5 * stride);
        const C y6 = loadC(offset + 6 * stride);
        const C y7 = loadC(offset + 7 * stride);
        const C s0 = y0 + y4, d0 = y0 - y4;
        const C s1 = y1 + y5, d1 = y1 - y5;
        const C s2 = y2 + y6, d2 = y2 - y6;
        const C s3 = y3 + y7, d3 = y3 - y7;
        const C e0 = s0 + s2, e1 = s0 - s2;
        const C e2 = s1 + s3, e3 = rot90<C, F>(s1 - s3);
        storeC(0, e0 + e2);
        storeC(4, e0 - e2);
        storeC(2, e1 + e3);
        storeC(6, e1 - e3);
        const C t1 = rot45<T, C, F>(d1);
        const C t2 = rot90<C, F>(d2);
        const C t3 = rot135<T, C, F>(d3);
        const C o0 = d0 + t2, o1 = d0 - t2;
        const C o2 = t1 + t3, o3 = rot90<C, F>(t1 - t3);
        storeC(1, o0 + o2);
        storeC(5, o0 - o2);
        storeC(3, o1 + o3);
        storeC(7, o1 - o3);
        break;
    }
    default: {
        transformRecursionFallback<T, F>(in, out, twiddle, offset, 2 * stride,
                                         N / 2, mask);
        transformRecursionFallback<T, F>(in, out + N, twiddle, offset + stride,
                                         4 * stride, N / 4, mask);
        transformRecursionFallback<T, F>(in, out + 3 * (N / 2), twiddle,
                                         offset - stride, 4 * stride, N / 4,
                                         mask);
        const std::size_t q = N / 4;
        T* __restrict p0 = out;
        T* __restrict p1 = out + 2 * q;
        T* __restrict p2 = out + 4 * q;
        T* __restrict p3 = out + 6 * q;

        for (std::size_t i = 0; i < q; ++i) {
            const C u1(p0[2 * i], p0[2 * i + 1]);
            const C u3(p1[2 * i], p1[2 * i + 1]);
            const std::size_t twIdx = i * stride;
            const C w(twiddle[2 * twIdx], twiddle[2 * twIdx + 1]);
            const C z1 = cmul(C(p2[2 * i], p2[2 * i + 1]), w);
            const C z3 = cmulConj(C(p3[2 * i], p3[2 * i + 1]), w);
            const C tSum = z1 + z3;
            const C tDiff = rot90<C, F>(z1 - z3);
            const C o0 = u1 + tSum;
            const C o2 = u1 - tSum;
            const C o1 = u3 + tDiff;
            const C o3 = u3 - tDiff;
            p0[2 * i] = o0.real();
            p0[2 * i + 1] = o0.imag();
            p2[2 * i] = o2.real();
            p2[2 * i + 1] = o2.imag();
            p1[2 * i] = o1.real();
            p1[2 * i + 1] = o1.imag();
            p3[2 * i] = o3.real();
            p3[2 * i + 1] = o3.imag();
        }
        break;
    }
    }
}

// =============================================================================
// L1/L2-Resident Stockham Auto-Sort Mixed Radix-8/4 Engine
// Zero bit-reversal, zero register spilling, 100% unit-stride NEON across
// Stage 0 and all subsequent stages, ping-ponging between `out` and `scratch`.
// =============================================================================

template <typename T, bool F>
inline void stockhamStage0Radix8(const T* __restrict in, T* __restrict dst,
                                 std::size_t n) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;
    const std::size_t q = n / 8;

    const T* __restrict s0 = in;
    const T* __restrict s1 = in + 2 * q;
    const T* __restrict s2 = in + 4 * q;
    const T* __restrict s3 = in + 6 * q;
    const T* __restrict s4 = in + 8 * q;
    const T* __restrict s5 = in + 10 * q;
    const T* __restrict s6 = in + 12 * q;
    const T* __restrict s7 = in + 14 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        Vec<T> v0, v1, v2, v3, v4, v5, v6, v7;
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = 2 * (j + static_cast<std::size_t>(l));
            v0.re[l] = s0[idx];
            v0.im[l] = s0[idx + 1];
            v1.re[l] = s1[idx];
            v1.im[l] = s1[idx + 1];
            v2.re[l] = s2[idx];
            v2.im[l] = s2[idx + 1];
            v3.re[l] = s3[idx];
            v3.im[l] = s3[idx + 1];
            v4.re[l] = s4[idx];
            v4.im[l] = s4[idx + 1];
            v5.re[l] = s5[idx];
            v5.im[l] = s5[idx + 1];
            v6.re[l] = s6[idx];
            v6.im[l] = s6[idx + 1];
            v7.re[l] = s7[idx];
            v7.im[l] = s7[idx + 1];
        }

        Vec<T> o0, o1, o2, o3, o4, o5, o6, o7;
        for (int l = 0; l < W; ++l) {
            const T r0 = v0.re[l], i0 = v0.im[l];
            const T r1 = v1.re[l], i1 = v1.im[l];
            const T r2 = v2.re[l], i2 = v2.im[l];
            const T r3 = v3.re[l], i3 = v3.im[l];
            const T r4 = v4.re[l], i4 = v4.im[l];
            const T r5 = v5.re[l], i5 = v5.im[l];
            const T r6 = v6.re[l], i6 = v6.im[l];
            const T r7 = v7.re[l], i7 = v7.im[l];

            const T t_s0r = r0 + r4, t_s0i = i0 + i4;
            const T d0r = r0 - r4, d0i = i0 - i4;
            const T t_s1r = r1 + r5, t_s1i = i1 + i5;
            const T d1r = r1 - r5, d1i = i1 - i5;
            const T t_s2r = r2 + r6, t_s2i = i2 + i6;
            const T d2r = r2 - r6, d2i = i2 - i6;
            const T t_s3r = r3 + r7, t_s3i = i3 + i7;
            const T d3r = r3 - r7, d3i = i3 - i7;

            const T e0r = t_s0r + t_s2r, e0i = t_s0i + t_s2i;
            const T e1r = t_s0r - t_s2r, e1i = t_s0i - t_s2i;
            const T e2r = t_s1r + t_s3r, e2i = t_s1i + t_s3i;
            const T esr = t_s1r - t_s3r, esi = t_s1i - t_s3i;
            const T e3r = F ? -esi : esi;
            const T e3i = F ? esr : -esr;

            o0.re[l] = e0r + e2r;
            o0.im[l] = e0i + e2i;
            o4.re[l] = e0r - e2r;
            o4.im[l] = e0i - e2i;
            o2.re[l] = e1r + e3r;
            o2.im[l] = e1i + e3i;
            o6.re[l] = e1r - e3r;
            o6.im[l] = e1i - e3i;

            const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
            const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
            const T t2r = F ? -d2i : d2i;
            const T t2i = F ? d2r : -d2r;
            const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
            const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

            const T u0r = d0r + t2r, u0i = d0i + t2i;
            const T u1r = d0r - t2r, u1i = d0i - t2i;
            const T u2r = t1r + t3r, u2i = t1i + t3i;
            const T usr = t1r - t3r, usi = t1i - t3i;
            const T u3r = F ? -usi : usi;
            const T u3i = F ? usr : -usr;

            o1.re[l] = u0r + u2r;
            o1.im[l] = u0i + u2i;
            o5.re[l] = u0r - u2r;
            o5.im[l] = u0i - u2i;
            o3.re[l] = u1r + u3r;
            o3.im[l] = u1i + u3i;
            o7.re[l] = u1r - u3r;
            o7.im[l] = u1i - u3i;
        }

        for (int l = 0; l < W; ++l) {
            T* __restrict d = dst + 16 * (j + static_cast<std::size_t>(l));
            d[0] = o0.re[l];
            d[1] = o0.im[l];
            d[2] = o1.re[l];
            d[3] = o1.im[l];
            d[4] = o2.re[l];
            d[5] = o2.im[l];
            d[6] = o3.re[l];
            d[7] = o3.im[l];
            d[8] = o4.re[l];
            d[9] = o4.im[l];
            d[10] = o5.re[l];
            d[11] = o5.im[l];
            d[12] = o6.re[l];
            d[13] = o6.im[l];
            d[14] = o7.re[l];
            d[15] = o7.im[l];
        }
    }
}

template <typename T, bool F>
inline void stockhamStage0Radix4(const T* __restrict in, T* __restrict dst,
                                 std::size_t n) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t q = n / 4;

    const T* __restrict s0 = in;
    const T* __restrict s1 = in + 2 * q;
    const T* __restrict s2 = in + 4 * q;
    const T* __restrict s3 = in + 6 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        Vec<T> v0, v1, v2, v3;
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = 2 * (j + static_cast<std::size_t>(l));
            v0.re[l] = s0[idx];
            v0.im[l] = s0[idx + 1];
            v1.re[l] = s1[idx];
            v1.im[l] = s1[idx + 1];
            v2.re[l] = s2[idx];
            v2.im[l] = s2[idx + 1];
            v3.re[l] = s3[idx];
            v3.im[l] = s3[idx + 1];
        }

        Vec<T> o0, o1, o2, o3;
        for (int l = 0; l < W; ++l) {
            const T a0r = v0.re[l] + v2.re[l], a0i = v0.im[l] + v2.im[l];
            const T a1r = v0.re[l] - v2.re[l], a1i = v0.im[l] - v2.im[l];
            const T b0r = v1.re[l] + v3.re[l], b0i = v1.im[l] + v3.im[l];
            const T d1r = v1.re[l] - v3.re[l], d1i = v1.im[l] - v3.im[l];
            const T b1r = F ? -d1i : d1i;
            const T b1i = F ? d1r : -d1r;
            o0.re[l] = a0r + b0r;
            o0.im[l] = a0i + b0i;
            o1.re[l] = a1r + b1r;
            o1.im[l] = a1i + b1i;
            o2.re[l] = a0r - b0r;
            o2.im[l] = a0i - b0i;
            o3.re[l] = a1r - b1r;
            o3.im[l] = a1i - b1i;
        }

        for (int l = 0; l < W; ++l) {
            T* __restrict d = dst + 8 * (j + static_cast<std::size_t>(l));
            d[0] = o0.re[l];
            d[1] = o0.im[l];
            d[2] = o1.re[l];
            d[3] = o1.im[l];
            d[4] = o2.re[l];
            d[5] = o2.im[l];
            d[6] = o3.re[l];
            d[7] = o3.im[l];
        }
    }
}

template <typename T, bool F>
SRFFT_NOINLINE void
stockhamRadix4Block(const T* __restrict s0, const T* __restrict s1,
                    const T* __restrict s2, const T* __restrict s3,
                    T* __restrict d0, T* __restrict d1, T* __restrict d2,
                    T* __restrict d3, const T* __restrict tw,
                    std::size_t m) noexcept
{
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;

    for (std::size_t k = 0; k < m; ++k) {
        const T y0r = s0[2 * k], y0i = s0[2 * k + 1];

        const T x1r = s1[2 * k], x1i = s1[2 * k + 1];
        const T y1r = x1r * w1r[k] - x1i * w1i[k];
        const T y1i = x1r * w1i[k] + x1i * w1r[k];

        const T x2r = s2[2 * k], x2i = s2[2 * k + 1];
        const T y2r = x2r * w2r[k] - x2i * w2i[k];
        const T y2i = x2r * w2i[k] + x2i * w2r[k];

        const T x3r = s3[2 * k], x3i = s3[2 * k + 1];
        const T y3r = x3r * w3r[k] - x3i * w3i[k];
        const T y3i = x3r * w3i[k] + x3i * w3r[k];

        const T a0r = y0r + y2r, a0i = y0i + y2i;
        const T a1r = y0r - y2r, a1i = y0i - y2i;
        const T b0r = y1r + y3r, b0i = y1i + y3i;
        const T d1r = y1r - y3r, d1i = y1i - y3i;
        const T b1r = F ? -d1i : d1i;
        const T b1i = F ? d1r : -d1r;

        d0[2 * k] = a0r + b0r;
        d0[2 * k + 1] = a0i + b0i;
        d1[2 * k] = a1r + b1r;
        d1[2 * k + 1] = a1i + b1i;
        d2[2 * k] = a0r - b0r;
        d2[2 * k + 1] = a0i - b0i;
        d3[2 * k] = a1r - b1r;
        d3[2 * k + 1] = a1i - b1i;
    }
}

template <typename T, bool F>
inline void stockhamStageRadix4(const T* __restrict src, T* __restrict dst,
                                std::size_t n, std::size_t m,
                                const T* __restrict tw) noexcept
{
    const std::size_t q = n / (4 * m);
    const std::size_t inStride = 2 * (q * m);
    const std::size_t outStep = 8 * m;

    for (std::size_t j = 0; j < q; ++j) {
        const T* s0 = src + 2 * (j * m);
        T* d0 = dst + j * outStep;
        stockhamRadix4Block<T, F>(s0, s0 + inStride, s0 + 2 * inStride,
                                  s0 + 3 * inStride, d0, d0 + 2 * m,
                                  d0 + 4 * m, d0 + 6 * m, tw, m);
    }
}

template <typename T, bool F>
SRFFT_NOINLINE void
stockhamRadix8Block(const T* __restrict s0, const T* __restrict s1,
                    const T* __restrict s2, const T* __restrict s3,
                    const T* __restrict s4, const T* __restrict s5,
                    const T* __restrict s6, const T* __restrict s7,
                    T* __restrict d0, T* __restrict d1, T* __restrict d2,
                    T* __restrict d3, T* __restrict d4, T* __restrict d5,
                    T* __restrict d6, T* __restrict d7, const T* __restrict tw,
                    std::size_t m) noexcept
{
    constexpr T c = invSqrt2<T>;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;
    const T* __restrict w4r = tw + 6 * m;
    const T* __restrict w4i = tw + 7 * m;
    const T* __restrict w5r = tw + 8 * m;
    const T* __restrict w5i = tw + 9 * m;
    const T* __restrict w6r = tw + 10 * m;
    const T* __restrict w6i = tw + 11 * m;
    const T* __restrict w7r = tw + 12 * m;
    const T* __restrict w7i = tw + 13 * m;

    for (std::size_t k = 0; k < m; ++k) {
        const T y0r = s0[2 * k], y0i = s0[2 * k + 1];
        const T y4r = s4[2 * k] * w4r[k] - s4[2 * k + 1] * w4i[k];
        const T y4i = s4[2 * k] * w4i[k] + s4[2 * k + 1] * w4r[k];
        const T t_s0r = y0r + y4r, t_s0i = y0i + y4i;
        const T d0r = y0r - y4r, d0i = y0i - y4i;

        const T y2r = s2[2 * k] * w2r[k] - s2[2 * k + 1] * w2i[k];
        const T y2i = s2[2 * k] * w2i[k] + s2[2 * k + 1] * w2r[k];
        const T y6r = s6[2 * k] * w6r[k] - s6[2 * k + 1] * w6i[k];
        const T y6i = s6[2 * k] * w6i[k] + s6[2 * k + 1] * w6r[k];
        const T t_s2r = y2r + y6r, t_s2i = y2i + y6i;
        const T d2r = y2r - y6r, d2i = y2i - y6i;

        const T y1r = s1[2 * k] * w1r[k] - s1[2 * k + 1] * w1i[k];
        const T y1i = s1[2 * k] * w1i[k] + s1[2 * k + 1] * w1r[k];
        const T y5r = s5[2 * k] * w5r[k] - s5[2 * k + 1] * w5i[k];
        const T y5i = s5[2 * k] * w5i[k] + s5[2 * k + 1] * w5r[k];
        const T t_s1r = y1r + y5r, t_s1i = y1i + y5i;
        const T d1r = y1r - y5r, d1i = y1i - y5i;

        const T y3r = s3[2 * k] * w3r[k] - s3[2 * k + 1] * w3i[k];
        const T y3i = s3[2 * k] * w3i[k] + s3[2 * k + 1] * w3r[k];
        const T y7r = s7[2 * k] * w7r[k] - s7[2 * k + 1] * w7i[k];
        const T y7i = s7[2 * k] * w7i[k] + s7[2 * k + 1] * w7r[k];
        const T t_s3r = y3r + y7r, t_s3i = y3i + y7i;
        const T d3r = y3r - y7r, d3i = y3i - y7i;

        const T e0r = t_s0r + t_s2r, e0i = t_s0i + t_s2i;
        const T e1r = t_s0r - t_s2r, e1i = t_s0i - t_s2i;
        const T e2r = t_s1r + t_s3r, e2i = t_s1i + t_s3i;
        const T esr = t_s1r - t_s3r, esi = t_s1i - t_s3i;
        const T e3r = F ? -esi : esi;
        const T e3i = F ? esr : -esr;

        d0[2 * k] = e0r + e2r;
        d0[2 * k + 1] = e0i + e2i;
        d4[2 * k] = e0r - e2r;
        d4[2 * k + 1] = e0i - e2i;
        d2[2 * k] = e1r + e3r;
        d2[2 * k + 1] = e1i + e3i;
        d6[2 * k] = e1r - e3r;
        d6[2 * k + 1] = e1i - e3i;

        const T t1r = F ? (d1r - d1i) * c : (d1r + d1i) * c;
        const T t1i = F ? (d1r + d1i) * c : (-d1r + d1i) * c;
        const T t2r = F ? -d2i : d2i;
        const T t2i = F ? d2r : -d2r;
        const T t3r = F ? (-d3r - d3i) * c : (-d3r + d3i) * c;
        const T t3i = F ? (d3r - d3i) * c : (-d3r - d3i) * c;

        const T u0r = d0r + t2r, u0i = d0i + t2i;
        const T u1r = d0r - t2r, u1i = d0i - t2i;
        const T u2r = t1r + t3r, u2i = t1i + t3i;
        const T usr = t1r - t3r, usi = t1i - t3i;
        const T u3r = F ? -usi : usi;
        const T u3i = F ? usr : -usr;

        d1[2 * k] = u0r + u2r;
        d1[2 * k + 1] = u0i + u2i;
        d5[2 * k] = u0r - u2r;
        d5[2 * k + 1] = u0i - u2i;
        d3[2 * k] = u1r + u3r;
        d3[2 * k + 1] = u1i + u3i;
        d7[2 * k] = u1r - u3r;
        d7[2 * k + 1] = u1i - u3i;
    }
}

template <typename T, bool F>
inline void stockhamStageRadix8(const T* __restrict src, T* __restrict dst,
                                std::size_t n, std::size_t m,
                                const T* __restrict tw) noexcept
{
    const std::size_t q = n / (8 * m);
    const std::size_t inStride = 2 * (q * m);
    const std::size_t outStep = 16 * m;

    for (std::size_t j = 0; j < q; ++j) {
        const T* s0 = src + 2 * (j * m);
        T* d0 = dst + j * outStep;
        stockhamRadix8Block<T, F>(
            s0, s0 + inStride, s0 + 2 * inStride, s0 + 3 * inStride,
            s0 + 4 * inStride, s0 + 5 * inStride, s0 + 6 * inStride,
            s0 + 7 * inStride, d0, d0 + 2 * m, d0 + 4 * m, d0 + 6 * m,
            d0 + 8 * m, d0 + 10 * m, d0 + 12 * m, d0 + 14 * m, tw, m);
    }
}

template <typename T, bool F>
void cfftStockham(const T* __restrict in, T* __restrict out,
                  T* __restrict scratch, const T* __restrict tw,
                  std::size_t n) noexcept
{
    const RadixPlan plan = makeRadixPlan(n);
    T* curDst = (plan.numStages & 1) ? out : scratch;
    T* nextDst = (plan.numStages & 1) ? scratch : out;

    if (plan.radices[0] == 8) {
        stockhamStage0Radix8<T, F>(in, curDst, n);
    } else {
        stockhamStage0Radix4<T, F>(in, curDst, n);
    }

    T* curSrc = curDst;
    curDst = nextDst;

    std::size_t m = static_cast<std::size_t>(plan.radices[0]);
    std::size_t twOff = 0;
    for (int s = 1; s < plan.numStages; ++s) {
        if (plan.radices[s] == 8) {
            stockhamStageRadix8<T, F>(curSrc, curDst, n, m, tw + twOff);
            twOff += 14 * m;
            m *= 8;
        } else {
            stockhamStageRadix4<T, F>(curSrc, curDst, n, m, tw + twOff);
            twOff += 6 * m;
            m *= 4;
        }
        T* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }
}

// =============================================================================
// Core CFFT Dispatch (Raw Interleaved T* In/Out — Zero Copy for Both CFFT/RFFT)
// =============================================================================

template <typename T, bool F>
void cfftCore(const T* __restrict in, T* __restrict out,
              const T* __restrict tw, std::size_t nfft,
              T* __restrict scratch = nullptr) noexcept
{
    if (nfft <= 8) {
        switch (nfft) {
        case 1:
            cfftBase1<T, F>(in, out);
            return;
        case 2:
            cfftBase2<T, F>(in, out);
            return;
        case 4:
            cfftBase4<T, F>(in, out);
            return;
        case 8:
            cfftBase8<T, F>(in, out);
            return;
        default:
            return;
        }
    }

    if (nfft < kFourStepMinN<T>) {
        if constexpr (sizeof(T) == 4) {
            if (scratch != nullptr) {
                cfftStockham<T, F>(in, out, scratch, tw, nfft);
                return;
            }
            constexpr std::size_t kStackStockhamMaxN = 2048;
            if (nfft <= kStackStockhamMaxN) {
                alignas(64) T stackScratch[2 * kStackStockhamMaxN];
                cfftStockham<T, F>(in, out, stackScratch, tw, nfft);
                return;
            }
        }
        cfftL1Iterative<T, F>(in, out, tw, nfft);
        return;
    }

    if (nfft <= kFourStepMaxN) {
        // Use L2 strip blocking only once the array approaches/exceeds L2
        // (>= 256 KiB); smaller Four-Step transforms stay faster directly in L1/L2.
        if (scratch != nullptr && nfft >= kL2BlockedMinN<T>) {
            cfftFourStepL2Blocked<T, F>(in, out, scratch, tw, nfft);
        } else {
            cfftFourStep<T, F>(in, out, tw, nfft);
        }
        return;
    }

    transformRecursionFallback<T, F>(in, out, tw, 0, 1, nfft, nfft - 1);
}

template <typename T, bool F = false>
void cfftForward(const std::complex<T>* in, std::complex<T>* out,
                 const std::complex<T>* twiddle, std::size_t nfft) noexcept
{
    cfftCore<T, F>(reinterpret_cast<const T*>(in), reinterpret_cast<T*>(out),
                   reinterpret_cast<const T*>(twiddle), nfft);
}

template <typename T, bool F = true>
void cfftInverse(const std::complex<T>* in, std::complex<T>* out,
                 const std::complex<T>* twiddle, std::size_t nfft) noexcept
{
    cfftCore<T, F>(reinterpret_cast<const T*>(in), reinterpret_cast<T*>(out),
                   reinterpret_cast<const T*>(twiddle), nfft);
}

// =============================================================================
// Zero-Copy, Vectorized RFFT Forward & Inverse
// =============================================================================

template <typename T>
SRFFT_NOINLINE void rfftForwardUnscramble(T* __restrict outRaw,
                                          const T* __restrict twRe,
                                          const T* __restrict twIm,
                                          std::size_t nfft) noexcept
{
    constexpr std::size_t B = (sizeof(T) == 4) ? 32 : 16;
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

    const T dcR = outRaw[0];
    const T dcI = outRaw[1];
    outRaw[0] = dcR + dcI;
    outRaw[1] = T(0);
    outRaw[2 * halfN] = dcR - dcI;
    outRaw[2 * halfN + 1] = T(0);

    if (quarterN == 0) {
        return;
    }

    alignas(64) T br[B], bi[B], oHiR[B], oHiI[B];

    // L1-blocked runtime-bound loops so GCC's loop vectorizer emits 100%
    // 4-wide NEON ld2/tbl/fmla/st2 instead of unrolling a tiny fixed loop to scalar.
    for (std::size_t idx = 1; idx < quarterN; idx += B) {
        const std::size_t cnt = (idx + B <= quarterN) ? B : (quarterN - idx);
        const T* __restrict pHi = outRaw + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            br[r] = pHi[2 * k];
            bi[r] = pHi[2 * k + 1];
        }

        T* __restrict pLo = outRaw + 2 * idx;
        const T* __restrict wr = twRe + idx;
        const T* __restrict wi = twIm + idx;
        for (std::size_t k = 0; k < cnt; ++k) {
            const T aR = pLo[2 * k];
            const T aI = pLo[2 * k + 1];
            const T bR = br[k];
            const T bI = bi[k];
            const T er = T(0.5) * (aR + bR);
            const T ei = T(0.5) * (aI - bI);
            const T orr = T(0.5) * (aI + bI);
            const T ori = T(-0.5) * (aR - bR);
            const T tr = orr * wr[k] - ori * wi[k];
            const T ti = orr * wi[k] + ori * wr[k];
            pLo[2 * k] = er + tr;
            pLo[2 * k + 1] = ei + ti;
            oHiR[k] = er - tr;
            oHiI[k] = -(ei - ti);
        }

        T* __restrict dHi = outRaw + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            dHi[2 * k] = oHiR[r];
            dHi[2 * k + 1] = oHiI[r];
        }
    }

    outRaw[2 * quarterN + 1] = -outRaw[2 * quarterN + 1];
}

// =============================================================================
// Fused Four-Step RFFT Forward (Step 2 + Unscramble) & Inverse (Pack + Step 1)
// Eliminates the separate 4 MiB DRAM unscramble/pack pass and replaces the
// 1 MiB RFFT twiddle table read with an 8 KiB L1-resident factorized table.
// =============================================================================

template <typename T, std::size_t B>
void rfftForwardFourStepFusedImpl(const T* __restrict in, T* __restrict out,
                                  T* __restrict stripBuf,
                                  const T* __restrict cfftTw,
                                  const T* __restrict rfftTw,
                                  std::size_t halfN) noexcept
{
    constexpr int W = Vec<T>::W;

    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(halfN, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = cfftTw;
    const T* __restrict twC = cfftTw + twRSize;
    const T* __restrict stepBuf = cfftTw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const T* __restrict rowRe = rfftTw;
    const T* __restrict rowIm = rowRe + C;
    const T* __restrict colRe = rowIm + C;
    const T* __restrict colIm = colRe + R;

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    alignas(64) Vec<T> tile[kFourStepMaxSubN];

    // Step 1: L2-blocked column FFTs (in -> out)
    if (C >= 128) {
        constexpr std::size_t kStep1B = (sizeof(T) == 4) ? 32 : 16;
        fourStep1L2Strip<T, false, kStep1B>(in, out, stripBuf, tile, R, C,
                                            planR, permR, twR, stepBuf,
                                            anchorBuf);
    } else {
        constexpr std::size_t kStep1B = (sizeof(T) == 4) ? 16 : 8;
        fourStep1L2Strip<T, false, kStep1B>(in, out, stripBuf, tile, R, C,
                                            planR, permR, twR, stepBuf,
                                            anchorBuf);
    }

    // Step 2: paired mirror strips (stripA + stripB = 2 * B * C complex)
    // with RFFT unscramble fused directly into the scatter back to `out`.
    T* __restrict stripA = stripBuf;
    T* __restrict stripB = stripBuf + 2 * B * C;

    auto fftStripInPlace = [&](T* __restrict strip) noexcept {
        for (std::size_t bOff = 0; bOff < B;
             bOff += static_cast<std::size_t>(W)) {
            for (std::size_t c = 0; c < C; ++c) {
                const T* __restrict src = strip + c * (2 * B) + 2 * bOff;
                Vec<T>& v = tile[permC[c]];
                for (int l = 0; l < W; ++l) {
                    v.re[l] = src[2 * l];
                    v.im[l] = src[2 * l + 1];
                }
            }
            fftVecInPlace<T, false>(tile, C, planC, twC);
            for (std::size_t k2 = 0; k2 < C; ++k2) {
                T* __restrict dst = strip + k2 * (2 * B) + 2 * bOff;
                const Vec<T>& v = tile[k2];
                for (int l = 0; l < W; ++l) {
                    dst[2 * l] = v.re[l];
                    dst[2 * l + 1] = v.im[l];
                }
            }
        }
    };

    const std::size_t numPairs = R / (2 * B);
    alignas(16) T rowOutA[2 * B];
    alignas(16) T rowOutB[2 * B];

    // Bulk mirror pairs: kA = [1 + p*B .. (p+1)*B], kB = [R - (p+1)*B .. R - p*B - 1]
    for (std::size_t p = 0; p + 1 < numPairs; ++p) {
        const std::size_t kA = 1 + p * B;
        const std::size_t kB = R - (p + 1) * B;

        for (std::size_t c = 0; c < C; ++c) {
            if (c + kPrefetchRows < C) {
                prefetchComplexRow<T, B, false>(
                    out + 2 * ((c + kPrefetchRows) * R + kA));
            }
            copyComplexRow<T, B>(stripA + c * (2 * B),
                                 out + 2 * (c * R + kA));
        }
        fftStripInPlace(stripA);

        for (std::size_t c = 0; c < C; ++c) {
            if (c + kPrefetchRows < C) {
                prefetchComplexRow<T, B, false>(
                    out + 2 * ((c + kPrefetchRows) * R + kB));
            }
            copyComplexRow<T, B>(stripB + c * (2 * B),
                                 out + 2 * (c * R + kB));
        }
        fftStripInPlace(stripB);

        // Fused unscramble + scatter for all rows k2 = 0 .. C - 1
        alignas(16) T ar[B], ai[B], br[B], bi[B];
        alignas(16) T oAr[B], oAi[B], oBr[B], oBi[B];
        const T* __restrict cReA = colRe + kA;
        const T* __restrict cImA = colIm + kA;

        for (std::size_t k2 = 0; k2 < C; ++k2) {
            const std::size_t k2Mir = C - 1 - k2;
            if (k2 + kPrefetchRows < C) {
                prefetchComplexRow<T, B, true>(
                    out + 2 * ((k2 + kPrefetchRows) * R + kA));
            }
            if (k2Mir >= kPrefetchRows) {
                prefetchComplexRow<T, B, true>(
                    out + 2 * ((k2Mir - kPrefetchRows) * R + kB));
            }

            const T* __restrict sA = stripA + k2 * (2 * B);
            const T* __restrict sB = stripB + k2Mir * (2 * B);
            const T wrRow = rowRe[k2];
            const T wiRow = rowIm[k2];

#if defined(SRFFT_USE_AARCH64_NEON)
            if constexpr (sizeof(T) == 4) {
                const float32x4_t vWrRow = vdupq_n_f32(wrRow);
                const float32x4_t vWiRow = vdupq_n_f32(wiRow);
                const float32x4_t vHalf = vdupq_n_f32(0.5f);
                const float32x4_t vNegHalf = vdupq_n_f32(-0.5f);
                float* __restrict dA = out + 2 * (k2 * R + kA);
                float* __restrict dB = out + 2 * (k2Mir * R + kB);
                for (std::size_t u = 0; u < B; u += 4) {
                    const std::size_t uMirBase = B - u - 4;
                    const float32x4x2_t a = vld2q_f32(sA + 2 * u);
                    const float32x4x2_t bRaw = vld2q_f32(sB + 2 * uMirBase);
                    const float32x4_t br = neonRev4(bRaw.val[0]);
                    const float32x4_t bi = neonRev4(bRaw.val[1]);

                    const float32x4_t cRe = vld1q_f32(cReA + u);
                    const float32x4_t cIm = vld1q_f32(cImA + u);
                    const float32x4_t wr =
                        vfmsq_f32(vmulq_f32(vWrRow, cRe), vWiRow, cIm);
                    const float32x4_t wi =
                        vfmaq_f32(vmulq_f32(vWrRow, cIm), vWiRow, cRe);

                    const float32x4_t er =
                        vmulq_f32(vHalf, vaddq_f32(a.val[0], br));
                    const float32x4_t ei =
                        vmulq_f32(vHalf, vsubq_f32(a.val[1], bi));
                    const float32x4_t orr =
                        vmulq_f32(vHalf, vaddq_f32(a.val[1], bi));
                    const float32x4_t ori =
                        vmulq_f32(vNegHalf, vsubq_f32(a.val[0], br));

                    const float32x4_t tr =
                        vfmsq_f32(vmulq_f32(orr, wr), ori, wi);
                    const float32x4_t ti =
                        vfmaq_f32(vmulq_f32(orr, wi), ori, wr);

                    float32x4x2_t oA, oB;
                    oA.val[0] = vaddq_f32(er, tr);
                    oA.val[1] = vaddq_f32(ei, ti);
                    vst2q_f32(dA + 2 * u, oA);
                    oB.val[0] = neonRev4(vsubq_f32(er, tr));
                    oB.val[1] = neonRev4(vsubq_f32(ti, ei));
                    vst2q_f32(dB + 2 * uMirBase, oB);
                }
                continue;
            }
#endif

            for (std::size_t u = 0; u < B; ++u) {
                ar[u] = sA[2 * u];
                ai[u] = sA[2 * u + 1];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                br[u] = sB[2 * uMir];
                bi[u] = sB[2 * uMir + 1];
            }

            for (std::size_t u = 0; u < B; ++u) {
                const T wr = wrRow * cReA[u] - wiRow * cImA[u];
                const T wi = wrRow * cImA[u] + wiRow * cReA[u];
                const T er = T(0.5) * (ar[u] + br[u]);
                const T ei = T(0.5) * (ai[u] - bi[u]);
                const T orr = T(0.5) * (ai[u] + bi[u]);
                const T ori = T(-0.5) * (ar[u] - br[u]);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                oAr[u] = er + tr;
                oAi[u] = ei + ti;
                oBr[u] = er - tr;
                oBi[u] = -(ei - ti);
            }

            for (std::size_t u = 0; u < B; ++u) {
                rowOutA[2 * u] = oAr[u];
                rowOutA[2 * u + 1] = oAi[u];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                rowOutB[2 * uMir] = oBr[u];
                rowOutB[2 * uMir + 1] = oBi[u];
            }
            copyComplexRow<T, B>(out + 2 * (k2 * R + kA), rowOutA);
            copyComplexRow<T, B>(out + 2 * (k2Mir * R + kB), rowOutB);
        }
    }

    // Final pair:
    //   stripA: slot 0 = col 0,       slots 1..B-1 = cols [R/2 - B + 1 .. R/2 - 1]
    //   stripB: slot 0 = col R/2,     slots 1..B-1 = cols [R/2 + 1 .. R/2 + B - 1]
    {
        const std::size_t kATail = R / 2 - B + 1;
        const std::size_t kBTail = R / 2;

        for (std::size_t c = 0; c < C; ++c) {
            T* __restrict dA = stripA + c * (2 * B);
            const T* __restrict src0 = out + 2 * (c * R);
            dA[0] = src0[0];
            dA[1] = src0[1];
            std::memcpy(dA + 2, out + 2 * (c * R + kATail),
                        2 * (B - 1) * sizeof(T));
        }
        fftStripInPlace(stripA);

        for (std::size_t c = 0; c < C; ++c) {
            copyComplexRow<T, B>(stripB + c * (2 * B),
                                 out + 2 * (c * R + kBTail));
        }
        fftStripInPlace(stripB);

        // Unscramble paired slots u = 1 .. B - 1 across all k2 = 0 .. C - 1
        for (std::size_t k2 = 0; k2 < C; ++k2) {
            const std::size_t k2Mir = C - 1 - k2;
            const T* __restrict sA = stripA + k2 * (2 * B);
            const T* __restrict sB = stripB + k2Mir * (2 * B);
            T* __restrict dA = out + 2 * (k2 * R + kATail);
            T* __restrict dB = out + 2 * (k2Mir * R + R / 2 + 1);

            const T wrRow = rowRe[k2];
            const T wiRow = rowIm[k2];
            for (std::size_t u = 1; u < B; ++u) {
                const std::size_t colIdx = kATail + (u - 1);
                const std::size_t uMir = B - u;
                const T ar = sA[2 * u], ai = sA[2 * u + 1];
                const T br = sB[2 * uMir], bi = sB[2 * uMir + 1];
                const T wr = wrRow * colRe[colIdx] - wiRow * colIm[colIdx];
                const T wi = wrRow * colIm[colIdx] + wiRow * colRe[colIdx];
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                dA[2 * (u - 1)] = er + tr;
                dA[2 * (u - 1) + 1] = ei + ti;
                dB[2 * (uMir - 1)] = er - tr;
                dB[2 * (uMir - 1) + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col 0 (stripA slot 0)
        {
            const T dcR = stripA[0], dcI = stripA[1];
            out[0] = dcR + dcI;
            out[1] = T(0);
            out[2 * halfN] = dcR - dcI;
            out[2 * halfN + 1] = T(0);

            const std::size_t halfC = C / 2;
            out[2 * (halfC * R)] = stripA[halfC * (2 * B)];
            out[2 * (halfC * R) + 1] = -stripA[halfC * (2 * B) + 1];

            for (std::size_t k2 = 1; k2 < halfC; ++k2) {
                const std::size_t k2Mir = C - k2;
                const T ar = stripA[k2 * (2 * B)];
                const T ai = stripA[k2 * (2 * B) + 1];
                const T br = stripA[k2Mir * (2 * B)];
                const T bi = stripA[k2Mir * (2 * B) + 1];
                const T wr = rowRe[k2], wi = rowIm[k2];
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                out[2 * (k2 * R)] = er + tr;
                out[2 * (k2 * R) + 1] = ei + ti;
                out[2 * (k2Mir * R)] = er - tr;
                out[2 * (k2Mir * R) + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col R/2 (stripB slot 0)
        {
            const std::size_t halfC = C / 2;
            const T cR = colRe[R / 2], cI = colIm[R / 2];
            for (std::size_t k2 = 0; k2 < halfC; ++k2) {
                const std::size_t k2Mir = C - 1 - k2;
                const T ar = stripB[k2 * (2 * B)];
                const T ai = stripB[k2 * (2 * B) + 1];
                const T br = stripB[k2Mir * (2 * B)];
                const T bi = stripB[k2Mir * (2 * B) + 1];
                const T wr = rowRe[k2] * cR - rowIm[k2] * cI;
                const T wi = rowRe[k2] * cI + rowIm[k2] * cR;
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                out[2 * (k2 * R + R / 2)] = er + tr;
                out[2 * (k2 * R + R / 2) + 1] = ei + ti;
                out[2 * (k2Mir * R + R / 2)] = er - tr;
                out[2 * (k2Mir * R + R / 2) + 1] = -(ei - ti);
            }
        }
    }
}

template <typename T, std::size_t B>
void rfftInverseFourStepFusedImpl(const T* __restrict in, T* __restrict out,
                                  T* __restrict stripBuf,
                                  const T* __restrict cfftTw,
                                  const T* __restrict rfftTw, std::size_t halfN,
                                  T scale) noexcept
{
    constexpr int W = Vec<T>::W;

    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(halfN, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = cfftTw;
    const T* __restrict twC = cfftTw + twRSize;
    const T* __restrict stepBuf = cfftTw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const T* __restrict rowRe = rfftTw;
    const T* __restrict rowIm = rowRe + R;
    const T* __restrict colRe = rowIm + R;
    const T* __restrict colIm = colRe + C;

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    alignas(64) Vec<T> tile[kFourStepMaxSubN];

    // Step 1: paired mirror strips with RFFT pack (+ optional 1/N scale)
    // fused directly into the gather from `in` -> L2 `stripA`/`stripB`.
    T* __restrict stripA = stripBuf;
    T* __restrict stripB = stripBuf + 2 * B * R;

    auto processContiguousStrip = [&](const T* __restrict strip,
                                      std::size_t cStart) noexcept {
        for (std::size_t bOff = 0; bOff < B;
             bOff += static_cast<std::size_t>(W)) {
            for (std::size_t r = 0; r < R; ++r) {
                const T* __restrict src = strip + r * (2 * B) + 2 * bOff;
                Vec<T>& v = tile[permR[r]];
                for (int l = 0; l < W; ++l) {
                    v.re[l] = src[2 * l];
                    v.im[l] = src[2 * l + 1];
                }
            }
            fftVecInPlace<T, true>(tile, R, planR, twR);
            applyTwiddleInPlace<T>(tile, R, C, cStart + bOff, stepBuf,
                                   anchorBuf);
            storeTransposedTile<T>(tile, out, R, cStart + bOff);
        }
    };

    const std::size_t numPairs = C / (2 * B);

    // Bulk mirror pairs: cA = [1 + p*B .. (p+1)*B], cB = [C - (p+1)*B .. C - p*B - 1]
    for (std::size_t p = 0; p + 1 < numPairs; ++p) {
        const std::size_t cA = 1 + p * B;
        const std::size_t cB = C - (p + 1) * B;

        alignas(16) T ar[B], ai[B], br[B], bi[B];
        alignas(16) T oAr[B], oAi[B], oBr[B], oBi[B];
        const T* __restrict cReA = colRe + cA;
        const T* __restrict cImA = colIm + cA;

        for (std::size_t r = 0; r < R; ++r) {
            const std::size_t rMir = R - 1 - r;
            if (r + kPrefetchRows < R) {
                prefetchComplexRow<T, B, false>(
                    in + 2 * ((r + kPrefetchRows) * C + cA));
            }
            if (rMir >= kPrefetchRows) {
                prefetchComplexRow<T, B, false>(
                    in + 2 * ((rMir - kPrefetchRows) * C + cB));
            }

            const T* __restrict pA = in + 2 * (r * C + cA);
            const T* __restrict pB = in + 2 * (rMir * C + cB);
            const T wrRow = rowRe[r];
            const T wiRow = rowIm[r];
            T* __restrict dA = stripA + r * (2 * B);
            T* __restrict dB = stripB + rMir * (2 * B);

#if defined(SRFFT_USE_AARCH64_NEON)
            if constexpr (sizeof(T) == 4) {
                const float32x4_t vWrRow = vdupq_n_f32(wrRow);
                const float32x4_t vWiRow = vdupq_n_f32(wiRow);
                const float32x4_t vS = vdupq_n_f32(scale);
                const float32x4_t vNegS = vdupq_n_f32(-scale);
                for (std::size_t u = 0; u < B; u += 4) {
                    const std::size_t uMirBase = B - u - 4;
                    const float32x4x2_t a = vld2q_f32(pA + 2 * u);
                    const float32x4x2_t bRaw = vld2q_f32(pB + 2 * uMirBase);
                    const float32x4_t br = neonRev4(bRaw.val[0]);
                    const float32x4_t bi = neonRev4(bRaw.val[1]);

                    const float32x4_t cRe = vld1q_f32(cReA + u);
                    const float32x4_t cIm = vld1q_f32(cImA + u);
                    const float32x4_t wr =
                        vfmsq_f32(vmulq_f32(vWrRow, cRe), vWiRow, cIm);
                    const float32x4_t wi =
                        vfmaq_f32(vmulq_f32(vWrRow, cIm), vWiRow, cRe);

                    const float32x4_t er =
                        vmulq_f32(vS, vaddq_f32(a.val[0], br));
                    const float32x4_t ei =
                        vmulq_f32(vS, vsubq_f32(a.val[1], bi));
                    const float32x4_t orr =
                        vmulq_f32(vNegS, vaddq_f32(a.val[1], bi));
                    const float32x4_t ori =
                        vmulq_f32(vS, vsubq_f32(a.val[0], br));

                    const float32x4_t tr =
                        vfmsq_f32(vmulq_f32(orr, wr), ori, wi);
                    const float32x4_t ti =
                        vfmaq_f32(vmulq_f32(orr, wi), ori, wr);

                    float32x4x2_t oA, oB;
                    oA.val[0] = vaddq_f32(er, tr);
                    oA.val[1] = vaddq_f32(ei, ti);
                    vst2q_f32(dA + 2 * u, oA);
                    oB.val[0] = neonRev4(vsubq_f32(er, tr));
                    oB.val[1] = neonRev4(vsubq_f32(ti, ei));
                    vst2q_f32(dB + 2 * uMirBase, oB);
                }
                continue;
            }
#endif

            for (std::size_t u = 0; u < B; ++u) {
                ar[u] = pA[2 * u];
                ai[u] = pA[2 * u + 1];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                br[u] = pB[2 * uMir];
                bi[u] = pB[2 * uMir + 1];
            }

            for (std::size_t u = 0; u < B; ++u) {
                const T wr = wrRow * cReA[u] - wiRow * cImA[u];
                const T wi = wrRow * cImA[u] + wiRow * cReA[u];
                const T er = scale * (ar[u] + br[u]);
                const T ei = scale * (ai[u] - bi[u]);
                const T orr = -scale * (ai[u] + bi[u]);
                const T ori = scale * (ar[u] - br[u]);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                oAr[u] = er + tr;
                oAi[u] = ei + ti;
                oBr[u] = er - tr;
                oBi[u] = -(ei - ti);
            }

            for (std::size_t u = 0; u < B; ++u) {
                dA[2 * u] = oAr[u];
                dA[2 * u + 1] = oAi[u];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                dB[2 * uMir] = oBr[u];
                dB[2 * uMir + 1] = oBi[u];
            }
        }

        processContiguousStrip(stripA, cA);
        processContiguousStrip(stripB, cB);
    }

    // Final pair:
    //   stripA: slot 0 = col 0,       slots 1..B-1 = cols [C/2 - B + 1 .. C/2 - 1]
    //   stripB: slot 0 = col C/2,     slots 1..B-1 = cols [C/2 + 1 .. C/2 + B - 1]
    {
        const std::size_t cATail = C / 2 - B + 1;
        const std::size_t cBTail = C / 2;

        // Pack paired slots u = 1 .. B - 1 across all rows r = 0 .. R - 1
        for (std::size_t r = 0; r < R; ++r) {
            const std::size_t rMir = R - 1 - r;
            const T* __restrict pA = in + 2 * (r * C + cATail);
            const T* __restrict pB = in + 2 * (rMir * C + C / 2 + 1);
            T* __restrict dA = stripA + r * (2 * B);
            T* __restrict dB = stripB + rMir * (2 * B);

            const T wrRow = rowRe[r];
            const T wiRow = rowIm[r];
            for (std::size_t u = 1; u < B; ++u) {
                const std::size_t colIdx = cATail + (u - 1);
                const std::size_t uMir = B - u;
                const T ar = pA[2 * (u - 1)], ai = pA[2 * (u - 1) + 1];
                const T br = pB[2 * (uMir - 1)], bi = pB[2 * (uMir - 1) + 1];
                const T wr = wrRow * colRe[colIdx] - wiRow * colIm[colIdx];
                const T wi = wrRow * colIm[colIdx] + wiRow * colRe[colIdx];
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                dA[2 * u] = er + tr;
                dA[2 * u + 1] = ei + ti;
                dB[2 * uMir] = er - tr;
                dB[2 * uMir + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col 0 -> stripA slot 0
        {
            const T dc = in[0];
            const T nyq = in[2 * halfN];
            stripA[0] = scale * (dc + nyq);
            stripA[1] = scale * (dc - nyq);

            const std::size_t halfR = R / 2;
            const T qR = in[2 * (halfR * C)];
            const T qI = in[2 * (halfR * C) + 1];
            stripA[halfR * (2 * B)] = (T(2) * scale) * qR;
            stripA[halfR * (2 * B) + 1] = -(T(2) * scale) * qI;

            for (std::size_t r = 1; r < halfR; ++r) {
                const std::size_t rMir = R - r;
                const T ar = in[2 * (r * C)], ai = in[2 * (r * C) + 1];
                const T br = in[2 * (rMir * C)], bi = in[2 * (rMir * C) + 1];
                const T wr = rowRe[r], wi = rowIm[r];
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                stripA[r * (2 * B)] = er + tr;
                stripA[r * (2 * B) + 1] = ei + ti;
                stripA[rMir * (2 * B)] = er - tr;
                stripA[rMir * (2 * B) + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col C/2 -> stripB slot 0
        {
            const std::size_t halfR = R / 2;
            const T cR = colRe[C / 2], cI = colIm[C / 2];
            for (std::size_t r = 0; r < halfR; ++r) {
                const std::size_t rMir = R - 1 - r;
                const T ar = in[2 * (r * C + C / 2)];
                const T ai = in[2 * (r * C + C / 2) + 1];
                const T br = in[2 * (rMir * C + C / 2)];
                const T bi = in[2 * (rMir * C + C / 2) + 1];
                const T wr = rowRe[r] * cR - rowIm[r] * cI;
                const T wi = rowRe[r] * cI + rowIm[r] * cR;
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                stripB[r * (2 * B)] = er + tr;
                stripB[r * (2 * B) + 1] = ei + ti;
                stripB[rMir * (2 * B)] = er - tr;
                stripB[rMir * (2 * B) + 1] = -(ei - ti);
            }
        }

        // Process stripA: bOff == 0 has col 0 + cols [cATail .. cATail + W - 2]
        {
            std::size_t cols[W];
            cols[0] = 0;
            for (int l = 1; l < W; ++l) {
                cols[l] = cATail + static_cast<std::size_t>(l - 1);
            }
            for (std::size_t r = 0; r < R; ++r) {
                const T* __restrict src = stripA + r * (2 * B);
                Vec<T>& v = tile[permR[r]];
                for (int l = 0; l < W; ++l) {
                    v.re[l] = src[2 * l];
                    v.im[l] = src[2 * l + 1];
                }
            }
            fftVecInPlace<T, true>(tile, R, planR, twR);
            applyTwiddleCols<T>(tile, R, C, cols, stepBuf, anchorBuf);
            storeTransposedTileCols<T>(tile, out, R, cols);

            for (std::size_t bOff = static_cast<std::size_t>(W); bOff < B;
                 bOff += static_cast<std::size_t>(W)) {
                const std::size_t cStart = cATail + (bOff - 1);
                for (std::size_t r = 0; r < R; ++r) {
                    const T* __restrict src = stripA + r * (2 * B) + 2 * bOff;
                    Vec<T>& v = tile[permR[r]];
                    for (int l = 0; l < W; ++l) {
                        v.re[l] = src[2 * l];
                        v.im[l] = src[2 * l + 1];
                    }
                }
                fftVecInPlace<T, true>(tile, R, planR, twR);
                applyTwiddleInPlace<T>(tile, R, C, cStart, stepBuf, anchorBuf);
                storeTransposedTile<T>(tile, out, R, cStart);
            }
        }

        // Process stripB: slots 0..B-1 are contiguous [C/2 .. C/2 + B - 1]
        processContiguousStrip(stripB, cBTail);
    }

    // Step 2: L2-blocked column FFTs (out -> out)
    if (R >= 128) {
        constexpr std::size_t kStep2B = (sizeof(T) == 4) ? 32 : 16;
        fourStep2L2Strip<T, true, kStep2B>(out, stripBuf, tile, R, C, planC,
                                           permC, twC);
    } else {
        constexpr std::size_t kStep2B = (sizeof(T) == 4) ? 16 : 8;
        fourStep2L2Strip<T, true, kStep2B>(out, stripBuf, tile, R, C, planC,
                                           permC, twC);
    }
}

// Direct (zero-stripBuf) fused Four-Step RFFT for L2-resident sizes
// (halfN <= 16384 float / 8192 double, where R, C <= 128 and 2*C tiles = <= 8 KiB).
// Avoids all L2 strip-buffer copies while still fusing unscramble/pack into Step 2/1.
template <typename T>
void rfftForwardFourStepDirectFused(const T* __restrict in, T* __restrict out,
                                    const T* __restrict cfftTw,
                                    const T* __restrict rfftTw,
                                    std::size_t halfN) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr std::size_t kMaxDirectSubN = 128;

    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(halfN, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = cfftTw;
    const T* __restrict twC = cfftTw + twRSize;
    const T* __restrict stepBuf = cfftTw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const T* __restrict rowRe = rfftTw;
    const T* __restrict rowIm = rowRe + C;
    const T* __restrict colRe = rowIm + C;
    const T* __restrict colIm = colRe + R;

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    alignas(64) Vec<T> tiles[2 * kMaxDirectSubN];
    Vec<T>* __restrict tileA = tiles;
    Vec<T>* __restrict tileB = tiles + kMaxDirectSubN;

    // Step 1: Direct column FFTs (2*W columns at a time, zero stripBuf)
    {
        constexpr std::size_t B = static_cast<std::size_t>(2 * W);
        for (std::size_t c0 = 0; c0 < C; c0 += B) {
            for (std::size_t r = 0; r < R; ++r) {
                const T* __restrict src = in + 2 * (r * C + c0);
                const std::size_t d = permR[r];
                Vec<T>& v0 = tileA[d];
                Vec<T>& v1 = tileB[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
                for (int l = 0; l < W; ++l) {
                    v1.re[l] = src[2 * (W + l)];
                    v1.im[l] = src[2 * (W + l) + 1];
                }
            }
            fftVecInPlace<T, false>(tileA, R, planR, twR);
            applyTwiddleInPlace<T>(tileA, R, C, c0, stepBuf, anchorBuf);
            storeTransposedTile<T>(tileA, out, R, c0);

            fftVecInPlace<T, false>(tileB, R, planR, twR);
            applyTwiddleInPlace<T>(tileB, R, C, c0 + W, stepBuf, anchorBuf);
            storeTransposedTile<T>(tileB, out, R, c0 + W);
        }
    }

    // Step 2: Paired mirror W-wide tiles with fused RFFT unscramble (zero stripBuf)
    const std::size_t numPairs = R / static_cast<std::size_t>(2 * W);
    for (std::size_t p = 0; p + 1 < numPairs; ++p) {
        const std::size_t kA = 1 + p * static_cast<std::size_t>(W);
        const std::size_t kB = R - (p + 1) * static_cast<std::size_t>(W);

        for (std::size_t c = 0; c < C; ++c) {
            const T* __restrict sA = out + 2 * (c * R + kA);
            const T* __restrict sB = out + 2 * (c * R + kB);
            const std::size_t d = permC[c];
            Vec<T>& vA = tileA[d];
            Vec<T>& vB = tileB[d];
            for (int l = 0; l < W; ++l) {
                vA.re[l] = sA[2 * l];
                vA.im[l] = sA[2 * l + 1];
            }
            for (int l = 0; l < W; ++l) {
                vB.re[l] = sB[2 * l];
                vB.im[l] = sB[2 * l + 1];
            }
        }

        fftVecInPlace<T, false>(tileA, C, planC, twC);
        fftVecInPlace<T, false>(tileB, C, planC, twC);

        const T* __restrict cReA = colRe + kA;
        const T* __restrict cImA = colIm + kA;
        for (std::size_t k2 = 0; k2 < C; ++k2) {
            const std::size_t k2Mir = C - 1 - k2;
            const Vec<T>& vA = tileA[k2];
            const Vec<T>& vB = tileB[k2Mir];
            T* __restrict dA = out + 2 * (k2 * R + kA);
            T* __restrict dB = out + 2 * (k2Mir * R + kB);
            const T wrRow = rowRe[k2];
            const T wiRow = rowIm[k2];

#if defined(SRFFT_USE_AARCH64_NEON)
            if constexpr (sizeof(T) == 4) {
                const float32x4_t ar = vld1q_f32(vA.re);
                const float32x4_t ai = vld1q_f32(vA.im);
                const float32x4_t br = neonRev4(vld1q_f32(vB.re));
                const float32x4_t bi = neonRev4(vld1q_f32(vB.im));

                const float32x4_t vWrRow = vdupq_n_f32(wrRow);
                const float32x4_t vWiRow = vdupq_n_f32(wiRow);
                const float32x4_t cRe = vld1q_f32(cReA);
                const float32x4_t cIm = vld1q_f32(cImA);
                const float32x4_t wr =
                    vfmsq_f32(vmulq_f32(vWrRow, cRe), vWiRow, cIm);
                const float32x4_t wi =
                    vfmaq_f32(vmulq_f32(vWrRow, cIm), vWiRow, cRe);

                const float32x4_t vHalf = vdupq_n_f32(0.5f);
                const float32x4_t vNegHalf = vdupq_n_f32(-0.5f);
                const float32x4_t er = vmulq_f32(vHalf, vaddq_f32(ar, br));
                const float32x4_t ei = vmulq_f32(vHalf, vsubq_f32(ai, bi));
                const float32x4_t orr = vmulq_f32(vHalf, vaddq_f32(ai, bi));
                const float32x4_t ori = vmulq_f32(vNegHalf, vsubq_f32(ar, br));

                const float32x4_t tr = vfmsq_f32(vmulq_f32(orr, wr), ori, wi);
                const float32x4_t ti = vfmaq_f32(vmulq_f32(orr, wi), ori, wr);

                float32x4x2_t oA, oB;
                oA.val[0] = vaddq_f32(er, tr);
                oA.val[1] = vaddq_f32(ei, ti);
                vst2q_f32(dA, oA);
                oB.val[0] = neonRev4(vsubq_f32(er, tr));
                oB.val[1] = neonRev4(vsubq_f32(ti, ei));
                vst2q_f32(dB, oB);
                continue;
            }
#endif

            Vec<T> oB;
            for (int l = 0; l < W; ++l) {
                const int lMir = W - 1 - l;
                const T ar = vA.re[l], ai = vA.im[l];
                const T br = vB.re[lMir], bi = vB.im[lMir];
                const T wr = wrRow * cReA[l] - wiRow * cImA[l];
                const T wi = wrRow * cImA[l] + wiRow * cReA[l];
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                dA[2 * l] = er + tr;
                dA[2 * l + 1] = ei + ti;
                oB.re[lMir] = er - tr;
                oB.im[lMir] = -(ei - ti);
            }
            for (int l = 0; l < W; ++l) {
                dB[2 * l] = oB.re[l];
                dB[2 * l + 1] = oB.im[l];
            }
        }
    }

    // Final pair:
    //   tileA: lane 0 = col 0,   lanes 1..W-1 = cols [R/2 - W + 1 .. R/2 - 1]
    //   tileB: lane 0 = col R/2, lanes 1..W-1 = cols [R/2 + 1 .. R/2 + W - 1]
    {
        const std::size_t kATail = R / 2 - static_cast<std::size_t>(W) + 1;
        const std::size_t kBTail = R / 2;

        for (std::size_t c = 0; c < C; ++c) {
            const std::size_t d = permC[c];
            const T* __restrict src0 = out + 2 * (c * R);
            const T* __restrict srcAT = out + 2 * (c * R + kATail);
            const T* __restrict srcBT = out + 2 * (c * R + kBTail);
            Vec<T>& vA = tileA[d];
            Vec<T>& vB = tileB[d];
            vA.re[0] = src0[0];
            vA.im[0] = src0[1];
            for (int l = 1; l < W; ++l) {
                vA.re[l] = srcAT[2 * (l - 1)];
                vA.im[l] = srcAT[2 * (l - 1) + 1];
            }
            for (int l = 0; l < W; ++l) {
                vB.re[l] = srcBT[2 * l];
                vB.im[l] = srcBT[2 * l + 1];
            }
        }

        fftVecInPlace<T, false>(tileA, C, planC, twC);
        fftVecInPlace<T, false>(tileB, C, planC, twC);

        for (std::size_t k2 = 0; k2 < C; ++k2) {
            const std::size_t k2Mir = C - 1 - k2;
            const Vec<T>& vA = tileA[k2];
            const Vec<T>& vB = tileB[k2Mir];
            T* __restrict dA = out + 2 * (k2 * R + kATail);
            T* __restrict dB = out + 2 * (k2Mir * R + R / 2 + 1);
            const T wrRow = rowRe[k2];
            const T wiRow = rowIm[k2];
            for (int u = 1; u < W; ++u) {
                const std::size_t colIdx =
                    kATail + static_cast<std::size_t>(u - 1);
                const int uMir = W - u;
                const T ar = vA.re[u], ai = vA.im[u];
                const T br = vB.re[uMir], bi = vB.im[uMir];
                const T wr = wrRow * colRe[colIdx] - wiRow * colIm[colIdx];
                const T wi = wrRow * colIm[colIdx] + wiRow * colRe[colIdx];
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                dA[2 * (u - 1)] = er + tr;
                dA[2 * (u - 1) + 1] = ei + ti;
                dB[2 * (uMir - 1)] = er - tr;
                dB[2 * (uMir - 1) + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col 0 (tileA lane 0)
        {
            const T dcR = tileA[0].re[0], dcI = tileA[0].im[0];
            out[0] = dcR + dcI;
            out[1] = T(0);
            out[2 * halfN] = dcR - dcI;
            out[2 * halfN + 1] = T(0);

            const std::size_t halfC = C / 2;
            out[2 * (halfC * R)] = tileA[halfC].re[0];
            out[2 * (halfC * R) + 1] = -tileA[halfC].im[0];

            for (std::size_t k2 = 1; k2 < halfC; ++k2) {
                const std::size_t k2Mir = C - k2;
                const T ar = tileA[k2].re[0], ai = tileA[k2].im[0];
                const T br = tileA[k2Mir].re[0], bi = tileA[k2Mir].im[0];
                const T wr = rowRe[k2], wi = rowIm[k2];
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                out[2 * (k2 * R)] = er + tr;
                out[2 * (k2 * R) + 1] = ei + ti;
                out[2 * (k2Mir * R)] = er - tr;
                out[2 * (k2Mir * R) + 1] = -(ei - ti);
            }
        }

        // Self-mirroring col R/2 (tileB lane 0)
        {
            const std::size_t halfC = C / 2;
            const T cR = colRe[R / 2], cI = colIm[R / 2];
            for (std::size_t k2 = 0; k2 < halfC; ++k2) {
                const std::size_t k2Mir = C - 1 - k2;
                const T ar = tileB[k2].re[0], ai = tileB[k2].im[0];
                const T br = tileB[k2Mir].re[0], bi = tileB[k2Mir].im[0];
                const T wr = rowRe[k2] * cR - rowIm[k2] * cI;
                const T wi = rowRe[k2] * cI + rowIm[k2] * cR;
                const T er = T(0.5) * (ar + br);
                const T ei = T(0.5) * (ai - bi);
                const T orr = T(0.5) * (ai + bi);
                const T ori = T(-0.5) * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                out[2 * (k2 * R + R / 2)] = er + tr;
                out[2 * (k2 * R + R / 2) + 1] = ei + ti;
                out[2 * (k2Mir * R + R / 2)] = er - tr;
                out[2 * (k2Mir * R + R / 2) + 1] = -(ei - ti);
            }
        }
    }
}

template <typename T>
void rfftInverseFourStepDirectFused(const T* __restrict in, T* __restrict out,
                                    const T* __restrict cfftTw,
                                    const T* __restrict rfftTw,
                                    std::size_t halfN, T scale) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr std::size_t kMaxDirectSubN = 128;

    std::size_t R = 0;
    std::size_t C = 0;
    chooseFourStepFactors(halfN, R, C);

    const RadixPlan planR = makeRadixPlan(R);
    const RadixPlan planC = makeRadixPlan(C);

    const std::size_t twRSize =
        2 * (R - static_cast<std::size_t>(planR.radices[0]));
    const std::size_t twCSize =
        2 * (C - static_cast<std::size_t>(planC.radices[0]));
    const T* __restrict twR = cfftTw;
    const T* __restrict twC = cfftTw + twRSize;
    const T* __restrict stepBuf = cfftTw + twRSize + twCSize;
    const T* __restrict anchorBuf =
        stepBuf + (fourStepAnchorStep(R) - 1) * (2 * C);

    const T* __restrict rowRe = rfftTw;
    const T* __restrict rowIm = rowRe + R;
    const T* __restrict colRe = rowIm + R;
    const T* __restrict colIm = colRe + C;

    const std::uint16_t* __restrict permR = getDigitRevPerm(R);
    const std::uint16_t* __restrict permC = getDigitRevPerm(C);

    alignas(64) Vec<T> tiles[2 * kMaxDirectSubN];
    Vec<T>* __restrict tileA = tiles;
    Vec<T>* __restrict tileB = tiles + kMaxDirectSubN;

    // Step 1: Paired mirror W-wide tiles with fused RFFT pack (+ scale), zero stripBuf
    const std::size_t numPairs = C / static_cast<std::size_t>(2 * W);
    for (std::size_t p = 0; p + 1 < numPairs; ++p) {
        const std::size_t cA = 1 + p * static_cast<std::size_t>(W);
        const std::size_t cB = C - (p + 1) * static_cast<std::size_t>(W);
        const T* __restrict cReA = colRe + cA;
        const T* __restrict cImA = colIm + cA;

        for (std::size_t r = 0; r < R; ++r) {
            const std::size_t rMir = R - 1 - r;
            const T* __restrict pA = in + 2 * (r * C + cA);
            const T* __restrict pB = in + 2 * (rMir * C + cB);
            Vec<T>& vA = tileA[permR[r]];
            Vec<T>& vB = tileB[permR[rMir]];
            const T wrRow = rowRe[r];
            const T wiRow = rowIm[r];

#if defined(SRFFT_USE_AARCH64_NEON)
            if constexpr (sizeof(T) == 4) {
                const float32x4x2_t a = vld2q_f32(pA);
                const float32x4x2_t bRaw = vld2q_f32(pB);
                const float32x4_t br = neonRev4(bRaw.val[0]);
                const float32x4_t bi = neonRev4(bRaw.val[1]);

                const float32x4_t vWrRow = vdupq_n_f32(wrRow);
                const float32x4_t vWiRow = vdupq_n_f32(wiRow);
                const float32x4_t cRe = vld1q_f32(cReA);
                const float32x4_t cIm = vld1q_f32(cImA);
                const float32x4_t wr =
                    vfmsq_f32(vmulq_f32(vWrRow, cRe), vWiRow, cIm);
                const float32x4_t wi =
                    vfmaq_f32(vmulq_f32(vWrRow, cIm), vWiRow, cRe);

                const float32x4_t vS = vdupq_n_f32(scale);
                const float32x4_t vNegS = vdupq_n_f32(-scale);
                const float32x4_t er = vmulq_f32(vS, vaddq_f32(a.val[0], br));
                const float32x4_t ei = vmulq_f32(vS, vsubq_f32(a.val[1], bi));
                const float32x4_t orr =
                    vmulq_f32(vNegS, vaddq_f32(a.val[1], bi));
                const float32x4_t ori = vmulq_f32(vS, vsubq_f32(a.val[0], br));

                const float32x4_t tr = vfmsq_f32(vmulq_f32(orr, wr), ori, wi);
                const float32x4_t ti = vfmaq_f32(vmulq_f32(orr, wi), ori, wr);

                vst1q_f32(vA.re, vaddq_f32(er, tr));
                vst1q_f32(vA.im, vaddq_f32(ei, ti));
                vst1q_f32(vB.re, neonRev4(vsubq_f32(er, tr)));
                vst1q_f32(vB.im, neonRev4(vsubq_f32(ti, ei)));
                continue;
            }
#endif

            Vec<T> bTmp;
            for (int l = 0; l < W; ++l) {
                bTmp.re[l] = pB[2 * l];
                bTmp.im[l] = pB[2 * l + 1];
            }
            for (int l = 0; l < W; ++l) {
                const int lMir = W - 1 - l;
                const T ar = pA[2 * l], ai = pA[2 * l + 1];
                const T br = bTmp.re[lMir], bi = bTmp.im[lMir];
                const T wr = wrRow * cReA[l] - wiRow * cImA[l];
                const T wi = wrRow * cImA[l] + wiRow * cReA[l];
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                vA.re[l] = er + tr;
                vA.im[l] = ei + ti;
                vB.re[lMir] = er - tr;
                vB.im[lMir] = -(ei - ti);
            }
        }

        fftVecInPlace<T, true>(tileA, R, planR, twR);
        applyTwiddleInPlace<T>(tileA, R, C, cA, stepBuf, anchorBuf);
        storeTransposedTile<T>(tileA, out, R, cA);

        fftVecInPlace<T, true>(tileB, R, planR, twR);
        applyTwiddleInPlace<T>(tileB, R, C, cB, stepBuf, anchorBuf);
        storeTransposedTile<T>(tileB, out, R, cB);
    }

    // Final pair:
    //   tileA: lane 0 = col 0,   lanes 1..W-1 = cols [C/2 - W + 1 .. C/2 - 1]
    //   tileB: lane 0 = col C/2, lanes 1..W-1 = cols [C/2 + 1 .. C/2 + W - 1]
    {
        const std::size_t cATail = C / 2 - static_cast<std::size_t>(W) + 1;
        const std::size_t cBTail = C / 2;

        for (std::size_t r = 0; r < R; ++r) {
            const std::size_t rMir = R - 1 - r;
            const T* __restrict pA = in + 2 * (r * C + cATail);
            const T* __restrict pB = in + 2 * (rMir * C + C / 2 + 1);
            Vec<T>& vA = tileA[permR[r]];
            Vec<T>& vB = tileB[permR[rMir]];
            const T wrRow = rowRe[r];
            const T wiRow = rowIm[r];
            for (int u = 1; u < W; ++u) {
                const std::size_t colIdx =
                    cATail + static_cast<std::size_t>(u - 1);
                const int uMir = W - u;
                const T ar = pA[2 * (u - 1)], ai = pA[2 * (u - 1) + 1];
                const T br = pB[2 * (uMir - 1)], bi = pB[2 * (uMir - 1) + 1];
                const T wr = wrRow * colRe[colIdx] - wiRow * colIm[colIdx];
                const T wi = wrRow * colIm[colIdx] + wiRow * colRe[colIdx];
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                vA.re[u] = er + tr;
                vA.im[u] = ei + ti;
                vB.re[uMir] = er - tr;
                vB.im[uMir] = -(ei - ti);
            }
        }

        // Self-mirroring col 0 -> tileA lane 0
        {
            const T dc = in[0], nyq = in[2 * halfN];
            tileA[permR[0]].re[0] = scale * (dc + nyq);
            tileA[permR[0]].im[0] = scale * (dc - nyq);

            const std::size_t halfR = R / 2;
            const T qR = in[2 * (halfR * C)];
            const T qI = in[2 * (halfR * C) + 1];
            tileA[permR[halfR]].re[0] = (T(2) * scale) * qR;
            tileA[permR[halfR]].im[0] = -(T(2) * scale) * qI;

            for (std::size_t r = 1; r < halfR; ++r) {
                const std::size_t rMir = R - r;
                const T ar = in[2 * (r * C)], ai = in[2 * (r * C) + 1];
                const T br = in[2 * (rMir * C)], bi = in[2 * (rMir * C) + 1];
                const T wr = rowRe[r], wi = rowIm[r];
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                tileA[permR[r]].re[0] = er + tr;
                tileA[permR[r]].im[0] = ei + ti;
                tileA[permR[rMir]].re[0] = er - tr;
                tileA[permR[rMir]].im[0] = -(ei - ti);
            }
        }

        // Self-mirroring col C/2 -> tileB lane 0
        {
            const std::size_t halfR = R / 2;
            const T cR = colRe[C / 2], cI = colIm[C / 2];
            for (std::size_t r = 0; r < halfR; ++r) {
                const std::size_t rMir = R - 1 - r;
                const T ar = in[2 * (r * C + C / 2)];
                const T ai = in[2 * (r * C + C / 2) + 1];
                const T br = in[2 * (rMir * C + C / 2)];
                const T bi = in[2 * (rMir * C + C / 2) + 1];
                const T wr = rowRe[r] * cR - rowIm[r] * cI;
                const T wi = rowRe[r] * cI + rowIm[r] * cR;
                const T er = scale * (ar + br);
                const T ei = scale * (ai - bi);
                const T orr = -scale * (ai + bi);
                const T ori = scale * (ar - br);
                const T tr = orr * wr - ori * wi;
                const T ti = orr * wi + ori * wr;
                tileB[permR[r]].re[0] = er + tr;
                tileB[permR[r]].im[0] = ei + ti;
                tileB[permR[rMir]].re[0] = er - tr;
                tileB[permR[rMir]].im[0] = -(ei - ti);
            }
        }

        std::size_t cols[W];
        cols[0] = 0;
        for (int l = 1; l < W; ++l) {
            cols[l] = cATail + static_cast<std::size_t>(l - 1);
        }
        fftVecInPlace<T, true>(tileA, R, planR, twR);
        applyTwiddleCols<T>(tileA, R, C, cols, stepBuf, anchorBuf);
        storeTransposedTileCols<T>(tileA, out, R, cols);

        fftVecInPlace<T, true>(tileB, R, planR, twR);
        applyTwiddleInPlace<T>(tileB, R, C, cBTail, stepBuf, anchorBuf);
        storeTransposedTile<T>(tileB, out, R, cBTail);
    }

    // Step 2: Direct column FFTs (2*W columns at a time, zero stripBuf)
    {
        constexpr std::size_t B = static_cast<std::size_t>(2 * W);
        for (std::size_t k1Base = 0; k1Base < R; k1Base += B) {
            for (std::size_t c = 0; c < C; ++c) {
                const T* __restrict src = out + 2 * (c * R + k1Base);
                const std::size_t d = permC[c];
                Vec<T>& v0 = tileA[d];
                Vec<T>& v1 = tileB[d];
                for (int l = 0; l < W; ++l) {
                    v0.re[l] = src[2 * l];
                    v0.im[l] = src[2 * l + 1];
                }
                for (int l = 0; l < W; ++l) {
                    v1.re[l] = src[2 * (W + l)];
                    v1.im[l] = src[2 * (W + l) + 1];
                }
            }
            fftVecInPlace<T, true>(tileA, C, planC, twC);
            fftVecInPlace<T, true>(tileB, C, planC, twC);
            for (std::size_t k2 = 0; k2 < C; ++k2) {
                T* __restrict dst = out + 2 * (k2 * R + k1Base);
                const Vec<T>& v0 = tileA[k2];
                const Vec<T>& v1 = tileB[k2];
                for (int l = 0; l < W; ++l) {
                    dst[2 * l] = v0.re[l];
                    dst[2 * l + 1] = v0.im[l];
                }
                for (int l = 0; l < W; ++l) {
                    dst[2 * (W + l)] = v1.re[l];
                    dst[2 * (W + l) + 1] = v1.im[l];
                }
            }
        }
    }
}

// =============================================================================
// Native Real-Valued Stockham Radix-4/8/16 FFT (Small/Medium RFFT: N >= 16)
// Interleaved half-complex internal layout per length-m block:
//   base[0] = DC,  base[1] = Nyq,  base[2*k], base[2*k+1] = Re/Im(X[k]) (k=1..m/2-1)
// Only 8 live GP pointers in radix-4 inner loop (zero GP spills), fused 16-pt
// Stage 0 for even log2(N) >= 6, zero unscramble/pack pass.
// =============================================================================

template <typename T>
inline void rfftNativeFwdStage0_R4(const T* __restrict in, T* __restrict dst,
                                   std::size_t nfft) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t q = nfft / 4;
    const T* __restrict p0 = in;
    const T* __restrict p1 = in + q;
    const T* __restrict p2 = in + 2 * q;
    const T* __restrict p3 = in + 3 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        T o0[W], o1[W], o2[W], o3[W];
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = j + static_cast<std::size_t>(l);
            const T x0 = p0[idx], x1 = p1[idx];
            const T x2 = p2[idx], x3 = p3[idx];
            const T s0 = x0 + x2, d0 = x0 - x2;
            const T s1 = x1 + x3, d1 = x1 - x3;
            o0[l] = s0 + s1; // DC
            o1[l] = s0 - s1; // Nyq
            o2[l] = d0;      // Re(X[1])
            o3[l] = -d1;     // Im(X[1])
        }
        for (int l = 0; l < W; ++l) {
            T* __restrict d = dst + 4 * (j + static_cast<std::size_t>(l));
            d[0] = o0[l];
            d[1] = o1[l];
            d[2] = o2[l];
            d[3] = o3[l];
        }
    }
}

template <typename T>
inline void rfftNativeFwdStage0_R8(const T* __restrict in, T* __restrict dst,
                                   std::size_t nfft) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;
    const std::size_t q = nfft / 8;
    const T* __restrict p0 = in;
    const T* __restrict p1 = in + q;
    const T* __restrict p2 = in + 2 * q;
    const T* __restrict p3 = in + 3 * q;
    const T* __restrict p4 = in + 4 * q;
    const T* __restrict p5 = in + 5 * q;
    const T* __restrict p6 = in + 6 * q;
    const T* __restrict p7 = in + 7 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        T o0[W], o1[W], o2[W], o3[W], o4[W], o5[W], o6[W], o7[W];
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = j + static_cast<std::size_t>(l);
            const T s0 = p0[idx] + p4[idx], d0 = p0[idx] - p4[idx];
            const T s1 = p1[idx] + p5[idx], d1 = p1[idx] - p5[idx];
            const T s2 = p2[idx] + p6[idx], d2 = p2[idx] - p6[idx];
            const T s3 = p3[idx] + p7[idx], d3 = p3[idx] - p7[idx];

            const T e0 = s0 + s2, e1 = s0 - s2;
            const T e2 = s1 + s3, e3 = s1 - s3;
            const T t1 = (d1 - d3) * c;
            const T t2 = (d1 + d3) * c;

            o0[l] = e0 + e2;    // DC
            o1[l] = e0 - e2;    // Nyq
            o2[l] = d0 + t1;    // Re(X[1])
            o3[l] = -(d2 + t2); // Im(X[1])
            o4[l] = e1;         // Re(X[2])
            o5[l] = -e3;        // Im(X[2])
            o6[l] = d0 - t1;    // Re(X[3])
            o7[l] = d2 - t2;    // Im(X[3])
        }
        for (int l = 0; l < W; ++l) {
            T* __restrict d = dst + 8 * (j + static_cast<std::size_t>(l));
            d[0] = o0[l];
            d[1] = o1[l];
            d[2] = o2[l];
            d[3] = o3[l];
            d[4] = o4[l];
            d[5] = o5[l];
            d[6] = o6[l];
            d[7] = o7[l];
        }
    }
}

template <typename T>
SRFFT_NOINLINE void rfftNativeFwdStage0_R16(const T* __restrict in,
                                            T* __restrict dst,
                                            std::size_t nfft) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c4 = invSqrt2<T>;
    constexpr T c8 = cosPi8<T>;
    constexpr T s8 = sinPi8<T>;
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        T s0[W], d0[W], aNyq[W], cNyq[W], a0r[W], a0i[W], a1r[W], a1i[W];
        // Sub-DFTs A (0,4,8,12) and C (2,6,10,14) -> combine immediately
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = j + static_cast<std::size_t>(l);
            const T x0 = in[idx], x4 = in[4 * q + idx];
            const T x8 = in[8 * q + idx], x12 = in[12 * q + idx];
            const T as0 = x0 + x8, ad0 = x0 - x8;
            const T as1 = x4 + x12, ad1 = x4 - x12;
            const T aDc = as0 + as1;
            aNyq[l] = as0 - as1;
            const T ar1 = ad0, ai1 = -ad1;

            const T x2 = in[2 * q + idx], x6 = in[6 * q + idx];
            const T x10 = in[10 * q + idx], x14 = in[14 * q + idx];
            const T cs0 = x2 + x10, cd0 = x2 - x10;
            const T cs1 = x6 + x14, cd1 = x6 - x14;
            const T cDc = cs0 + cs1;
            cNyq[l] = cs0 - cs1;
            const T cr1 = cd0, ci1 = -cd1;

            s0[l] = aDc + cDc;
            d0[l] = aDc - cDc;
            const T z2r = (cr1 + ci1) * c4;
            const T z2i = (-cr1 + ci1) * c4;
            a0r[l] = ar1 + z2r;
            a0i[l] = ai1 + z2i;
            a1r[l] = ar1 - z2r;
            a1i[l] = ai1 - z2i;
        }

        // Sub-DFTs B (1,5,9,13) and D (3,7,11,15) -> combine & store 16 outputs
        T o0[W], o1[W], o4[W], o5[W], o8[W], o9[W], o12[W], o13[W];
        T o2[W], o3[W], o6[W], o7[W], o10[W], o11[W], o14[W], o15[W];
        for (int l = 0; l < W; ++l) {
            const std::size_t idx = j + static_cast<std::size_t>(l);
            const T x1 = in[q + idx], x5 = in[5 * q + idx];
            const T x9 = in[9 * q + idx], x13 = in[13 * q + idx];
            const T bs0 = x1 + x9, bd0 = x1 - x9;
            const T bs1 = x5 + x13, bd1 = x5 - x13;
            const T bDc = bs0 + bs1, bNyq = bs0 - bs1;
            const T br1 = bd0, bi1 = -bd1;

            const T x3 = in[3 * q + idx], x7 = in[7 * q + idx];
            const T x11 = in[11 * q + idx], x15 = in[15 * q + idx];
            const T ds0 = x3 + x11, dd0 = x3 - x11;
            const T ds1 = x7 + x15, dd1 = x7 - x15;
            const T dDc = ds0 + ds1, dNyq = ds0 - ds1;
            const T dr1 = dd0, di1 = -dd1;

            const T s1 = bDc + dDc, d1 = bDc - dDc;
            o0[l] = s0[l] + s1;
            o1[l] = s0[l] - s1;
            o8[l] = d0[l];
            o9[l] = -d1;

            const T t1 = (bNyq - dNyq) * c4;
            const T t2 = (bNyq + dNyq) * c4;
            o4[l] = aNyq[l] + t1;
            o5[l] = -(cNyq[l] + t2);
            o12[l] = aNyq[l] - t1;
            o13[l] = cNyq[l] - t2;

            const T z1r = br1 * c8 + bi1 * s8;
            const T z1i = -br1 * s8 + bi1 * c8;
            const T z3r = dr1 * s8 + di1 * c8;
            const T z3i = -dr1 * c8 + di1 * s8;
            const T b0r = z1r + z3r, b0i = z1i + z3i;
            const T b1r = z1i - z3i, b1i = -(z1r - z3r);

            o2[l] = a0r[l] + b0r;
            o3[l] = a0i[l] + b0i;
            o10[l] = a1r[l] + b1r;
            o11[l] = a1i[l] + b1i;
            o6[l] = a1r[l] - b1r;
            o7[l] = -(a1i[l] - b1i);
            o14[l] = a0r[l] - b0r;
            o15[l] = -(a0i[l] - b0i);
        }
        for (int l = 0; l < W; ++l) {
            T* __restrict d = dst + 16 * (j + static_cast<std::size_t>(l));
            d[0] = o0[l];
            d[1] = o1[l];
            d[2] = o2[l];
            d[3] = o3[l];
            d[4] = o4[l];
            d[5] = o5[l];
            d[6] = o6[l];
            d[7] = o7[l];
            d[8] = o8[l];
            d[9] = o9[l];
            d[10] = o10[l];
            d[11] = o11[l];
            d[12] = o12[l];
            d[13] = o13[l];
            d[14] = o14[l];
            d[15] = o15[l];
        }
    }
}

// j-vectorized radix-4 stage specialized for m = 8 -> 32 (q >= W)
template <typename T>
SRFFT_NOINLINE void rfftNativeFwdStageM8(const T* __restrict src,
                                         T* __restrict dst,
                                         const T* __restrict tw,
                                         std::size_t nfft) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;
    constexpr std::size_t m = 8;
    constexpr std::size_t halfM = 4;
    const std::size_t q = nfft / 32;
    const std::size_t inStep = q * m;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + halfM;
    const T* __restrict w2r = tw + 2 * halfM;
    const T* __restrict w2i = tw + 3 * halfM;
    const T* __restrict w3r = tw + 4 * halfM;
    const T* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        {
            T o0[W], o1[W], o16[W], o17[W], o8[W], o9[W], o24[W], o25[W];
            for (int l = 0; l < W; ++l) {
                const T* sA = src + (j + static_cast<std::size_t>(l)) * 8;
                const T* sB = sA + inStep;
                const T* sC = sA + 2 * inStep;
                const T* sD = sA + 3 * inStep;

                const T s0 = sA[0] + sC[0], d0 = sA[0] - sC[0];
                const T s1 = sB[0] + sD[0], d1 = sB[0] - sD[0];
                o0[l] = s0 + s1;
                o1[l] = s0 - s1;
                o16[l] = d0;
                o17[l] = -d1;

                const T a = sA[1], b = sB[1], cv = sC[1], dv = sD[1];
                const T t1 = (b - dv) * c;
                const T t2 = (b + dv) * c;
                o8[l] = a + t1;
                o9[l] = -(cv + t2);
                o24[l] = a - t1;
                o25[l] = cv - t2;
            }
            for (int l = 0; l < W; ++l) {
                T* __restrict d = dst + 32 * (j + static_cast<std::size_t>(l));
                d[0] = o0[l];
                d[1] = o1[l];
                d[8] = o8[l];
                d[9] = o9[l];
                d[16] = o16[l];
                d[17] = o17[l];
                d[24] = o24[l];
                d[25] = o25[l];
            }
        }
        for (std::size_t k = 1; k <= 3; ++k) {
            const T tw1r = w1r[k], tw1i = w1i[k];
            const T tw2r = w2r[k], tw2i = w2i[k];
            const T tw3r = w3r[k], tw3i = w3i[k];
            T y0r[W], y0i[W], y1r[W], y1i[W], y2r[W], y2i[W], y3r[W], y3i[W];
            for (int l = 0; l < W; ++l) {
                const T* sA = src + (j + static_cast<std::size_t>(l)) * 8;
                const T* sB = sA + inStep;
                const T* sC = sA + 2 * inStep;
                const T* sD = sA + 3 * inStep;

                const T z0r = sA[2 * k], z0i = sA[2 * k + 1];
                const T br = sB[2 * k], bi = sB[2 * k + 1];
                const T z1r = br * tw1r - bi * tw1i;
                const T z1i = br * tw1i + bi * tw1r;
                const T cr = sC[2 * k], ci = sC[2 * k + 1];
                const T z2r = cr * tw2r - ci * tw2i;
                const T z2i = cr * tw2i + ci * tw2r;
                const T dr = sD[2 * k], di = sD[2 * k + 1];
                const T z3r = dr * tw3r - di * tw3i;
                const T z3i = dr * tw3i + di * tw3r;

                const T a0r = z0r + z2r, a0i = z0i + z2i;
                const T a1r = z0r - z2r, a1i = z0i - z2i;
                const T b0r = z1r + z3r, b0i = z1i + z3i;
                const T b1r = z1i - z3i, b1i = -(z1r - z3r);

                y0r[l] = a0r + b0r;
                y0i[l] = a0i + b0i;
                y1r[l] = a1r + b1r;
                y1i[l] = a1i + b1i;
                y2r[l] = a1r - b1r;
                y2i[l] = -(a1i - b1i);
                y3r[l] = a0r - b0r;
                y3i[l] = -(a0i - b0i);
            }
            const std::size_t off0 = 2 * k;
            const std::size_t off1 = 16 + 2 * k;
            const std::size_t off2 = 16 - 2 * k;
            const std::size_t off3 = 32 - 2 * k;
            for (int l = 0; l < W; ++l) {
                T* __restrict d = dst + 32 * (j + static_cast<std::size_t>(l));
                d[off0] = y0r[l];
                d[off0 + 1] = y0i[l];
                d[off1] = y1r[l];
                d[off1 + 1] = y1i[l];
                d[off2] = y2r[l];
                d[off2 + 1] = y2i[l];
                d[off3] = y3r[l];
                d[off3 + 1] = y3i[l];
            }
        }
    }
}

// Zero-spill interleaved radix-4 real block (SoA twiddles, inline W-lane
// reversal — optimal for double W=2 where lane swap is a single register op).
// FinalOut == false writes packed [DC, Nyq, X[1..2m-1]];
// FinalOut == true writes std::complex<T> outputHalfSpectrum[0..2m].
template <typename T, bool FinalOut>
SRFFT_NOINLINE void
rfftNativeFwdRadix4Block(const T* __restrict pA, const T* __restrict pB,
                         const T* __restrict pC, const T* __restrict pD,
                         T* __restrict pY, const T* __restrict tw,
                         std::size_t m) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;
    const std::size_t halfM = m / 2;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + halfM;
    const T* __restrict w2r = tw + 2 * halfM;
    const T* __restrict w2i = tw + 3 * halfM;
    const T* __restrict w3r = tw + 4 * halfM;
    const T* __restrict w3i = tw + 5 * halfM;

    // k = 0
    {
        const T s0 = pA[0] + pC[0], d0 = pA[0] - pC[0];
        const T s1 = pB[0] + pD[0], d1 = pB[0] - pD[0];
        if constexpr (FinalOut) {
            pY[0] = s0 + s1;
            pY[1] = T(0);
            pY[4 * m] = s0 - s1;
            pY[4 * m + 1] = T(0);
        } else {
            pY[0] = s0 + s1;
            pY[1] = s0 - s1;
        }
        pY[2 * m] = d0;
        pY[2 * m + 1] = -d1;
    }
    // k = halfM (Nyquists at [1])
    {
        const T a = pA[1], b = pB[1], cv = pC[1], dv = pD[1];
        const T t1 = (b - dv) * c;
        const T t2 = (b + dv) * c;
        pY[2 * halfM] = a + t1;
        pY[2 * halfM + 1] = -(cv + t2);
        pY[2 * (m + halfM)] = a - t1;
        pY[2 * (m + halfM) + 1] = cv - t2;
    }

    std::size_t k = 1;
    for (; k + static_cast<std::size_t>(W) <= halfM;
         k += static_cast<std::size_t>(W)) {
        const std::size_t kMirBase = m - k - static_cast<std::size_t>(W) + 1;
        const std::size_t k2MirBase =
            2 * m - k - static_cast<std::size_t>(W) + 1;

        const T* __restrict a = pA + 2 * k;
        const T* __restrict b = pB + 2 * k;
        const T* __restrict cv = pC + 2 * k;
        const T* __restrict dv = pD + 2 * k;
        const T* __restrict t1r = w1r + k;
        const T* __restrict t1i = w1i + k;
        const T* __restrict t2r = w2r + k;
        const T* __restrict t2i = w2i + k;
        const T* __restrict t3r = w3r + k;
        const T* __restrict t3i = w3i + k;

        T* __restrict d0 = pY + 2 * k;
        T* __restrict d1 = pY + 2 * (m + k);
        T* __restrict d2 = pY + 2 * kMirBase;
        T* __restrict d3 = pY + 2 * k2MirBase;

        Vec<T> rev1, rev2;
        for (int l = 0; l < W; ++l) {
            const T z0r = a[2 * l], z0i = a[2 * l + 1];
            const T br = b[2 * l], bi = b[2 * l + 1];
            const T z1r = br * t1r[l] - bi * t1i[l];
            const T z1i = br * t1i[l] + bi * t1r[l];
            const T cr = cv[2 * l], ci = cv[2 * l + 1];
            const T z2r = cr * t2r[l] - ci * t2i[l];
            const T z2i = cr * t2i[l] + ci * t2r[l];
            const T dr = dv[2 * l], di = dv[2 * l + 1];
            const T z3r = dr * t3r[l] - di * t3i[l];
            const T z3i = dr * t3i[l] + di * t3r[l];

            const T a0r = z0r + z2r, a0i = z0i + z2i;
            const T a1r = z0r - z2r, a1i = z0i - z2i;
            const T b0r = z1r + z3r, b0i = z1i + z3i;
            const T b1r = z1i - z3i, b1i = -(z1r - z3r);

            d0[2 * l] = a0r + b0r;
            d0[2 * l + 1] = a0i + b0i;
            d1[2 * l] = a1r + b1r;
            d1[2 * l + 1] = a1i + b1i;

            const int lMir = W - 1 - l;
            rev1.re[lMir] = a1r - b1r;
            rev1.im[lMir] = -(a1i - b1i);
            rev2.re[lMir] = a0r - b0r;
            rev2.im[lMir] = -(a0i - b0i);
        }
        for (int l = 0; l < W; ++l) {
            d2[2 * l] = rev1.re[l];
            d2[2 * l + 1] = rev1.im[l];
            d3[2 * l] = rev2.re[l];
            d3[2 * l + 1] = rev2.im[l];
        }
    }

    for (; k < halfM; ++k) {
        const T z0r = pA[2 * k], z0i = pA[2 * k + 1];
        const T br = pB[2 * k], bi = pB[2 * k + 1];
        const T z1r = br * w1r[k] - bi * w1i[k];
        const T z1i = br * w1i[k] + bi * w1r[k];
        const T cr = pC[2 * k], ci = pC[2 * k + 1];
        const T z2r = cr * w2r[k] - ci * w2i[k];
        const T z2i = cr * w2i[k] + ci * w2r[k];
        const T dr = pD[2 * k], di = pD[2 * k + 1];
        const T z3r = dr * w3r[k] - di * w3i[k];
        const T z3i = dr * w3i[k] + di * w3r[k];

        const T a0r = z0r + z2r, a0i = z0i + z2i;
        const T a1r = z0r - z2r, a1i = z0i - z2i;
        const T b0r = z1r + z3r, b0i = z1i + z3i;
        const T b1r = z1i - z3i, b1i = -(z1r - z3r);

        pY[2 * k] = a0r + b0r;
        pY[2 * k + 1] = a0i + b0i;
        pY[2 * (m + k)] = a1r + b1r;
        pY[2 * (m + k) + 1] = a1i + b1i;
        pY[2 * (m - k)] = a1r - b1r;
        pY[2 * (m - k) + 1] = -(a1i - b1i);
        pY[2 * (2 * m - k)] = a0r - b0r;
        pY[2 * (2 * m - k) + 1] = -(a0i - b0i);
    }
}

template <typename T>
inline void rfftNativeForward(const T* __restrict in, T* __restrict out,
                              T* __restrict scratch, const T* __restrict tw,
                              std::size_t nfft) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : ((e >= 6u) ? 16 : 4);
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    T* curDst = (numStages & 1u) ? out : scratch;
    T* nextDst = (numStages & 1u) ? scratch : out;

    if (r0 == 16) {
        rfftNativeFwdStage0_R16<T>(in, curDst, nfft);
    } else if (r0 == 8) {
        rfftNativeFwdStage0_R8<T>(in, curDst, nfft);
    } else {
        rfftNativeFwdStage0_R4<T>(in, curDst, nfft);
    }

    T* curSrc = curDst;
    curDst = nextDst;

    std::size_t m = r0;
    while (4 * m < nfft) {
        const T* stageTw = tw + (m - r0);
        const std::size_t q = nfft / (4 * m);
        if (m == 8 && q >= static_cast<std::size_t>(Vec<T>::W)) {
            rfftNativeFwdStageM8<T>(curSrc, curDst, stageTw, nfft);
        } else {
            const std::size_t inStep = q * m;
            const std::size_t outStep = 4 * m;
            for (std::size_t j = 0; j < q; ++j) {
                const T* s0 = curSrc + j * m;
                rfftNativeFwdRadix4Block<T, false>(
                    s0, s0 + inStep, s0 + 2 * inStep, s0 + 3 * inStep,
                    curDst + j * outStep, stageTw, m);
            }
        }
        m *= 4;
        T* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }

    // Final stage: curSrc == scratch, writes interleaved half-spectrum to `out`
    rfftNativeFwdRadix4Block<T, true>(curSrc, curSrc + m, curSrc + 2 * m,
                                      curSrc + 3 * m, out, tw + (m - r0), m);
}

// Zero-spill interleaved inverse DIF radix-4 real block (SoA twiddles, inline
// W-lane reversal — optimal for double W=2).
// FirstIn == true reads std::complex<T> inputHalfSpectrum[0..2m];
// FirstIn == false reads packed [DC, Nyq, X[1..2m-1]].
template <typename T, bool FirstIn>
SRFFT_NOINLINE void
rfftNativeInvRadix4Block(const T* __restrict pY, T* __restrict pA,
                         T* __restrict pB, T* __restrict pC, T* __restrict pD,
                         const T* __restrict tw, std::size_t m) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T s2 = sqrt2<T>;
    const std::size_t halfM = m / 2;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + halfM;
    const T* __restrict w2r = tw + 2 * halfM;
    const T* __restrict w2i = tw + 3 * halfM;
    const T* __restrict w3r = tw + 4 * halfM;
    const T* __restrict w3i = tw + 5 * halfM;

    // k = 0
    {
        const T y0 = pY[0];
        const T y2 = FirstIn ? pY[4 * m] : pY[1];
        const T y1r = pY[2 * m], y1i = pY[2 * m + 1];
        const T s0 = y0 + y2, d0 = y0 - y2;
        const T t1r = T(2) * y1r, t1i = T(2) * y1i;
        pA[0] = s0 + t1r;
        pC[0] = s0 - t1r;
        pB[0] = d0 - t1i;
        pD[0] = d0 + t1i;
    }
    // k = halfM (Nyquists stored at [1])
    {
        const T ur = pY[2 * halfM], ui = pY[2 * halfM + 1];
        const T vr = pY[2 * (m + halfM)], vi = pY[2 * (m + halfM) + 1];
        pA[1] = T(2) * (ur + vr);
        pC[1] = T(2) * (vi - ui);
        const T dr = ur - vr, si = ui + vi;
        pB[1] = s2 * (dr - si);
        pD[1] = s2 * (-dr - si);
    }

    std::size_t k = 1;
    for (; k + static_cast<std::size_t>(W) <= halfM;
         k += static_cast<std::size_t>(W)) {
        const std::size_t kMirBase = m - k - static_cast<std::size_t>(W) + 1;
        const std::size_t k2MirBase =
            2 * m - k - static_cast<std::size_t>(W) + 1;

        const T* __restrict q0 = pY + 2 * k;
        const T* __restrict q1 = pY + 2 * (m + k);
        const T* __restrict q2 = pY + 2 * k2MirBase;
        const T* __restrict q3 = pY + 2 * kMirBase;
        const T* __restrict t1r = w1r + k;
        const T* __restrict t1i = w1i + k;
        const T* __restrict t2r = w2r + k;
        const T* __restrict t2i = w2i + k;
        const T* __restrict t3r = w3r + k;
        const T* __restrict t3i = w3i + k;

        T* __restrict oA = pA + 2 * k;
        T* __restrict oB = pB + 2 * k;
        T* __restrict oC = pC + 2 * k;
        T* __restrict oD = pD + 2 * k;

        Vec<T> tmp2, tmp3;
        for (int l = 0; l < W; ++l) {
            tmp2.re[l] = q2[2 * l];
            tmp2.im[l] = q2[2 * l + 1];
            tmp3.re[l] = q3[2 * l];
            tmp3.im[l] = q3[2 * l + 1];
        }
        for (int l = 0; l < W; ++l) {
            const int lMir = W - 1 - l;
            const T y0r = q0[2 * l], y0i = q0[2 * l + 1];
            const T y1r = q1[2 * l], y1i = q1[2 * l + 1];
            const T y2r = tmp2.re[lMir], y2i = -tmp2.im[lMir];
            const T y3r = tmp3.re[lMir], y3i = -tmp3.im[lMir];

            const T a0r = y0r + y2r, a0i = y0i + y2i;
            const T a1r = y0r - y2r, a1i = y0i - y2i;
            const T b0r = y1r + y3r, b0i = y1i + y3i;
            const T b1r = -(y1i - y3i), b1i = y1r - y3r;

            oA[2 * l] = a0r + b0r;
            oA[2 * l + 1] = a0i + b0i;

            const T u1r = a1r + b1r, u1i = a1i + b1i;
            oB[2 * l] = u1r * t1r[l] - u1i * t1i[l];
            oB[2 * l + 1] = u1r * t1i[l] + u1i * t1r[l];

            const T u2r = a0r - b0r, u2i = a0i - b0i;
            oC[2 * l] = u2r * t2r[l] - u2i * t2i[l];
            oC[2 * l + 1] = u2r * t2i[l] + u2i * t2r[l];

            const T u3r = a1r - b1r, u3i = a1i - b1i;
            oD[2 * l] = u3r * t3r[l] - u3i * t3i[l];
            oD[2 * l + 1] = u3r * t3i[l] + u3i * t3r[l];
        }
    }

    for (; k < halfM; ++k) {
        const T y0r = pY[2 * k], y0i = pY[2 * k + 1];
        const T y1r = pY[2 * (m + k)], y1i = pY[2 * (m + k) + 1];
        const T y2r = pY[2 * (2 * m - k)], y2i = -pY[2 * (2 * m - k) + 1];
        const T y3r = pY[2 * (m - k)], y3i = -pY[2 * (m - k) + 1];

        const T a0r = y0r + y2r, a0i = y0i + y2i;
        const T a1r = y0r - y2r, a1i = y0i - y2i;
        const T b0r = y1r + y3r, b0i = y1i + y3i;
        const T b1r = -(y1i - y3i), b1i = y1r - y3r;

        pA[2 * k] = a0r + b0r;
        pA[2 * k + 1] = a0i + b0i;

        const T u1r = a1r + b1r, u1i = a1i + b1i;
        pB[2 * k] = u1r * w1r[k] - u1i * w1i[k];
        pB[2 * k + 1] = u1r * w1i[k] + u1i * w1r[k];

        const T u2r = a0r - b0r, u2i = a0i - b0i;
        pC[2 * k] = u2r * w2r[k] - u2i * w2i[k];
        pC[2 * k + 1] = u2r * w2i[k] + u2i * w2r[k];

        const T u3r = a1r - b1r, u3i = a1i - b1i;
        pD[2 * k] = u3r * w3r[k] - u3i * w3i[k];
        pD[2 * k + 1] = u3r * w3i[k] + u3i * w3r[k];
    }
}

template <typename T>
SRFFT_NOINLINE void rfftNativeInvStageM8(const T* __restrict src,
                                         T* __restrict dst,
                                         const T* __restrict tw,
                                         std::size_t nfft) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T s2 = sqrt2<T>;
    constexpr std::size_t m = 8;
    constexpr std::size_t halfM = 4;
    const std::size_t q = nfft / 32;
    const std::size_t outStep = q * m;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + halfM;
    const T* __restrict w2r = tw + 2 * halfM;
    const T* __restrict w2i = tw + 3 * halfM;
    const T* __restrict w3r = tw + 4 * halfM;
    const T* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        {
            T a0[W], b0[W], c0[W], d0[W], aN[W], bN[W], cN[W], dN[W];
            for (int l = 0; l < W; ++l) {
                const T* s = src + 32 * (j + static_cast<std::size_t>(l));
                const T s0 = s[0] + s[1], diff0 = s[0] - s[1];
                const T t1r = T(2) * s[16], t1i = T(2) * s[17];
                a0[l] = s0 + t1r;
                c0[l] = s0 - t1r;
                b0[l] = diff0 - t1i;
                d0[l] = diff0 + t1i;

                const T ur = s[8], ui = s[9], vr = s[24], vi = s[25];
                aN[l] = T(2) * (ur + vr);
                cN[l] = T(2) * (vi - ui);
                const T dr = ur - vr, si = ui + vi;
                bN[l] = s2 * (dr - si);
                dN[l] = s2 * (-dr - si);
            }
            for (int l = 0; l < W; ++l) {
                T* __restrict dA = dst + (j + static_cast<std::size_t>(l)) * 8;
                T* __restrict dB = dA + outStep;
                T* __restrict dC = dA + 2 * outStep;
                T* __restrict dD = dA + 3 * outStep;
                dA[0] = a0[l];
                dA[1] = aN[l];
                dB[0] = b0[l];
                dB[1] = bN[l];
                dC[0] = c0[l];
                dC[1] = cN[l];
                dD[0] = d0[l];
                dD[1] = dN[l];
            }
        }
        for (std::size_t k = 1; k <= 3; ++k) {
            const T tw1r = w1r[k], tw1i = w1i[k];
            const T tw2r = w2r[k], tw2i = w2i[k];
            const T tw3r = w3r[k], tw3i = w3i[k];
            const std::size_t off0 = 2 * k;
            const std::size_t off1 = 16 + 2 * k;
            const std::size_t off2 = 32 - 2 * k;
            const std::size_t off3 = 16 - 2 * k;
            T ar[W], ai[W], br[W], bi[W], cr[W], ci[W], dr[W], di[W];
            for (int l = 0; l < W; ++l) {
                const T* s = src + 32 * (j + static_cast<std::size_t>(l));
                const T y0r = s[off0], y0i = s[off0 + 1];
                const T y1r = s[off1], y1i = s[off1 + 1];
                const T y2r = s[off2], y2i = -s[off2 + 1];
                const T y3r = s[off3], y3i = -s[off3 + 1];

                const T a0r = y0r + y2r, a0i = y0i + y2i;
                const T a1r = y0r - y2r, a1i = y0i - y2i;
                const T b0r = y1r + y3r, b0i = y1i + y3i;
                const T b1r = -(y1i - y3i), b1i = y1r - y3r;

                ar[l] = a0r + b0r;
                ai[l] = a0i + b0i;
                const T t1r = a1r + b1r, t1i = a1i + b1i;
                br[l] = t1r * tw1r - t1i * tw1i;
                bi[l] = t1r * tw1i + t1i * tw1r;
                const T t2r = a0r - b0r, t2i = a0i - b0i;
                cr[l] = t2r * tw2r - t2i * tw2i;
                ci[l] = t2r * tw2i + t2i * tw2r;
                const T t3r = a1r - b1r, t3i = a1i - b1i;
                dr[l] = t3r * tw3r - t3i * tw3i;
                di[l] = t3r * tw3i + t3i * tw3r;
            }
            for (int l = 0; l < W; ++l) {
                T* __restrict dA = dst + (j + static_cast<std::size_t>(l)) * 8;
                T* __restrict dB = dA + outStep;
                T* __restrict dC = dA + 2 * outStep;
                T* __restrict dD = dA + 3 * outStep;
                dA[off0] = ar[l];
                dA[off0 + 1] = ai[l];
                dB[off0] = br[l];
                dB[off0 + 1] = bi[l];
                dC[off0] = cr[l];
                dC[off0 + 1] = ci[l];
                dD[off0] = dr[l];
                dD[off0 + 1] = di[l];
            }
        }
    }
}

template <typename T>
inline void rfftNativeInvFinalStage_R4(const T* __restrict src,
                                       T* __restrict out, std::size_t nfft,
                                       T scale) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t q = nfft / 4;
    T* __restrict d0 = out;
    T* __restrict d1 = out + q;
    T* __restrict d2 = out + 2 * q;
    T* __restrict d3 = out + 3 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        T x0[W], x2[W], x1r[W], x1i[W];
        for (int l = 0; l < W; ++l) {
            const T* s = src + 4 * (j + static_cast<std::size_t>(l));
            x0[l] = s[0];
            x2[l] = s[1];
            x1r[l] = s[2];
            x1i[l] = s[3];
        }
        for (int l = 0; l < W; ++l) {
            const T s0 = x0[l] + x2[l], diff0 = x0[l] - x2[l];
            const T r1 = T(2) * x1r[l], i1 = T(2) * x1i[l];
            const std::size_t idx = j + static_cast<std::size_t>(l);
            d0[idx] = (s0 + r1) * scale;
            d2[idx] = (s0 - r1) * scale;
            d1[idx] = (diff0 - i1) * scale;
            d3[idx] = (diff0 + i1) * scale;
        }
    }
}

template <typename T>
inline void rfftNativeInvFinalStage_R8(const T* __restrict src,
                                       T* __restrict out, std::size_t nfft,
                                       T scale) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T s2 = sqrt2<T>;
    const std::size_t q = nfft / 8;
    T* __restrict d0 = out;
    T* __restrict d1 = out + q;
    T* __restrict d2 = out + 2 * q;
    T* __restrict d3 = out + 3 * q;
    T* __restrict d4 = out + 4 * q;
    T* __restrict d5 = out + 5 * q;
    T* __restrict d6 = out + 6 * q;
    T* __restrict d7 = out + 7 * q;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        T x0[W], x4[W], x1r[W], x1i[W], x2r[W], x2i[W], x3r[W], x3i[W];
        for (int l = 0; l < W; ++l) {
            const T* s = src + 8 * (j + static_cast<std::size_t>(l));
            x0[l] = s[0];
            x4[l] = s[1];
            x1r[l] = s[2];
            x1i[l] = s[3];
            x2r[l] = s[4];
            x2i[l] = s[5];
            x3r[l] = s[6];
            x3i[l] = s[7];
        }
        for (int l = 0; l < W; ++l) {
            const T s0 = x0[l] + x4[l], diff0 = x0[l] - x4[l];
            const T r2 = T(2) * x2r[l], i2 = T(2) * x2i[l];
            const T e0 = s0 + r2, e2 = s0 - r2;
            const T e1 = diff0 - i2, e3 = diff0 + i2;

            const T o0 = T(2) * (x1r[l] + x3r[l]);
            const T o2 = T(2) * (x3i[l] - x1i[l]);
            const T dr = x1r[l] - x3r[l];
            const T si = x1i[l] + x3i[l];
            const T o1 = s2 * (dr - si);
            const T o3 = s2 * (-dr - si);

            const std::size_t idx = j + static_cast<std::size_t>(l);
            d0[idx] = (e0 + o0) * scale;
            d4[idx] = (e0 - o0) * scale;
            d1[idx] = (e1 + o1) * scale;
            d5[idx] = (e1 - o1) * scale;
            d2[idx] = (e2 + o2) * scale;
            d6[idx] = (e2 - o2) * scale;
            d3[idx] = (e3 + o3) * scale;
            d7[idx] = (e3 - o3) * scale;
        }
    }
}

template <typename T>
SRFFT_NOINLINE void rfftNativeInvFinalStage_R16(const T* __restrict src,
                                                T* __restrict out,
                                                std::size_t nfft,
                                                T scale) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T s2 = sqrt2<T>;
    constexpr T c4 = invSqrt2<T>;
    constexpr T c8 = cosPi8<T>;
    constexpr T s8 = sinPi8<T>;
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += static_cast<std::size_t>(W)) {
        // Pass 1: Even sub-DFTs A (0,4,8,12) and C (2,6,10,14) — 8 live vectors
        {
            T aDc[W], cDc[W], aNyq[W], cNyq[W], ar1[W], ai1[W], cr1[W], ci1[W];
            for (int l = 0; l < W; ++l) {
                const T* s = src + 16 * (j + static_cast<std::size_t>(l));
                const T s0 = s[0] + s[1];
                const T t1r0 = T(2) * s[8];
                aDc[l] = s0 + t1r0;
                cDc[l] = s0 - t1r0;

                const T ur = s[4], ui = s[5], vr = s[12], vi = s[13];
                aNyq[l] = T(2) * (ur + vr);
                cNyq[l] = T(2) * (vi - ui);

                const T a0r = s[2] + s[14], a0i = s[3] - s[15];
                const T b0r = s[10] + s[6], b0i = s[11] - s[7];
                ar1[l] = a0r + b0r;
                ai1[l] = a0i + b0i;
                const T u2r = a0r - b0r, u2i = a0i - b0i;
                cr1[l] = (u2r - u2i) * c4;
                ci1[l] = (u2r + u2i) * c4;
            }
            for (int l = 0; l < W; ++l) {
                const std::size_t idx = j + static_cast<std::size_t>(l);
                const T sA = aDc[l] + aNyq[l], dA = aDc[l] - aNyq[l];
                const T rA = T(2) * ar1[l], iA = T(2) * ai1[l];
                out[idx] = (sA + rA) * scale;
                out[8 * q + idx] = (sA - rA) * scale;
                out[4 * q + idx] = (dA - iA) * scale;
                out[12 * q + idx] = (dA + iA) * scale;

                const T sC = cDc[l] + cNyq[l], dC = cDc[l] - cNyq[l];
                const T rC = T(2) * cr1[l], iC = T(2) * ci1[l];
                out[2 * q + idx] = (sC + rC) * scale;
                out[10 * q + idx] = (sC - rC) * scale;
                out[6 * q + idx] = (dC - iC) * scale;
                out[14 * q + idx] = (dC + iC) * scale;
            }
        }
        // Pass 2: Odd sub-DFTs B (1,5,9,13) and D (3,7,11,15) — 8 live vectors
        {
            T bDc[W], dDc[W], bNyq[W], dNyq[W], br1[W], bi1[W], dr1[W], di1[W];
            for (int l = 0; l < W; ++l) {
                const T* s = src + 16 * (j + static_cast<std::size_t>(l));
                const T diff0 = s[0] - s[1];
                const T t1i0 = T(2) * s[9];
                bDc[l] = diff0 - t1i0;
                dDc[l] = diff0 + t1i0;

                const T dr = s[4] - s[12], si = s[5] + s[13];
                bNyq[l] = s2 * (dr - si);
                dNyq[l] = s2 * (-dr - si);

                const T a1r = s[2] - s[14], a1i = s[3] + s[15];
                const T b1r = -(s[11] + s[7]), b1i = s[10] - s[6];
                const T u1r = a1r + b1r, u1i = a1i + b1i;
                br1[l] = u1r * c8 - u1i * s8;
                bi1[l] = u1r * s8 + u1i * c8;
                const T u3r = a1r - b1r, u3i = a1i - b1i;
                dr1[l] = u3r * s8 - u3i * c8;
                di1[l] = u3r * c8 + u3i * s8;
            }
            for (int l = 0; l < W; ++l) {
                const std::size_t idx = j + static_cast<std::size_t>(l);
                const T sB = bDc[l] + bNyq[l], dB = bDc[l] - bNyq[l];
                const T rB = T(2) * br1[l], iB = T(2) * bi1[l];
                out[q + idx] = (sB + rB) * scale;
                out[9 * q + idx] = (sB - rB) * scale;
                out[5 * q + idx] = (dB - iB) * scale;
                out[13 * q + idx] = (dB + iB) * scale;

                const T sD = dDc[l] + dNyq[l], dD = dDc[l] - dNyq[l];
                const T rD = T(2) * dr1[l], iD = T(2) * di1[l];
                out[3 * q + idx] = (sD + rD) * scale;
                out[11 * q + idx] = (sD - rD) * scale;
                out[7 * q + idx] = (dD - iD) * scale;
                out[15 * q + idx] = (dD + iD) * scale;
            }
        }
    }
}

template <typename T>
inline void rfftNativeInverse(const T* __restrict in, T* __restrict out,
                              T* __restrict scratch, const T* __restrict tw,
                              std::size_t nfft, T scale) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : ((e >= 6u) ? 16 : 4);
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    T* curDst = (numStages & 1u) ? out : scratch;
    T* nextDst = (numStages & 1u) ? scratch : out;

    std::size_t m = nfft / 4;
    rfftNativeInvRadix4Block<T, true>(in, curDst, curDst + m, curDst + 2 * m,
                                      curDst + 3 * m, tw + (m - r0), m);

    T* curSrc = curDst;
    curDst = nextDst;

    while (m > r0) {
        m /= 4;
        const T* stageTw = tw + (m - r0);
        const std::size_t q = nfft / (4 * m);
        if (m == 8 && q >= static_cast<std::size_t>(Vec<T>::W)) {
            rfftNativeInvStageM8<T>(curSrc, curDst, stageTw, nfft);
        } else {
            const std::size_t inStep = 4 * m;
            const std::size_t outStep = q * m;
            for (std::size_t j = 0; j < q; ++j) {
                T* d0 = curDst + j * m;
                rfftNativeInvRadix4Block<T, false>(
                    curSrc + j * inStep, d0, d0 + outStep, d0 + 2 * outStep,
                    d0 + 3 * outStep, stageTw, m);
            }
        }
        T* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }

    // Final stage: curSrc == scratch, writes real time-domain sequence to `out`
    if (r0 == 16) {
        rfftNativeInvFinalStage_R16<T>(curSrc, out, nfft, scale);
    } else if (r0 == 8) {
        rfftNativeInvFinalStage_R8<T>(curSrc, out, nfft, scale);
    } else {
        rfftNativeInvFinalStage_R4<T>(curSrc, out, nfft, scale);
    }
}

#if defined(SRFFT_USE_AARCH64_NEON)
// =============================================================================
// AArch64 NEON Native Real-Valued Stockham Radix-4/8/16 (float, 64 <= N <= 4096)
// Register-only 4-wide NEON: 4x4 register-transpose Stage 0/Final, hoisted
// StageM16 twiddles, zero-scalar-tail aligned radix-4 blocks, and pre-scaled
// inverse final stages (no separate unscramble/pack pass, zero spills).
// =============================================================================

SRFFT_NOINLINE void rfftNativeFwdStage0_R8Neon(const float* __restrict in,
                                               float* __restrict dst,
                                               std::size_t nfft) noexcept
{
    const float32x4_t vc = vdupq_n_f32(invSqrt2<float>);
    const std::size_t q = nfft / 8;
    const float* __restrict p0 = in;
    const float* __restrict p1 = in + q;
    const float* __restrict p2 = in + 2 * q;
    const float* __restrict p3 = in + 3 * q;
    const float* __restrict p4 = in + 4 * q;
    const float* __restrict p5 = in + 5 * q;
    const float* __restrict p6 = in + 6 * q;
    const float* __restrict p7 = in + 7 * q;

    for (std::size_t j = 0; j < q; j += 4) {
        const float32x4_t x0 = vld1q_f32(p0 + j), x4 = vld1q_f32(p4 + j);
        const float32x4_t s0 = vaddq_f32(x0, x4), d0 = vsubq_f32(x0, x4);
        const float32x4_t x2 = vld1q_f32(p2 + j), x6 = vld1q_f32(p6 + j);
        const float32x4_t s2 = vaddq_f32(x2, x6), d2 = vsubq_f32(x2, x6);
        const float32x4_t x1 = vld1q_f32(p1 + j), x5 = vld1q_f32(p5 + j);
        const float32x4_t s1 = vaddq_f32(x1, x5), d1 = vsubq_f32(x1, x5);
        const float32x4_t x3 = vld1q_f32(p3 + j), x7 = vld1q_f32(p7 + j);
        const float32x4_t s3 = vaddq_f32(x3, x7), d3 = vsubq_f32(x3, x7);

        const float32x4_t e0 = vaddq_f32(s0, s2), e1 = vsubq_f32(s0, s2);
        const float32x4_t e2 = vaddq_f32(s1, s3), e3 = vsubq_f32(s1, s3);
        const float32x4_t t1 = vmulq_f32(vsubq_f32(d1, d3), vc);
        const float32x4_t t2 = vmulq_f32(vaddq_f32(d1, d3), vc);

        float* __restrict d = dst + 8 * j;
        neonStore4x4Strided(d, 8, vaddq_f32(e0, e2), vsubq_f32(e0, e2),
                            vaddq_f32(d0, t1), vnegq_f32(vaddq_f32(d2, t2)));
        neonStore4x4Strided(d + 4, 8, e1, vnegq_f32(e3), vsubq_f32(d0, t1),
                            vsubq_f32(d2, t2));
    }
}

SRFFT_NOINLINE void rfftNativeFwdStage0_R16Neon(const float* __restrict in,
                                                float* __restrict dst,
                                                std::size_t nfft) noexcept
{
    const float32x4_t vc4 = vdupq_n_f32(invSqrt2<float>);
    const float32x4_t vc8 = vdupq_n_f32(cosPi8<float>);
    const float32x4_t vs8 = vdupq_n_f32(sinPi8<float>);
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += 4) {
        float32x4_t s0, d0, aNyq, cNyq, a0r, a0i, a1r, a1i;
        {
            const float32x4_t x0 = vld1q_f32(in + j);
            const float32x4_t x8 = vld1q_f32(in + 8 * q + j);
            const float32x4_t x4 = vld1q_f32(in + 4 * q + j);
            const float32x4_t x12 = vld1q_f32(in + 12 * q + j);
            const float32x4_t as0 = vaddq_f32(x0, x8), ar1 = vsubq_f32(x0, x8);
            const float32x4_t as1 = vaddq_f32(x4, x12),
                              ai1 = vsubq_f32(x12, x4);
            const float32x4_t aDc = vaddq_f32(as0, as1);
            aNyq = vsubq_f32(as0, as1);

            const float32x4_t x2 = vld1q_f32(in + 2 * q + j);
            const float32x4_t x10 = vld1q_f32(in + 10 * q + j);
            const float32x4_t x6 = vld1q_f32(in + 6 * q + j);
            const float32x4_t x14 = vld1q_f32(in + 14 * q + j);
            const float32x4_t cs0 = vaddq_f32(x2, x10),
                              cr1 = vsubq_f32(x2, x10);
            const float32x4_t cs1 = vaddq_f32(x6, x14),
                              ci1 = vsubq_f32(x14, x6);
            const float32x4_t cDc = vaddq_f32(cs0, cs1);
            cNyq = vsubq_f32(cs0, cs1);

            s0 = vaddq_f32(aDc, cDc);
            d0 = vsubq_f32(aDc, cDc);
            const float32x4_t z2r = vmulq_f32(vaddq_f32(cr1, ci1), vc4);
            const float32x4_t z2i = vmulq_f32(vsubq_f32(ci1, cr1), vc4);
            a0r = vaddq_f32(ar1, z2r);
            a0i = vaddq_f32(ai1, z2i);
            a1r = vsubq_f32(ar1, z2r);
            a1i = vsubq_f32(ai1, z2i);
        }

        const float32x4_t x1 = vld1q_f32(in + q + j);
        const float32x4_t x9 = vld1q_f32(in + 9 * q + j);
        const float32x4_t x5 = vld1q_f32(in + 5 * q + j);
        const float32x4_t x13 = vld1q_f32(in + 13 * q + j);
        const float32x4_t bs0 = vaddq_f32(x1, x9), br1 = vsubq_f32(x1, x9);
        const float32x4_t bs1 = vaddq_f32(x5, x13), bi1 = vsubq_f32(x13, x5);
        const float32x4_t bDc = vaddq_f32(bs0, bs1), bNyq = vsubq_f32(bs0, bs1);

        const float32x4_t x3 = vld1q_f32(in + 3 * q + j);
        const float32x4_t x11 = vld1q_f32(in + 11 * q + j);
        const float32x4_t x7 = vld1q_f32(in + 7 * q + j);
        const float32x4_t x15 = vld1q_f32(in + 15 * q + j);
        const float32x4_t ds0 = vaddq_f32(x3, x11), dr1 = vsubq_f32(x3, x11);
        const float32x4_t ds1 = vaddq_f32(x7, x15), di1 = vsubq_f32(x15, x7);
        const float32x4_t dDc = vaddq_f32(ds0, ds1), dNyq = vsubq_f32(ds0, ds1);

        const float32x4_t s1 = vaddq_f32(bDc, dDc), d1 = vsubq_f32(bDc, dDc);
        const float32x4_t t1 = vmulq_f32(vsubq_f32(bNyq, dNyq), vc4);
        const float32x4_t t2 = vmulq_f32(vaddq_f32(bNyq, dNyq), vc4);

        const float32x4_t z1r = vfmaq_f32(vmulq_f32(br1, vc8), bi1, vs8);
        const float32x4_t z1i = vfmsq_f32(vmulq_f32(bi1, vc8), br1, vs8);
        const float32x4_t z3r = vfmaq_f32(vmulq_f32(dr1, vs8), di1, vc8);
        const float32x4_t z3i = vfmsq_f32(vmulq_f32(di1, vs8), dr1, vc8);
        const float32x4_t b0r = vaddq_f32(z1r, z3r), b0i = vaddq_f32(z1i, z3i);
        const float32x4_t b1r = vsubq_f32(z1i, z3i), b1i = vsubq_f32(z3r, z1r);

        float* __restrict d = dst + 16 * j;
        neonStore4x4Strided(d + 0, 16, vaddq_f32(s0, s1), vsubq_f32(s0, s1),
                            vaddq_f32(a0r, b0r), vaddq_f32(a0i, b0i));
        neonStore4x4Strided(d + 4, 16, vaddq_f32(aNyq, t1),
                            vnegq_f32(vaddq_f32(cNyq, t2)), vsubq_f32(a1r, b1r),
                            vsubq_f32(b1i, a1i));
        neonStore4x4Strided(d + 8, 16, d0, vnegq_f32(d1), vaddq_f32(a1r, b1r),
                            vaddq_f32(a1i, b1i));
        neonStore4x4Strided(d + 12, 16, vsubq_f32(aNyq, t1),
                            vsubq_f32(cNyq, t2), vsubq_f32(a0r, b0r),
                            vsubq_f32(b0i, a0i));
    }
}

SRFFT_NOINLINE void rfftNativeFwdStageM8Neon(const float* __restrict src,
                                             float* __restrict dst,
                                             const float* __restrict tw,
                                             std::size_t nfft) noexcept
{
    const float32x4_t vc = vdupq_n_f32(invSqrt2<float>);
    const std::size_t q = nfft / 32;
    const std::size_t inStep = q * 8;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + 4;
    const float* __restrict w2r = tw + 8;
    const float* __restrict w2i = tw + 12;
    const float* __restrict w3r = tw + 16;
    const float* __restrict w3i = tw + 20;

    for (std::size_t j = 0; j < q; j += 4) {
        const float* __restrict sA = src + j * 8;
        const float* __restrict sB = sA + inStep;
        const float* __restrict sC = sA + 2 * inStep;
        const float* __restrict sD = sA + 3 * inStep;
        float* __restrict d = dst + 32 * j;

        float32x4_t a0, aN, a1r, a1i, b0, bN, b1r, b1i, c0, cN, c1r, c1i, d0,
            dN, d1r, d1i;
        neonLoad4x4Strided(sA, 8, a0, aN, a1r, a1i);
        neonLoad4x4Strided(sB, 8, b0, bN, b1r, b1i);
        neonLoad4x4Strided(sC, 8, c0, cN, c1r, c1i);
        neonLoad4x4Strided(sD, 8, d0, dN, d1r, d1i);

        const float32x4_t ts0 = vaddq_f32(a0, c0), td0 = vsubq_f32(a0, c0);
        const float32x4_t ts1 = vaddq_f32(b0, d0), td1 = vsubq_f32(b0, d0);
        const float32x4_t t1 = vmulq_f32(vsubq_f32(bN, dN), vc);
        const float32x4_t t2 = vmulq_f32(vaddq_f32(bN, dN), vc);

        const float32x4_t z1r =
            vfmsq_f32(vmulq_n_f32(b1r, w1r[1]), b1i, vdupq_n_f32(w1i[1]));
        const float32x4_t z1i =
            vfmaq_f32(vmulq_n_f32(b1r, w1i[1]), b1i, vdupq_n_f32(w1r[1]));
        const float32x4_t z2r =
            vfmsq_f32(vmulq_n_f32(c1r, w2r[1]), c1i, vdupq_n_f32(w2i[1]));
        const float32x4_t z2i =
            vfmaq_f32(vmulq_n_f32(c1r, w2i[1]), c1i, vdupq_n_f32(w2r[1]));
        const float32x4_t z3r =
            vfmsq_f32(vmulq_n_f32(d1r, w3r[1]), d1i, vdupq_n_f32(w3i[1]));
        const float32x4_t z3i =
            vfmaq_f32(vmulq_n_f32(d1r, w3i[1]), d1i, vdupq_n_f32(w3r[1]));
        const float32x4_t ea0r = vaddq_f32(a1r, z2r),
                          ea0i = vaddq_f32(a1i, z2i);
        const float32x4_t ea1r = vsubq_f32(a1r, z2r),
                          ea1i = vsubq_f32(a1i, z2i);
        const float32x4_t eb0r = vaddq_f32(z1r, z3r),
                          eb0i = vaddq_f32(z1i, z3i);
        const float32x4_t eb1r = vsubq_f32(z1i, z3i),
                          eb1i = vsubq_f32(z3r, z1r);

        neonStore4x4Strided(d + 0, 32, vaddq_f32(ts0, ts1), vsubq_f32(ts0, ts1),
                            vaddq_f32(ea0r, eb0r), vaddq_f32(ea0i, eb0i));
        neonStore4x4Strided(d + 16, 32, td0, vnegq_f32(td1),
                            vaddq_f32(ea1r, eb1r), vaddq_f32(ea1i, eb1i));

        const float32x4_t m1_14 = vsubq_f32(ea1r, eb1r),
                          m1_15 = vsubq_f32(eb1i, ea1i);
        const float32x4_t m1_30 = vsubq_f32(ea0r, eb0r),
                          m1_31 = vsubq_f32(eb0i, ea0i);
        const float32x4_t k4_8 = vaddq_f32(aN, t1),
                          k4_9 = vnegq_f32(vaddq_f32(cN, t2));
        const float32x4_t k4_24 = vsubq_f32(aN, t1), k4_25 = vsubq_f32(cN, t2);

        float32x4_t a2r, a2i, a3r, a3i, b2r, b2i, b3r, b3i, c2r, c2i, c3r, c3i,
            d2r, d2i, d3r, d3i;
        neonLoad4x4Strided(sA + 4, 8, a2r, a2i, a3r, a3i);
        neonLoad4x4Strided(sB + 4, 8, b2r, b2i, b3r, b3i);
        neonLoad4x4Strided(sC + 4, 8, c2r, c2i, c3r, c3i);
        neonLoad4x4Strided(sD + 4, 8, d2r, d2i, d3r, d3i);

        float32x4_t k2_4, k2_5, k2_20, k2_21;
        {
            const float32x4_t y1r =
                vfmsq_f32(vmulq_n_f32(b2r, w1r[2]), b2i, vdupq_n_f32(w1i[2]));
            const float32x4_t y1i =
                vfmaq_f32(vmulq_n_f32(b2r, w1i[2]), b2i, vdupq_n_f32(w1r[2]));
            const float32x4_t y2r =
                vfmsq_f32(vmulq_n_f32(c2r, w2r[2]), c2i, vdupq_n_f32(w2i[2]));
            const float32x4_t y2i =
                vfmaq_f32(vmulq_n_f32(c2r, w2i[2]), c2i, vdupq_n_f32(w2r[2]));
            const float32x4_t y3r =
                vfmsq_f32(vmulq_n_f32(d2r, w3r[2]), d2i, vdupq_n_f32(w3i[2]));
            const float32x4_t y3i =
                vfmaq_f32(vmulq_n_f32(d2r, w3i[2]), d2i, vdupq_n_f32(w3r[2]));
            const float32x4_t p0r = vaddq_f32(a2r, y2r),
                              p0i = vaddq_f32(a2i, y2i);
            const float32x4_t p1r = vsubq_f32(a2r, y2r),
                              p1i = vsubq_f32(a2i, y2i);
            const float32x4_t q0r = vaddq_f32(y1r, y3r),
                              q0i = vaddq_f32(y1i, y3i);
            const float32x4_t q1r = vsubq_f32(y1i, y3i),
                              q1i = vsubq_f32(y3r, y1r);
            k2_4 = vaddq_f32(p0r, q0r);
            k2_5 = vaddq_f32(p0i, q0i);
            k2_20 = vaddq_f32(p1r, q1r);
            k2_21 = vaddq_f32(p1i, q1i);
            neonStore4x4Strided(d + 12, 32, vsubq_f32(p1r, q1r),
                                vsubq_f32(q1i, p1i), m1_14, m1_15);
            neonStore4x4Strided(d + 28, 32, vsubq_f32(p0r, q0r),
                                vsubq_f32(q0i, p0i), m1_30, m1_31);
        }
        {
            const float32x4_t y1r =
                vfmsq_f32(vmulq_n_f32(b3r, w1r[3]), b3i, vdupq_n_f32(w1i[3]));
            const float32x4_t y1i =
                vfmaq_f32(vmulq_n_f32(b3r, w1i[3]), b3i, vdupq_n_f32(w1r[3]));
            const float32x4_t y2r =
                vfmsq_f32(vmulq_n_f32(c3r, w2r[3]), c3i, vdupq_n_f32(w2i[3]));
            const float32x4_t y2i =
                vfmaq_f32(vmulq_n_f32(c3r, w2i[3]), c3i, vdupq_n_f32(w2r[3]));
            const float32x4_t y3r =
                vfmsq_f32(vmulq_n_f32(d3r, w3r[3]), d3i, vdupq_n_f32(w3i[3]));
            const float32x4_t y3i =
                vfmaq_f32(vmulq_n_f32(d3r, w3i[3]), d3i, vdupq_n_f32(w3r[3]));
            const float32x4_t p0r = vaddq_f32(a3r, y2r),
                              p0i = vaddq_f32(a3i, y2i);
            const float32x4_t p1r = vsubq_f32(a3r, y2r),
                              p1i = vsubq_f32(a3i, y2i);
            const float32x4_t q0r = vaddq_f32(y1r, y3r),
                              q0i = vaddq_f32(y1i, y3i);
            const float32x4_t q1r = vsubq_f32(y1i, y3i),
                              q1i = vsubq_f32(y3r, y1r);
            neonStore4x4Strided(d + 4, 32, k2_4, k2_5, vaddq_f32(p0r, q0r),
                                vaddq_f32(p0i, q0i));
            neonStore4x4Strided(d + 20, 32, k2_20, k2_21, vaddq_f32(p1r, q1r),
                                vaddq_f32(p1i, q1i));
            neonStore4x4Strided(d + 8, 32, k4_8, k4_9, vsubq_f32(p1r, q1r),
                                vsubq_f32(q1i, p1i));
            neonStore4x4Strided(d + 24, 32, k4_24, k4_25, vsubq_f32(p0r, q0r),
                                vsubq_f32(q0i, p0i));
        }
    }
}

SRFFT_NOINLINE void rfftNativeFwdStageM16Neon(const float* __restrict src,
                                              float* __restrict dst,
                                              const float* __restrict tw,
                                              std::size_t nfft) noexcept
{
    constexpr float c = invSqrt2<float>;
    constexpr std::size_t m = 16;
    const std::size_t q = nfft / 64;
    const std::size_t inStep = q * m;

    const float32x4_t w1rA = vld1q_f32(tw + 1), w1iA = vld1q_f32(tw + 9);
    const float32x4_t w2rA = vld1q_f32(tw + 17), w2iA = vld1q_f32(tw + 25);
    const float32x4_t w3rA = vld1q_f32(tw + 33), w3iA = vld1q_f32(tw + 41);
    const float32x4_t w1rB = vld1q_f32(tw + 4), w1iB = vld1q_f32(tw + 12);
    const float32x4_t w2rB = vld1q_f32(tw + 20), w2iB = vld1q_f32(tw + 28);
    const float32x4_t w3rB = vld1q_f32(tw + 36), w3iB = vld1q_f32(tw + 44);

    auto doChunk = [](const float* __restrict pA, const float* __restrict pB,
                      const float* __restrict pC, const float* __restrict pD,
                      float* __restrict pY, std::size_t k, float32x4_t t1r,
                      float32x4_t t1i, float32x4_t t2r, float32x4_t t2i,
                      float32x4_t t3r, float32x4_t t3i) noexcept {
        const float32x4x2_t z0 = vld2q_f32(pA + 2 * k);
        const float32x4x2_t xc = vld2q_f32(pC + 2 * k);
        const float32x4_t z2r =
            vfmsq_f32(vmulq_f32(xc.val[0], t2r), xc.val[1], t2i);
        const float32x4_t z2i =
            vfmaq_f32(vmulq_f32(xc.val[0], t2i), xc.val[1], t2r);
        const float32x4_t a0r = vaddq_f32(z0.val[0], z2r),
                          a0i = vaddq_f32(z0.val[1], z2i);
        const float32x4_t a1r = vsubq_f32(z0.val[0], z2r),
                          a1i = vsubq_f32(z0.val[1], z2i);

        const float32x4x2_t xb = vld2q_f32(pB + 2 * k);
        const float32x4_t z1r =
            vfmsq_f32(vmulq_f32(xb.val[0], t1r), xb.val[1], t1i);
        const float32x4_t z1i =
            vfmaq_f32(vmulq_f32(xb.val[0], t1i), xb.val[1], t1r);
        const float32x4x2_t xd = vld2q_f32(pD + 2 * k);
        const float32x4_t z3r =
            vfmsq_f32(vmulq_f32(xd.val[0], t3r), xd.val[1], t3i);
        const float32x4_t z3i =
            vfmaq_f32(vmulq_f32(xd.val[0], t3i), xd.val[1], t3r);
        const float32x4_t b0r = vaddq_f32(z1r, z3r), b0i = vaddq_f32(z1i, z3i);
        const float32x4_t b1r = vsubq_f32(z1i, z3i), b1i = vsubq_f32(z3r, z1r);

        float32x4x2_t o;
        o.val[0] = vaddq_f32(a0r, b0r);
        o.val[1] = vaddq_f32(a0i, b0i);
        vst2q_f32(pY + 2 * k, o);
        o.val[0] = vaddq_f32(a1r, b1r);
        o.val[1] = vaddq_f32(a1i, b1i);
        vst2q_f32(pY + 2 * (m + k), o);
        o.val[0] = neonRev4(vsubq_f32(a1r, b1r));
        o.val[1] = neonRev4(vsubq_f32(b1i, a1i));
        vst2q_f32(pY + 2 * (m - k - 3), o);
        o.val[0] = neonRev4(vsubq_f32(a0r, b0r));
        o.val[1] = neonRev4(vsubq_f32(b0i, a0i));
        vst2q_f32(pY + 2 * (2 * m - k - 3), o);
    };

    for (std::size_t j = 0; j < q; ++j) {
        const float* __restrict pA = src + j * m;
        const float* __restrict pB = pA + inStep;
        const float* __restrict pC = pA + 2 * inStep;
        const float* __restrict pD = pA + 3 * inStep;
        float* __restrict pY = dst + j * 64;

        const float s0 = pA[0] + pC[0], d0 = pA[0] - pC[0];
        const float s1 = pB[0] + pD[0], d1 = pB[0] - pD[0];
        pY[0] = s0 + s1;
        pY[1] = s0 - s1;
        pY[32] = d0;
        pY[33] = -d1;

        const float a = pA[1], b = pB[1], cv = pC[1], dv = pD[1];
        const float t1 = (b - dv) * c, t2 = (b + dv) * c;
        pY[16] = a + t1;
        pY[17] = -(cv + t2);
        pY[48] = a - t1;
        pY[49] = cv - t2;

        doChunk(pA, pB, pC, pD, pY, 1, w1rA, w1iA, w2rA, w2iA, w3rA, w3iA);
        doChunk(pA, pB, pC, pD, pY, 4, w1rB, w1iB, w2rB, w2iB, w3rB, w3iB);
    }
}

template <bool FinalOut>
SRFFT_NOINLINE void
rfftNativeFwdStageRadix4Neon(const float* __restrict src, float* __restrict dst,
                             const float* __restrict tw, std::size_t nfft,
                             std::size_t m) noexcept
{
    constexpr float c = invSqrt2<float>;
    const std::size_t halfM = m / 2;
    const std::size_t q = FinalOut ? 1 : (nfft / (4 * m));
    const std::size_t inStep = q * m;
    const std::size_t outStep = 4 * m;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + halfM;
    const float* __restrict w2r = tw + 2 * halfM;
    const float* __restrict w2i = tw + 3 * halfM;
    const float* __restrict w3r = tw + 4 * halfM;
    const float* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; ++j) {
        const float* __restrict pA = src + j * m;
        const float* __restrict pB = pA + inStep;
        const float* __restrict pC = pA + 2 * inStep;
        const float* __restrict pD = pA + 3 * inStep;
        float* __restrict pY = dst + j * outStep;

        {
            const float s0 = pA[0] + pC[0], d0 = pA[0] - pC[0];
            const float s1 = pB[0] + pD[0], d1 = pB[0] - pD[0];
            if constexpr (FinalOut) {
                pY[0] = s0 + s1;
                pY[1] = 0.0f;
                pY[4 * m] = s0 - s1;
                pY[4 * m + 1] = 0.0f;
            } else {
                pY[0] = s0 + s1;
                pY[1] = s0 - s1;
            }
            pY[2 * m] = d0;
            pY[2 * m + 1] = -d1;
        }
        {
            const float a = pA[1], b = pB[1], cv = pC[1], dv = pD[1];
            const float t1 = (b - dv) * c, t2 = (b + dv) * c;
            pY[2 * halfM] = a + t1;
            pY[2 * halfM + 1] = -(cv + t2);
            pY[2 * (m + halfM)] = a - t1;
            pY[2 * (m + halfM) + 1] = cv - t2;
        }

        auto doNeon4 = [&](std::size_t k) noexcept {
            const float32x4x2_t z0 = vld2q_f32(pA + 2 * k);
            const float32x4x2_t xc = vld2q_f32(pC + 2 * k);
            const float32x4_t t2r = vld1q_f32(w2r + k),
                              t2i = vld1q_f32(w2i + k);
            const float32x4_t z2r =
                vfmsq_f32(vmulq_f32(xc.val[0], t2r), xc.val[1], t2i);
            const float32x4_t z2i =
                vfmaq_f32(vmulq_f32(xc.val[0], t2i), xc.val[1], t2r);
            const float32x4_t a0r = vaddq_f32(z0.val[0], z2r),
                              a0i = vaddq_f32(z0.val[1], z2i);
            const float32x4_t a1r = vsubq_f32(z0.val[0], z2r),
                              a1i = vsubq_f32(z0.val[1], z2i);

            const float32x4x2_t xb = vld2q_f32(pB + 2 * k);
            const float32x4_t t1r = vld1q_f32(w1r + k),
                              t1i = vld1q_f32(w1i + k);
            const float32x4_t z1r =
                vfmsq_f32(vmulq_f32(xb.val[0], t1r), xb.val[1], t1i);
            const float32x4_t z1i =
                vfmaq_f32(vmulq_f32(xb.val[0], t1i), xb.val[1], t1r);
            const float32x4x2_t xd = vld2q_f32(pD + 2 * k);
            const float32x4_t t3r = vld1q_f32(w3r + k),
                              t3i = vld1q_f32(w3i + k);
            const float32x4_t z3r =
                vfmsq_f32(vmulq_f32(xd.val[0], t3r), xd.val[1], t3i);
            const float32x4_t z3i =
                vfmaq_f32(vmulq_f32(xd.val[0], t3i), xd.val[1], t3r);
            const float32x4_t b0r = vaddq_f32(z1r, z3r),
                              b0i = vaddq_f32(z1i, z3i);
            const float32x4_t b1r = vsubq_f32(z1i, z3i),
                              b1i = vsubq_f32(z3r, z1r);

            float32x4x2_t o;
            o.val[0] = vaddq_f32(a0r, b0r);
            o.val[1] = vaddq_f32(a0i, b0i);
            vst2q_f32(pY + 2 * k, o);
            o.val[0] = vaddq_f32(a1r, b1r);
            o.val[1] = vaddq_f32(a1i, b1i);
            vst2q_f32(pY + 2 * (m + k), o);
            o.val[0] = neonRev4(vsubq_f32(a1r, b1r));
            o.val[1] = neonRev4(vsubq_f32(b1i, a1i));
            vst2q_f32(pY + 2 * (m - k - 3), o);
            o.val[0] = neonRev4(vsubq_f32(a0r, b0r));
            o.val[1] = neonRev4(vsubq_f32(b0i, a0i));
            vst2q_f32(pY + 2 * (2 * m - k - 3), o);
        };

        // halfM >= 8 (m >= 16): k = 1 covers [1..4], aligned k = 4..halfM-4 covers rest
        doNeon4(1);
        for (std::size_t k = 4; k < halfM; k += 4) {
            doNeon4(k);
        }
    }
}

inline void rfftNativeFwdNeon(const float* __restrict in, float* __restrict out,
                              float* __restrict scratch,
                              const float* __restrict tw,
                              std::size_t nfft) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : 16;
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    float* curDst = (numStages & 1u) ? out : scratch;
    float* nextDst = (numStages & 1u) ? scratch : out;

    if (r0 == 16) {
        rfftNativeFwdStage0_R16Neon(in, curDst, nfft);
    } else {
        rfftNativeFwdStage0_R8Neon(in, curDst, nfft);
    }

    float* curSrc = curDst;
    curDst = nextDst;

    std::size_t m = r0;
    while (4 * m < nfft) {
        const float* stageTw = tw + (m - r0);
        if (m == 8) {
            rfftNativeFwdStageM8Neon(curSrc, curDst, stageTw, nfft);
        } else if (m == 16) {
            rfftNativeFwdStageM16Neon(curSrc, curDst, stageTw, nfft);
        } else {
            rfftNativeFwdStageRadix4Neon<false>(curSrc, curDst, stageTw, nfft,
                                                m);
        }
        m *= 4;
        float* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }

    rfftNativeFwdStageRadix4Neon<true>(curSrc, out, tw + (m - r0), nfft, m);
}

SRFFT_NOINLINE void rfftNativeInvStageM8Neon(const float* __restrict src,
                                             float* __restrict dst,
                                             const float* __restrict tw,
                                             std::size_t nfft) noexcept
{
    const float32x4_t vs2 = vdupq_n_f32(sqrt2<float>);
    const float32x4_t v2 = vdupq_n_f32(2.0f);
    const std::size_t q = nfft / 32;
    const std::size_t outStep = q * 8;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + 4;
    const float* __restrict w2r = tw + 8;
    const float* __restrict w2i = tw + 12;
    const float* __restrict w3r = tw + 16;
    const float* __restrict w3i = tw + 20;

    for (std::size_t j = 0; j < q; j += 4) {
        const float* __restrict s = src + 32 * j;
        float* __restrict dA = dst + j * 8;
        float* __restrict dB = dA + outStep;
        float* __restrict dC = dA + 2 * outStep;
        float* __restrict dD = dA + 3 * outStep;

        float32x4_t s0, s1, s2, s3, s16, s17, s18, s19, s12, s13, s14, s15, s28,
            s29, s30, s31;
        neonLoad4x4Strided(s + 0, 32, s0, s1, s2, s3);
        neonLoad4x4Strided(s + 16, 32, s16, s17, s18, s19);
        neonLoad4x4Strided(s + 12, 32, s12, s13, s14, s15);
        neonLoad4x4Strided(s + 28, 32, s28, s29, s30, s31);

        const float32x4_t ts0 = vaddq_f32(s0, s1), td0 = vsubq_f32(s0, s1);
        const float32x4_t t1r = vmulq_f32(v2, s16), t1i = vmulq_f32(v2, s17);
        const float32x4_t a0 = vaddq_f32(ts0, t1r), c0 = vsubq_f32(ts0, t1r);
        const float32x4_t b0 = vsubq_f32(td0, t1i), d0 = vaddq_f32(td0, t1i);

        float32x4_t a1r, a1i, b1r, b1i, c1r, c1i, d1r, d1i;
        {
            const float32x4_t p0r = vaddq_f32(s2, s30),
                              p0i = vsubq_f32(s3, s31);
            const float32x4_t p1r = vsubq_f32(s2, s30),
                              p1i = vaddq_f32(s3, s31);
            const float32x4_t q0r = vaddq_f32(s18, s14),
                              q0i = vsubq_f32(s19, s15);
            const float32x4_t q1r = vnegq_f32(vaddq_f32(s19, s15)),
                              q1i = vsubq_f32(s18, s14);
            a1r = vaddq_f32(p0r, q0r);
            a1i = vaddq_f32(p0i, q0i);
            const float32x4_t u1r = vaddq_f32(p1r, q1r),
                              u1i = vaddq_f32(p1i, q1i);
            b1r = vfmsq_f32(vmulq_n_f32(u1r, w1r[1]), u1i, vdupq_n_f32(w1i[1]));
            b1i = vfmaq_f32(vmulq_n_f32(u1r, w1i[1]), u1i, vdupq_n_f32(w1r[1]));
            const float32x4_t u2r = vsubq_f32(p0r, q0r),
                              u2i = vsubq_f32(p0i, q0i);
            c1r = vfmsq_f32(vmulq_n_f32(u2r, w2r[1]), u2i, vdupq_n_f32(w2i[1]));
            c1i = vfmaq_f32(vmulq_n_f32(u2r, w2i[1]), u2i, vdupq_n_f32(w2r[1]));
            const float32x4_t u3r = vsubq_f32(p1r, q1r),
                              u3i = vsubq_f32(p1i, q1i);
            d1r = vfmsq_f32(vmulq_n_f32(u3r, w3r[1]), u3i, vdupq_n_f32(w3i[1]));
            d1i = vfmaq_f32(vmulq_n_f32(u3r, w3i[1]), u3i, vdupq_n_f32(w3r[1]));
        }

        float32x4_t s8, s9, s10, s11, s24, s25, s26, s27;
        neonLoad4x4Strided(s + 8, 32, s8, s9, s10, s11);
        neonLoad4x4Strided(s + 24, 32, s24, s25, s26, s27);
        const float32x4_t aN = vmulq_f32(v2, vaddq_f32(s8, s24));
        const float32x4_t cN = vmulq_f32(v2, vsubq_f32(s25, s9));
        const float32x4_t dr = vsubq_f32(s8, s24), si = vaddq_f32(s9, s25);
        const float32x4_t bN = vmulq_f32(vs2, vsubq_f32(dr, si));
        const float32x4_t dN = vmulq_f32(vs2, vnegq_f32(vaddq_f32(dr, si)));

        neonStore4x4Strided(dA, 8, a0, aN, a1r, a1i);
        neonStore4x4Strided(dB, 8, b0, bN, b1r, b1i);
        neonStore4x4Strided(dC, 8, c0, cN, c1r, c1i);
        neonStore4x4Strided(dD, 8, d0, dN, d1r, d1i);

        float32x4_t s4, s5, s6, s7, s20, s21, s22, s23;
        neonLoad4x4Strided(s + 4, 32, s4, s5, s6, s7);
        neonLoad4x4Strided(s + 20, 32, s20, s21, s22, s23);

        float32x4_t a2r, a2i, b2r, b2i, c2r, c2i, d2r, d2i;
        {
            const float32x4_t p0r = vaddq_f32(s4, s28),
                              p0i = vsubq_f32(s5, s29);
            const float32x4_t p1r = vsubq_f32(s4, s28),
                              p1i = vaddq_f32(s5, s29);
            const float32x4_t q0r = vaddq_f32(s20, s12),
                              q0i = vsubq_f32(s21, s13);
            const float32x4_t q1r = vnegq_f32(vaddq_f32(s21, s13)),
                              q1i = vsubq_f32(s20, s12);
            a2r = vaddq_f32(p0r, q0r);
            a2i = vaddq_f32(p0i, q0i);
            const float32x4_t u1r = vaddq_f32(p1r, q1r),
                              u1i = vaddq_f32(p1i, q1i);
            b2r = vfmsq_f32(vmulq_n_f32(u1r, w1r[2]), u1i, vdupq_n_f32(w1i[2]));
            b2i = vfmaq_f32(vmulq_n_f32(u1r, w1i[2]), u1i, vdupq_n_f32(w1r[2]));
            const float32x4_t u2r = vsubq_f32(p0r, q0r),
                              u2i = vsubq_f32(p0i, q0i);
            c2r = vfmsq_f32(vmulq_n_f32(u2r, w2r[2]), u2i, vdupq_n_f32(w2i[2]));
            c2i = vfmaq_f32(vmulq_n_f32(u2r, w2i[2]), u2i, vdupq_n_f32(w2r[2]));
            const float32x4_t u3r = vsubq_f32(p1r, q1r),
                              u3i = vsubq_f32(p1i, q1i);
            d2r = vfmsq_f32(vmulq_n_f32(u3r, w3r[2]), u3i, vdupq_n_f32(w3i[2]));
            d2i = vfmaq_f32(vmulq_n_f32(u3r, w3i[2]), u3i, vdupq_n_f32(w3r[2]));
        }
        {
            const float32x4_t p0r = vaddq_f32(s6, s26),
                              p0i = vsubq_f32(s7, s27);
            const float32x4_t p1r = vsubq_f32(s6, s26),
                              p1i = vaddq_f32(s7, s27);
            const float32x4_t q0r = vaddq_f32(s22, s10),
                              q0i = vsubq_f32(s23, s11);
            const float32x4_t q1r = vnegq_f32(vaddq_f32(s23, s11)),
                              q1i = vsubq_f32(s22, s10);
            neonStore4x4Strided(dA + 4, 8, a2r, a2i, vaddq_f32(p0r, q0r),
                                vaddq_f32(p0i, q0i));
            const float32x4_t u1r = vaddq_f32(p1r, q1r),
                              u1i = vaddq_f32(p1i, q1i);
            neonStore4x4Strided(
                dB + 4, 8, b2r, b2i,
                vfmsq_f32(vmulq_n_f32(u1r, w1r[3]), u1i, vdupq_n_f32(w1i[3])),
                vfmaq_f32(vmulq_n_f32(u1r, w1i[3]), u1i, vdupq_n_f32(w1r[3])));
            const float32x4_t u2r = vsubq_f32(p0r, q0r),
                              u2i = vsubq_f32(p0i, q0i);
            neonStore4x4Strided(
                dC + 4, 8, c2r, c2i,
                vfmsq_f32(vmulq_n_f32(u2r, w2r[3]), u2i, vdupq_n_f32(w2i[3])),
                vfmaq_f32(vmulq_n_f32(u2r, w2i[3]), u2i, vdupq_n_f32(w2r[3])));
            const float32x4_t u3r = vsubq_f32(p1r, q1r),
                              u3i = vsubq_f32(p1i, q1i);
            neonStore4x4Strided(
                dD + 4, 8, d2r, d2i,
                vfmsq_f32(vmulq_n_f32(u3r, w3r[3]), u3i, vdupq_n_f32(w3i[3])),
                vfmaq_f32(vmulq_n_f32(u3r, w3i[3]), u3i, vdupq_n_f32(w3r[3])));
        }
    }
}

SRFFT_NOINLINE void rfftNativeInvStageM16Neon(const float* __restrict src,
                                              float* __restrict dst,
                                              const float* __restrict tw,
                                              std::size_t nfft) noexcept
{
    constexpr float s2 = sqrt2<float>;
    constexpr std::size_t m = 16;
    const std::size_t q = nfft / 64;
    const std::size_t outStep = q * m;

    const float32x4_t w1rA = vld1q_f32(tw + 1), w1iA = vld1q_f32(tw + 9);
    const float32x4_t w2rA = vld1q_f32(tw + 17), w2iA = vld1q_f32(tw + 25);
    const float32x4_t w3rA = vld1q_f32(tw + 33), w3iA = vld1q_f32(tw + 41);
    const float32x4_t w1rB = vld1q_f32(tw + 4), w1iB = vld1q_f32(tw + 12);
    const float32x4_t w2rB = vld1q_f32(tw + 20), w2iB = vld1q_f32(tw + 28);
    const float32x4_t w3rB = vld1q_f32(tw + 36), w3iB = vld1q_f32(tw + 44);

    auto doChunk = [](const float* __restrict pY, float* __restrict pA,
                      float* __restrict pB, float* __restrict pC,
                      float* __restrict pD, std::size_t k, float32x4_t t1r,
                      float32x4_t t1i, float32x4_t t2r, float32x4_t t2i,
                      float32x4_t t3r, float32x4_t t3i) noexcept {
        const float32x4x2_t y0 = vld2q_f32(pY + 2 * k);
        const float32x4x2_t y2Raw = vld2q_f32(pY + 2 * (2 * m - k - 3));
        const float32x4_t y2r = neonRev4(y2Raw.val[0]);
        const float32x4_t y2i = vnegq_f32(neonRev4(y2Raw.val[1]));
        const float32x4_t a0r = vaddq_f32(y0.val[0], y2r),
                          a0i = vaddq_f32(y0.val[1], y2i);
        const float32x4_t a1r = vsubq_f32(y0.val[0], y2r),
                          a1i = vsubq_f32(y0.val[1], y2i);

        const float32x4x2_t y1 = vld2q_f32(pY + 2 * (m + k));
        const float32x4x2_t y3Raw = vld2q_f32(pY + 2 * (m - k - 3));
        const float32x4_t y3r = neonRev4(y3Raw.val[0]);
        const float32x4_t y3i = vnegq_f32(neonRev4(y3Raw.val[1]));
        const float32x4_t b0r = vaddq_f32(y1.val[0], y3r),
                          b0i = vaddq_f32(y1.val[1], y3i);
        const float32x4_t b1r = vsubq_f32(y3i, y1.val[1]),
                          b1i = vsubq_f32(y1.val[0], y3r);

        float32x4x2_t o;
        o.val[0] = vaddq_f32(a0r, b0r);
        o.val[1] = vaddq_f32(a0i, b0i);
        vst2q_f32(pA + 2 * k, o);
        const float32x4_t u1r = vaddq_f32(a1r, b1r), u1i = vaddq_f32(a1i, b1i);
        o.val[0] = vfmsq_f32(vmulq_f32(u1r, t1r), u1i, t1i);
        o.val[1] = vfmaq_f32(vmulq_f32(u1r, t1i), u1i, t1r);
        vst2q_f32(pB + 2 * k, o);
        const float32x4_t u2r = vsubq_f32(a0r, b0r), u2i = vsubq_f32(a0i, b0i);
        o.val[0] = vfmsq_f32(vmulq_f32(u2r, t2r), u2i, t2i);
        o.val[1] = vfmaq_f32(vmulq_f32(u2r, t2i), u2i, t2r);
        vst2q_f32(pC + 2 * k, o);
        const float32x4_t u3r = vsubq_f32(a1r, b1r), u3i = vsubq_f32(a1i, b1i);
        o.val[0] = vfmsq_f32(vmulq_f32(u3r, t3r), u3i, t3i);
        o.val[1] = vfmaq_f32(vmulq_f32(u3r, t3i), u3i, t3r);
        vst2q_f32(pD + 2 * k, o);
    };

    for (std::size_t j = 0; j < q; ++j) {
        const float* __restrict pY = src + j * 64;
        float* __restrict pA = dst + j * m;
        float* __restrict pB = pA + outStep;
        float* __restrict pC = pA + 2 * outStep;
        float* __restrict pD = pA + 3 * outStep;

        const float y0 = pY[0], y2 = pY[1];
        const float s0 = y0 + y2, d0 = y0 - y2;
        const float t1r = 2.0f * pY[32], t1i = 2.0f * pY[33];
        pA[0] = s0 + t1r;
        pC[0] = s0 - t1r;
        pB[0] = d0 - t1i;
        pD[0] = d0 + t1i;

        const float ur = pY[16], ui = pY[17], vr = pY[48], vi = pY[49];
        pA[1] = 2.0f * (ur + vr);
        pC[1] = 2.0f * (vi - ui);
        const float dr = ur - vr, si = ui + vi;
        pB[1] = s2 * (dr - si);
        pD[1] = s2 * (-dr - si);

        doChunk(pY, pA, pB, pC, pD, 1, w1rA, w1iA, w2rA, w2iA, w3rA, w3iA);
        doChunk(pY, pA, pB, pC, pD, 4, w1rB, w1iB, w2rB, w2iB, w3rB, w3iB);
    }
}

template <bool FirstIn>
SRFFT_NOINLINE void
rfftNativeInvStageRadix4Neon(const float* __restrict src, float* __restrict dst,
                             const float* __restrict tw, std::size_t nfft,
                             std::size_t m) noexcept
{
    constexpr float s2 = sqrt2<float>;
    const std::size_t halfM = m / 2;
    const std::size_t q = FirstIn ? 1 : (nfft / (4 * m));
    const std::size_t inStep = 4 * m;
    const std::size_t outStep = q * m;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + halfM;
    const float* __restrict w2r = tw + 2 * halfM;
    const float* __restrict w2i = tw + 3 * halfM;
    const float* __restrict w3r = tw + 4 * halfM;
    const float* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; ++j) {
        const float* __restrict pY = src + j * inStep;
        float* __restrict pA = dst + j * m;
        float* __restrict pB = pA + outStep;
        float* __restrict pC = pA + 2 * outStep;
        float* __restrict pD = pA + 3 * outStep;

        {
            const float y0 = pY[0];
            const float y2 = FirstIn ? pY[4 * m] : pY[1];
            const float s0 = y0 + y2, d0 = y0 - y2;
            const float t1r = 2.0f * pY[2 * m], t1i = 2.0f * pY[2 * m + 1];
            pA[0] = s0 + t1r;
            pC[0] = s0 - t1r;
            pB[0] = d0 - t1i;
            pD[0] = d0 + t1i;
        }
        {
            const float ur = pY[2 * halfM], ui = pY[2 * halfM + 1];
            const float vr = pY[2 * (m + halfM)], vi = pY[2 * (m + halfM) + 1];
            pA[1] = 2.0f * (ur + vr);
            pC[1] = 2.0f * (vi - ui);
            const float dr = ur - vr, si = ui + vi;
            pB[1] = s2 * (dr - si);
            pD[1] = s2 * (-dr - si);
        }

        auto doNeon4 = [&](std::size_t k) noexcept {
            const float32x4x2_t y0 = vld2q_f32(pY + 2 * k);
            const float32x4x2_t y2Raw = vld2q_f32(pY + 2 * (2 * m - k - 3));
            const float32x4_t y2r = neonRev4(y2Raw.val[0]);
            const float32x4_t y2i = vnegq_f32(neonRev4(y2Raw.val[1]));
            const float32x4_t a0r = vaddq_f32(y0.val[0], y2r),
                              a0i = vaddq_f32(y0.val[1], y2i);
            const float32x4_t a1r = vsubq_f32(y0.val[0], y2r),
                              a1i = vsubq_f32(y0.val[1], y2i);

            const float32x4x2_t y1 = vld2q_f32(pY + 2 * (m + k));
            const float32x4x2_t y3Raw = vld2q_f32(pY + 2 * (m - k - 3));
            const float32x4_t y3r = neonRev4(y3Raw.val[0]);
            const float32x4_t y3i = vnegq_f32(neonRev4(y3Raw.val[1]));
            const float32x4_t b0r = vaddq_f32(y1.val[0], y3r),
                              b0i = vaddq_f32(y1.val[1], y3i);
            const float32x4_t b1r = vsubq_f32(y3i, y1.val[1]),
                              b1i = vsubq_f32(y1.val[0], y3r);

            float32x4x2_t o;
            o.val[0] = vaddq_f32(a0r, b0r);
            o.val[1] = vaddq_f32(a0i, b0i);
            vst2q_f32(pA + 2 * k, o);
            const float32x4_t u1r = vaddq_f32(a1r, b1r),
                              u1i = vaddq_f32(a1i, b1i);
            const float32x4_t t1r = vld1q_f32(w1r + k),
                              t1i = vld1q_f32(w1i + k);
            o.val[0] = vfmsq_f32(vmulq_f32(u1r, t1r), u1i, t1i);
            o.val[1] = vfmaq_f32(vmulq_f32(u1r, t1i), u1i, t1r);
            vst2q_f32(pB + 2 * k, o);
            const float32x4_t u2r = vsubq_f32(a0r, b0r),
                              u2i = vsubq_f32(a0i, b0i);
            const float32x4_t t2r = vld1q_f32(w2r + k),
                              t2i = vld1q_f32(w2i + k);
            o.val[0] = vfmsq_f32(vmulq_f32(u2r, t2r), u2i, t2i);
            o.val[1] = vfmaq_f32(vmulq_f32(u2r, t2i), u2i, t2r);
            vst2q_f32(pC + 2 * k, o);
            const float32x4_t u3r = vsubq_f32(a1r, b1r),
                              u3i = vsubq_f32(a1i, b1i);
            const float32x4_t t3r = vld1q_f32(w3r + k),
                              t3i = vld1q_f32(w3i + k);
            o.val[0] = vfmsq_f32(vmulq_f32(u3r, t3r), u3i, t3i);
            o.val[1] = vfmaq_f32(vmulq_f32(u3r, t3i), u3i, t3r);
            vst2q_f32(pD + 2 * k, o);
        };

        doNeon4(1);
        for (std::size_t k = 4; k < halfM; k += 4) {
            doNeon4(k);
        }
    }
}

SRFFT_NOINLINE void rfftNativeInvFinalStage_R8Neon(const float* __restrict src,
                                                   float* __restrict out,
                                                   std::size_t nfft,
                                                   float scale) noexcept
{
    const float32x4_t vS = vdupq_n_f32(scale);
    const float32x4_t v2S = vdupq_n_f32(2.0f * scale);
    const float32x4_t vs2S = vdupq_n_f32(sqrt2<float> * scale);
    const std::size_t q = nfft / 8;

    for (std::size_t j = 0; j < q; j += 4) {
        float32x4_t x0, x4, x1r, x1i, x2r, x2i, x3r, x3i;
        neonLoad4x4Strided(src + 8 * j, 8, x0, x4, x1r, x1i);
        neonLoad4x4Strided(src + 8 * j + 4, 8, x2r, x2i, x3r, x3i);

        const float32x4_t s0 = vmulq_f32(vaddq_f32(x0, x4), vS);
        const float32x4_t d0 = vmulq_f32(vsubq_f32(x0, x4), vS);
        const float32x4_t r2 = vmulq_f32(x2r, v2S), i2 = vmulq_f32(x2i, v2S);
        const float32x4_t e0 = vaddq_f32(s0, r2), e2 = vsubq_f32(s0, r2);
        const float32x4_t e1 = vsubq_f32(d0, i2), e3 = vaddq_f32(d0, i2);

        const float32x4_t o0 = vmulq_f32(vaddq_f32(x1r, x3r), v2S);
        const float32x4_t o2 = vmulq_f32(vsubq_f32(x3i, x1i), v2S);
        const float32x4_t dr = vsubq_f32(x1r, x3r), si = vaddq_f32(x1i, x3i);
        const float32x4_t o1 = vmulq_f32(vsubq_f32(dr, si), vs2S);
        const float32x4_t o3 = vmulq_f32(vnegq_f32(vaddq_f32(dr, si)), vs2S);

        vst1q_f32(out + j, vaddq_f32(e0, o0));
        vst1q_f32(out + 4 * q + j, vsubq_f32(e0, o0));
        vst1q_f32(out + q + j, vaddq_f32(e1, o1));
        vst1q_f32(out + 5 * q + j, vsubq_f32(e1, o1));
        vst1q_f32(out + 2 * q + j, vaddq_f32(e2, o2));
        vst1q_f32(out + 6 * q + j, vsubq_f32(e2, o2));
        vst1q_f32(out + 3 * q + j, vaddq_f32(e3, o3));
        vst1q_f32(out + 7 * q + j, vsubq_f32(e3, o3));
    }
}

SRFFT_NOINLINE void rfftNativeInvFinalStage_R16Neon(const float* __restrict src,
                                                    float* __restrict out,
                                                    std::size_t nfft,
                                                    float scale) noexcept
{
    const float32x4_t vS = vdupq_n_f32(scale);
    const float32x4_t v2S = vdupq_n_f32(2.0f * scale);
    const float32x4_t vs2S = vdupq_n_f32(sqrt2<float> * scale);
    const float32x4_t vc8_2S = vdupq_n_f32(2.0f * cosPi8<float> * scale);
    const float32x4_t vs8_2S = vdupq_n_f32(2.0f * sinPi8<float> * scale);
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += 4) {
        float32x4_t s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13,
            s14, s15;
        neonLoad4x4Strided(src + 16 * j + 0, 16, s0, s1, s2, s3);
        neonLoad4x4Strided(src + 16 * j + 4, 16, s4, s5, s6, s7);
        neonLoad4x4Strided(src + 16 * j + 8, 16, s8, s9, s10, s11);
        neonLoad4x4Strided(src + 16 * j + 12, 16, s12, s13, s14, s15);

        // Even sub-DFTs A (0,4,8,12) and C (2,6,10,14) — pre-scaled
        {
            const float32x4_t ts0 = vmulq_f32(vaddq_f32(s0, s1), vS);
            const float32x4_t r0 = vmulq_f32(s8, v2S);
            const float32x4_t aDc = vaddq_f32(ts0, r0),
                              cDc = vsubq_f32(ts0, r0);
            const float32x4_t aNyq = vmulq_f32(vaddq_f32(s4, s12), v2S);
            const float32x4_t cNyq = vmulq_f32(vsubq_f32(s13, s5), v2S);
            const float32x4_t a0r = vaddq_f32(s2, s14),
                              a0i = vsubq_f32(s3, s15);
            const float32x4_t b0r = vaddq_f32(s10, s6),
                              b0i = vsubq_f32(s11, s7);
            const float32x4_t rA = vmulq_f32(vaddq_f32(a0r, b0r), v2S);
            const float32x4_t iA = vmulq_f32(vaddq_f32(a0i, b0i), v2S);
            const float32x4_t sA = vaddq_f32(aDc, aNyq),
                              dA = vsubq_f32(aDc, aNyq);
            vst1q_f32(out + j, vaddq_f32(sA, rA));
            vst1q_f32(out + 8 * q + j, vsubq_f32(sA, rA));
            vst1q_f32(out + 4 * q + j, vsubq_f32(dA, iA));
            vst1q_f32(out + 12 * q + j, vaddq_f32(dA, iA));

            const float32x4_t u2r = vsubq_f32(a0r, b0r),
                              u2i = vsubq_f32(a0i, b0i);
            const float32x4_t rC = vmulq_f32(vsubq_f32(u2r, u2i), vs2S);
            const float32x4_t iC = vmulq_f32(vaddq_f32(u2r, u2i), vs2S);
            const float32x4_t sC = vaddq_f32(cDc, cNyq),
                              dC = vsubq_f32(cDc, cNyq);
            vst1q_f32(out + 2 * q + j, vaddq_f32(sC, rC));
            vst1q_f32(out + 10 * q + j, vsubq_f32(sC, rC));
            vst1q_f32(out + 6 * q + j, vsubq_f32(dC, iC));
            vst1q_f32(out + 14 * q + j, vaddq_f32(dC, iC));
        }
        // Odd sub-DFTs B (1,5,9,13) and D (3,7,11,15) — pre-scaled
        {
            const float32x4_t td0 = vmulq_f32(vsubq_f32(s0, s1), vS);
            const float32x4_t i0 = vmulq_f32(s9, v2S);
            const float32x4_t bDc = vsubq_f32(td0, i0),
                              dDc = vaddq_f32(td0, i0);
            const float32x4_t dr = vsubq_f32(s4, s12), si = vaddq_f32(s5, s13);
            const float32x4_t bNyq = vmulq_f32(vsubq_f32(dr, si), vs2S);
            const float32x4_t dNyq =
                vmulq_f32(vnegq_f32(vaddq_f32(dr, si)), vs2S);
            const float32x4_t a1r = vsubq_f32(s2, s14),
                              a1i = vaddq_f32(s3, s15);
            const float32x4_t b1r = vnegq_f32(vaddq_f32(s11, s7)),
                              b1i = vsubq_f32(s10, s6);

            const float32x4_t u1r = vaddq_f32(a1r, b1r),
                              u1i = vaddq_f32(a1i, b1i);
            const float32x4_t rB =
                vfmsq_f32(vmulq_f32(u1r, vc8_2S), u1i, vs8_2S);
            const float32x4_t iB =
                vfmaq_f32(vmulq_f32(u1r, vs8_2S), u1i, vc8_2S);
            const float32x4_t sB = vaddq_f32(bDc, bNyq),
                              dB = vsubq_f32(bDc, bNyq);
            vst1q_f32(out + q + j, vaddq_f32(sB, rB));
            vst1q_f32(out + 9 * q + j, vsubq_f32(sB, rB));
            vst1q_f32(out + 5 * q + j, vsubq_f32(dB, iB));
            vst1q_f32(out + 13 * q + j, vaddq_f32(dB, iB));

            const float32x4_t u3r = vsubq_f32(a1r, b1r),
                              u3i = vsubq_f32(a1i, b1i);
            const float32x4_t rD =
                vfmsq_f32(vmulq_f32(u3r, vs8_2S), u3i, vc8_2S);
            const float32x4_t iD =
                vfmaq_f32(vmulq_f32(u3r, vc8_2S), u3i, vs8_2S);
            const float32x4_t sD = vaddq_f32(dDc, dNyq),
                              dD = vsubq_f32(dDc, dNyq);
            vst1q_f32(out + 3 * q + j, vaddq_f32(sD, rD));
            vst1q_f32(out + 11 * q + j, vsubq_f32(sD, rD));
            vst1q_f32(out + 7 * q + j, vsubq_f32(dD, iD));
            vst1q_f32(out + 15 * q + j, vaddq_f32(dD, iD));
        }
    }
}

inline void rfftNativeInvNeon(const float* __restrict in, float* __restrict out,
                              float* __restrict scratch,
                              const float* __restrict tw, std::size_t nfft,
                              float scale) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : 16;
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    float* curDst = (numStages & 1u) ? out : scratch;
    float* nextDst = (numStages & 1u) ? scratch : out;

    std::size_t m = nfft / 4;
    rfftNativeInvStageRadix4Neon<true>(in, curDst, tw + (m - r0), nfft, m);

    float* curSrc = curDst;
    curDst = nextDst;

    while (m > r0) {
        m /= 4;
        const float* stageTw = tw + (m - r0);
        if (m == 8) {
            rfftNativeInvStageM8Neon(curSrc, curDst, stageTw, nfft);
        } else if (m == 16) {
            rfftNativeInvStageM16Neon(curSrc, curDst, stageTw, nfft);
        } else {
            rfftNativeInvStageRadix4Neon<false>(curSrc, curDst, stageTw, nfft,
                                                m);
        }
        float* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }

    if (r0 == 16) {
        rfftNativeInvFinalStage_R16Neon(curSrc, out, nfft, scale);
    } else {
        rfftNativeInvFinalStage_R8Neon(curSrc, out, nfft, scale);
    }
}
#endif // SRFFT_USE_AARCH64_NEON

template <typename T>
void rfftForward(const T* inputRealSequence,
                 std::complex<T>* complexInterleavedScratch,
                 std::complex<T>* outputHalfSpectrum,
                 const std::complex<T>* twiddleFactors,
                 const std::size_t nfft) noexcept
{
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;
    T* outRaw = reinterpret_cast<T*>(outputHalfSpectrum);
    T* scratchRaw = reinterpret_cast<T*>(complexInterleavedScratch);
    const T* cfftTw = reinterpret_cast<const T*>(twiddleFactors);
    const T* rfftTw = reinterpret_cast<const T*>(twiddleFactors + halfN);

    if (useNativeRfft<T>(nfft)) {
#if defined(SRFFT_USE_AARCH64_NEON)
        if constexpr (sizeof(T) == 4) {
            rfftNativeFwdNeon(inputRealSequence, outRaw, scratchRaw, cfftTw,
                              nfft);
            return;
        }
#endif
        rfftNativeForward<T>(inputRealSequence, outRaw, scratchRaw, cfftTw,
                             nfft);
        return;
    }

    if (halfN >= kL2BlockedMinN<T> && halfN <= kFourStepMaxN) {
        if (halfN >= kL2StripMinN<T>) {
            constexpr std::size_t kFusedB = (sizeof(T) == 4) ? 16 : 8;
            rfftForwardFourStepFusedImpl<T, kFusedB>(
                inputRealSequence, outRaw, scratchRaw, cfftTw, rfftTw, halfN);
        } else {
            rfftForwardFourStepDirectFused<T>(inputRealSequence, outRaw, cfftTw,
                                              rfftTw, halfN);
        }
        return;
    }

    cfftCore<T, false>(inputRealSequence, outRaw, cfftTw, halfN, scratchRaw);
    rfftForwardUnscramble<T>(outRaw, rfftTw, rfftTw + quarterN, nfft);
}

template <typename T>
SRFFT_NOINLINE void rfftInversePackOutOfPlace(const T* __restrict inRaw,
                                              T* __restrict scratchRaw,
                                              const T* __restrict twRe,
                                              const T* __restrict twIm,
                                              std::size_t nfft,
                                              T scale) noexcept
{
    constexpr std::size_t B = (sizeof(T) == 4) ? 32 : 16;
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

    const T dc = inRaw[0];
    const T nyq = inRaw[2 * halfN];
    scratchRaw[0] = scale * (dc + nyq);
    scratchRaw[1] = scale * (dc - nyq);

    if (quarterN == 0) {
        return;
    }

    alignas(64) T br[B], bi[B], oHiR[B], oHiI[B];

    for (std::size_t idx = 1; idx < quarterN; idx += B) {
        const std::size_t cnt = (idx + B <= quarterN) ? B : (quarterN - idx);
        const T* __restrict pHi = inRaw + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            br[r] = pHi[2 * k];
            bi[r] = pHi[2 * k + 1];
        }

        const T* __restrict pLo = inRaw + 2 * idx;
        T* __restrict dLo = scratchRaw + 2 * idx;
        const T* __restrict wr = twRe + idx;
        const T* __restrict wi = twIm + idx;
        for (std::size_t k = 0; k < cnt; ++k) {
            const T aR = pLo[2 * k];
            const T aI = pLo[2 * k + 1];
            const T bR = br[k];
            const T bI = bi[k];
            const T er = scale * (aR + bR);
            const T ei = scale * (aI - bI);
            const T orr = -scale * (aI + bI);
            const T ori = scale * (aR - bR);
            const T tr = orr * wr[k] - ori * wi[k];
            const T ti = orr * wi[k] + ori * wr[k];
            dLo[2 * k] = er + tr;
            dLo[2 * k + 1] = ei + ti;
            oHiR[k] = er - tr;
            oHiI[k] = -(ei - ti);
        }

        T* __restrict dHi = scratchRaw + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            dHi[2 * k] = oHiR[r];
            dHi[2 * k + 1] = oHiI[r];
        }
    }

    const T qR = inRaw[2 * quarterN];
    const T qI = inRaw[2 * quarterN + 1];
    scratchRaw[2 * quarterN] = (T(2) * scale) * qR;
    scratchRaw[2 * quarterN + 1] = -(T(2) * scale) * qI;
}

template <typename T>
SRFFT_NOINLINE void rfftInversePackInPlace(T* __restrict buf,
                                           const T* __restrict twRe,
                                           const T* __restrict twIm,
                                           std::size_t nfft, T scale) noexcept
{
    constexpr std::size_t B = (sizeof(T) == 4) ? 32 : 16;
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

    const T dc = buf[0];
    const T nyq = buf[2 * halfN];
    buf[0] = scale * (dc + nyq);
    buf[1] = scale * (dc - nyq);

    if (quarterN == 0) {
        return;
    }

    alignas(64) T br[B], bi[B], oHiR[B], oHiI[B];

    for (std::size_t idx = 1; idx < quarterN; idx += B) {
        const std::size_t cnt = (idx + B <= quarterN) ? B : (quarterN - idx);
        const T* __restrict pHi = buf + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            br[r] = pHi[2 * k];
            bi[r] = pHi[2 * k + 1];
        }

        T* __restrict pLo = buf + 2 * idx;
        const T* __restrict wr = twRe + idx;
        const T* __restrict wi = twIm + idx;
        for (std::size_t k = 0; k < cnt; ++k) {
            const T aR = pLo[2 * k];
            const T aI = pLo[2 * k + 1];
            const T bR = br[k];
            const T bI = bi[k];
            const T er = scale * (aR + bR);
            const T ei = scale * (aI - bI);
            const T orr = -scale * (aI + bI);
            const T ori = scale * (aR - bR);
            const T tr = orr * wr[k] - ori * wi[k];
            const T ti = orr * wi[k] + ori * wr[k];
            pLo[2 * k] = er + tr;
            pLo[2 * k + 1] = ei + ti;
            oHiR[k] = er - tr;
            oHiI[k] = -(ei - ti);
        }

        T* __restrict dHi = buf + 2 * (halfN - idx - cnt + 1);
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t r = cnt - 1 - k;
            dHi[2 * k] = oHiR[r];
            dHi[2 * k + 1] = oHiI[r];
        }
    }

    const T qR = buf[2 * quarterN];
    const T qI = buf[2 * quarterN + 1];
    buf[2 * quarterN] = (T(2) * scale) * qR;
    buf[2 * quarterN + 1] = -(T(2) * scale) * qI;
}

template <typename T>
inline void rfftInversePack(const T* inRaw, T* scratchRaw,
                            const T* __restrict twRe, const T* __restrict twIm,
                            std::size_t nfft, T scale) noexcept
{
    if (inRaw == scratchRaw) {
        rfftInversePackInPlace<T>(scratchRaw, twRe, twIm, nfft, scale);
    } else {
        rfftInversePackOutOfPlace<T>(inRaw, scratchRaw, twRe, twIm, nfft,
                                     scale);
    }
}

template <typename T>
void rfftInverse(const std::complex<T>* inputHalfSpectrum,
                 std::complex<T>* complexInterleavedScratchInput,
                 std::complex<T>* complexInterleavedScratchOutput,
                 T* outputRealSequence, const std::complex<T>* twiddleFactors,
                 const std::size_t nfft, bool normalize = false) noexcept
{
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;
    const T* inRaw = reinterpret_cast<const T*>(inputHalfSpectrum);
    T* scratch0Raw = reinterpret_cast<T*>(complexInterleavedScratchInput);
    T* scratch1Raw = reinterpret_cast<T*>(complexInterleavedScratchOutput);
    const T* cfftTw = reinterpret_cast<const T*>(twiddleFactors);
    const T* rfftTw = reinterpret_cast<const T*>(twiddleFactors + halfN);
    const T scale = normalize ? (T(1) / static_cast<T>(nfft)) : T(1);

    if (useNativeRfft<T>(nfft)) {
        // Native real-valued DIF Stockham (scratch1Raw is always distinct from inRaw)
#if defined(SRFFT_USE_AARCH64_NEON)
        if constexpr (sizeof(T) == 4) {
            rfftNativeInvNeon(inRaw, outputRealSequence, scratch1Raw, cfftTw,
                              nfft, scale);
            return;
        }
#endif
        rfftNativeInverse<T>(inRaw, outputRealSequence, scratch1Raw, cfftTw,
                             nfft, scale);
        return;
    }

    if (halfN >= kL2BlockedMinN<T> && halfN <= kFourStepMaxN) {
        if (halfN >= kL2StripMinN<T>) {
            constexpr std::size_t kFusedB = (sizeof(T) == 4) ? 16 : 8;
            rfftInverseFourStepFusedImpl<T, kFusedB>(inRaw, outputRealSequence,
                                                     scratch1Raw, cfftTw,
                                                     rfftTw, halfN, scale);
        } else {
            rfftInverseFourStepDirectFused<T>(inRaw, outputRealSequence, cfftTw,
                                              rfftTw, halfN, scale);
        }
        return;
    }

    rfftInversePack<T>(inRaw, scratch0Raw, rfftTw, rfftTw + quarterN, nfft,
                       scale);
    cfftCore<T, true>(scratch0Raw, outputRealSequence, cfftTw, halfN,
                      scratch1Raw);
}

} // namespace internal

/*
 * ==============================================================================
 *
 * Public API
 * We split the library in an internal part and an external part in order to
 * separate the implementation from the interface.
 *
 * ==============================================================================
 */

inline bool isRadix2(const std::size_t N)
{
    return (N > 0) && ((N & (N - 1)) == 0);
}

enum class FFTSTATUS {
    OK = 0,
    INVALID_SIZE = -1,
    NULL_POINTER = -2,
};

template <typename T>
FFTSTATUS
populateCfftTwiddleFactorsForward(const std::size_t nfft,
                                  std::complex<T>* twiddleFactors,
                                  const std::size_t twiddleFactorSize) noexcept
{
    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::populateCfftTwiddles<T>(twiddleFactors, nfft, false);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS
populateCfftTwiddleFactorsBackward(const std::size_t nfft,
                                   std::complex<T>* twiddleFactors,
                                   const std::size_t twiddleFactorSize) noexcept
{
    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::populateCfftTwiddles<T>(twiddleFactors, nfft, true);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS
populateRfftTwiddleFactorsForward(const std::size_t nfft,
                                  std::complex<T>* twiddleFactors,
                                  const std::size_t twiddleFactorSize) noexcept
{
    if (!isRadix2(nfft)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactorSize != nfft) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::populateRfftTwiddles<T>(twiddleFactors, nfft, false);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS
populateRfftTwiddleFactorsBackward(const std::size_t nfft,
                                   std::complex<T>* twiddleFactors,
                                   const std::size_t twiddleFactorSize) noexcept
{
    if (!isRadix2(nfft)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactorSize != nfft) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::populateRfftTwiddles<T>(twiddleFactors, nfft, true);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS performCfftForward(const std::size_t nfft,
                             std::complex<T>* twiddleFactors,
                             const std::size_t twiddleFactorSize,
                             std::complex<T>* in, const std::size_t inSize,
                             std::complex<T>* out, const std::size_t outSize)
{
    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != inSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != outSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (in == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (out == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::cfftForward<T>(in, out, twiddleFactors, nfft);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS performCfftBackward(const std::size_t nfft,
                              std::complex<T>* twiddleFactors,
                              const std::size_t twiddleFactorSize,
                              std::complex<T>* in, const std::size_t inSize,
                              std::complex<T>* out, const std::size_t outSize)
{
    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != inSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != outSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (in == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (out == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::cfftInverse<T>(in, out, twiddleFactors, nfft);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS performRfftForward(const std::size_t nfft,
                             std::complex<T>* twiddleFactors,
                             const std::size_t twiddleFactorSize, const T* in,
                             const std::size_t inSize, std::complex<T>* out,
                             const std::size_t outSize,
                             std::complex<T>* scratch, std::size_t scratchSize)
{
    if (!isRadix2(nfft)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != inSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (outSize != (nfft / 2 + 1)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (scratchSize != (nfft / 2 + 1)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (in == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (out == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (scratch == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::rfftForward<T>(in, scratch, out, twiddleFactors, nfft);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS
performRfftBackward(const std::size_t nfft, std::complex<T>* twiddleFactors,
                    const std::size_t twiddleFactorSize,
                    const std::complex<T>* in, const std::size_t inSize, T* out,
                    const std::size_t outSize, std::complex<T>* scratch0,
                    std::complex<T>* scratch1, std::size_t scratchSize,
                    const bool normalize = false)
{
    if (nfft != twiddleFactorSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if ((nfft / 2 + 1) != inSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (nfft != outSize) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (scratchSize != (nfft / 2 + 1)) {
        return FFTSTATUS::INVALID_SIZE;
    }

    if (twiddleFactors == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (in == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (out == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (scratch0 == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    if (scratch1 == nullptr) {
        return FFTSTATUS::NULL_POINTER;
    }

    internal::rfftInverse<T>(in, scratch0, scratch1, out, twiddleFactors, nfft,
                             normalize);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS performRfftBackwardWithInputAsScratch(
    const std::size_t nfft, std::complex<T>* twiddleFactors,
    const std::size_t twiddleFactorSize, std::complex<T>* in,
    const std::size_t inSize, T* out, const std::size_t outSize,
    std::complex<T>* scratch, std::size_t scratchSize,
    const bool normalize = false)
{
    FFTSTATUS status;
    status = performRfftBackward<T>(nfft, twiddleFactors, twiddleFactorSize, in,
                                    inSize, out, outSize, in, scratch,
                                    scratchSize, normalize);

    return status;
}
} // namespace splitradixfft

/*
 * MIT License
 *
 * Copyright (c) 2024 the split-radix-fft authors (see LICENSE)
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
 * detail/plan.hpp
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

} // namespace internal
} // namespace splitradixfft

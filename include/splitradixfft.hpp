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
template <typename T>
constexpr std::size_t kAnchorStep = (sizeof(T) == 4) ? 16 : 32;
constexpr std::size_t kPrefetchRows = 8;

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
    constexpr std::size_t anchorStep = kAnchorStep<T>;

    // Store per-column step W_N^c as flat SoA (stepRe[0..C-1], stepIm[0..C-1])
    // so both aligned and +1-shifted Four-Step strips do contiguous SIMD loads.
    T* stepRe = tw + off;
    T* stepIm = stepRe + C;
    for (std::size_t c = 0; c < C; ++c) {
        const double ang = twoPiOverN * static_cast<double>(c);
        stepRe[c] = static_cast<T>(std::cos(ang));
        stepIm[c] = static_cast<T>(std::sin(ang));
    }

    // Store anchor rows k1 = anchorStep, 2*anchorStep, ... as flat SoA
    T* anchorBuf = stepIm + C;
    const std::size_t numAnchors =
        (R > anchorStep) ? (R / anchorStep - 1) : 0;
    for (std::size_t a = 0; a < numAnchors; ++a) {
        const std::size_t k1 = (a + 1) * anchorStep;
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

// Populates opaque RFFT twiddles for real FFT size nfft = 2 * M:
//   [0 .. M-1]          : internal CFFT twiddle table for size M
//   [M .. M + ...]      :
//     - For large fused Four-Step (kL2BlockedMinN <= M <= kFourStepMaxN):
//         Factorized 2D RFFT twiddles (<= 1024 entries = <= 8 KiB in L1D):
//           Forward : twRow = W_{2C}^{k2} (C entries), twCol = W_{2M}^{k1} (R entries)
//           Backward: twRow = W_{2R}^{r}  (R entries), twCol = W_{2M}^{c}  (C entries)
//     - Otherwise:
//         Flat SoA unscramble/pack twiddles W_{nfft}^k (k=0..Q-1)
template <typename T>
void populateRfftTwiddles(std::complex<T>* twiddleFactors,
                          const std::size_t nfft,
                          bool inverseTransform) noexcept
{
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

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
inline void vecStageRadix4(Vec<T>* __restrict data, std::size_t n,
                           std::size_t m, const T* __restrict tw) noexcept
{
    constexpr int W = Vec<T>::W;
    const std::size_t step = 4 * m;
    const T* __restrict w1r = tw;
    const T* __restrict w1i = tw + m;
    const T* __restrict w2r = tw + 2 * m;
    const T* __restrict w2i = tw + 3 * m;
    const T* __restrict w3r = tw + 4 * m;
    const T* __restrict w3i = tw + 5 * m;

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
inline void vecStageRadix8(Vec<T>* __restrict data, std::size_t n,
                           std::size_t m, const T* __restrict tw) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr T c = invSqrt2<T>;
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
inline void applyTwiddleSeg(Vec<T>* __restrict tile, std::size_t count,
                            const Vec<T>& __restrict initW,
                            const Vec<T>& __restrict stepW) noexcept
{
    constexpr int W = Vec<T>::W;
    Vec<T> cur = initW;
    for (std::size_t k = 0; k < count; ++k) {
        Vec<T>& v = tile[k];
        for (int l = 0; l < W; ++l) {
            const T vr = v.re[l], vi = v.im[l];
            const T wr = cur.re[l], wi = cur.im[l];
            v.re[l] = vr * wr - vi * wi;
            v.im[l] = vr * wi + vi * wr;
            const T nr = wr * stepW.re[l] - wi * stepW.im[l];
            const T ni = wr * stepW.im[l] + wi * stepW.re[l];
            cur.re[l] = nr;
            cur.im[l] = ni;
        }
    }
}

template <typename T>
inline void applyTwiddleInPlace(Vec<T>* __restrict tile, std::size_t R,
                                std::size_t C, std::size_t c0,
                                const T* __restrict stepBuf,
                                const T* __restrict anchorBuf) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr std::size_t anchorStep = kAnchorStep<T>;

    const T* __restrict stepRe = stepBuf;
    const T* __restrict stepIm = stepBuf + C;
    Vec<T> stepW;
    for (int l = 0; l < W; ++l) {
        stepW.re[l] = stepRe[c0 + static_cast<std::size_t>(l)];
        stepW.im[l] = stepIm[c0 + static_cast<std::size_t>(l)];
    }

    // First segment: k1 == 0 has W == 1 (skip), apply k1 = 1 .. anchorStep - 1
    const std::size_t firstEnd = (R < anchorStep) ? R : anchorStep;
    applyTwiddleSeg<T>(tile + 1, firstEnd - 1, stepW, stepW);

    for (std::size_t segStart = anchorStep; segStart < R;
         segStart += anchorStep) {
        const std::size_t aIdx = segStart / anchorStep - 1;
        const T* __restrict aRe = anchorBuf + aIdx * (2 * C);
        const T* __restrict aIm = aRe + C;
        Vec<T> initW;
        for (int l = 0; l < W; ++l) {
            initW.re[l] = aRe[c0 + static_cast<std::size_t>(l)];
            initW.im[l] = aIm[c0 + static_cast<std::size_t>(l)];
        }
        applyTwiddleSeg<T>(tile + segStart, anchorStep, initW, stepW);
    }
}

template <typename T>
inline void applyTwiddleCols(Vec<T>* __restrict tile, std::size_t R,
                             std::size_t C, const std::size_t* cols,
                             const T* __restrict stepBuf,
                             const T* __restrict anchorBuf) noexcept
{
    constexpr int W = Vec<T>::W;
    constexpr std::size_t anchorStep = kAnchorStep<T>;

    const T* __restrict stepRe = stepBuf;
    const T* __restrict stepIm = stepBuf + C;
    Vec<T> stepW;
    for (int l = 0; l < W; ++l) {
        stepW.re[l] = stepRe[cols[l]];
        stepW.im[l] = stepIm[cols[l]];
    }

    const std::size_t firstEnd = (R < anchorStep) ? R : anchorStep;
    applyTwiddleSeg<T>(tile + 1, firstEnd - 1, stepW, stepW);

    for (std::size_t segStart = anchorStep; segStart < R;
         segStart += anchorStep) {
        const std::size_t aIdx = segStart / anchorStep - 1;
        const T* __restrict aRe = anchorBuf + aIdx * (2 * C);
        const T* __restrict aIm = aRe + C;
        Vec<T> initW;
        for (int l = 0; l < W; ++l) {
            initW.re[l] = aRe[cols[l]];
            initW.im[l] = aIm[cols[l]];
        }
        applyTwiddleSeg<T>(tile + segStart, anchorStep, initW, stepW);
    }
}

template <typename T>
inline void storeTransposedTileCols(const Vec<T>* __restrict tile,
                                    T* __restrict out, std::size_t R,
                                    const std::size_t* cols) noexcept
{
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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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
inline void rfftForwardUnscramble(T* __restrict outRaw,
                                  const T* __restrict twRe,
                                  const T* __restrict twIm,
                                  std::size_t nfft) noexcept
{
    constexpr std::size_t B = static_cast<std::size_t>(Vec<T>::W);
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

    alignas(16) T ar[B], ai[B], br[B], bi[B], trBuf[B], tiBuf[B];
    alignas(16) T oLoR[B], oLoI[B], oHiR[B], oHiI[B];

    std::size_t idx = 1;
    // Forward-load both lower and upper halves so GCC emits 100% NEON ld2/st2
    for (; idx + B <= quarterN; idx += B) {
        const T* __restrict pLo = outRaw + 2 * idx;
        const T* __restrict pHiFwd = outRaw + 2 * (halfN - idx - B + 1);
        const T* __restrict wr = twRe + idx;
        const T* __restrict wi = twIm + idx;

        for (std::size_t k = 0; k < B; ++k) {
            ar[k] = pLo[2 * k];
            ai[k] = pLo[2 * k + 1];
            trBuf[k] = pHiFwd[2 * k];
            tiBuf[k] = pHiFwd[2 * k + 1];
        }
        for (std::size_t k = 0; k < B; ++k) {
            br[k] = trBuf[B - 1 - k];
            bi[k] = tiBuf[B - 1 - k];
        }

        for (std::size_t k = 0; k < B; ++k) {
            const T er = T(0.5) * (ar[k] + br[k]);
            const T ei = T(0.5) * (ai[k] - bi[k]);
            const T orr = T(0.5) * (ai[k] + bi[k]);
            const T ori = T(-0.5) * (ar[k] - br[k]);
            const T tr = orr * wr[k] - ori * wi[k];
            const T ti = orr * wi[k] + ori * wr[k];
            oLoR[k] = er + tr;
            oLoI[k] = ei + ti;
            oHiR[k] = er - tr;
            oHiI[k] = -(ei - ti);
        }

        for (std::size_t k = 0; k < B; ++k) {
            trBuf[k] = oHiR[B - 1 - k];
            tiBuf[k] = oHiI[B - 1 - k];
        }

        T* __restrict dLo = outRaw + 2 * idx;
        T* __restrict dHiFwd = outRaw + 2 * (halfN - idx - B + 1);
        for (std::size_t k = 0; k < B; ++k) {
            dLo[2 * k] = oLoR[k];
            dLo[2 * k + 1] = oLoI[k];
            dHiFwd[2 * k] = trBuf[k];
            dHiFwd[2 * k + 1] = tiBuf[k];
        }
    }

    for (; idx < quarterN; ++idx) {
        const T aR = outRaw[2 * idx], aI = outRaw[2 * idx + 1];
        const std::size_t mir = halfN - idx;
        const T bR = outRaw[2 * mir], bI = outRaw[2 * mir + 1];
        const T er = T(0.5) * (aR + bR);
        const T ei = T(0.5) * (aI - bI);
        const T orr = T(0.5) * (aI + bI);
        const T ori = T(-0.5) * (aR - bR);
        const T wR = twRe[idx], wI = twIm[idx];
        const T tr = orr * wR - ori * wI;
        const T ti = orr * wI + ori * wR;
        outRaw[2 * idx] = er + tr;
        outRaw[2 * idx + 1] = ei + ti;
        outRaw[2 * mir] = er - tr;
        outRaw[2 * mir + 1] = -(ei - ti);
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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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
            for (std::size_t u = 0; u < B; ++u) {
                ar[u] = sA[2 * u];
                ai[u] = sA[2 * u + 1];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                br[u] = sB[2 * uMir];
                bi[u] = sB[2 * uMir + 1];
            }

            const T wrRow = rowRe[k2];
            const T wiRow = rowIm[k2];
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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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
            for (std::size_t u = 0; u < B; ++u) {
                ar[u] = pA[2 * u];
                ai[u] = pA[2 * u + 1];
            }
            for (std::size_t u = 0; u < B; ++u) {
                const std::size_t uMir = B - 1 - u;
                br[u] = pB[2 * uMir];
                bi[u] = pB[2 * uMir + 1];
            }

            const T wrRow = rowRe[r];
            const T wiRow = rowIm[r];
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

            T* __restrict dA = stripA + r * (2 * B);
            T* __restrict dB = stripB + rMir * (2 * B);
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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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
    const T* __restrict anchorBuf = stepBuf + 2 * C;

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

    if (halfN >= 16 && halfN < kL2BlockedMinN<T>) {
        if constexpr (sizeof(T) == 4) {
            cfftStockham<T, false>(inputRealSequence, outRaw, scratchRaw,
                                   cfftTw, halfN);
        } else {
            cfftL1Iterative<T, false>(inputRealSequence, outRaw, cfftTw, halfN);
        }
        rfftForwardUnscramble<T>(outRaw, rfftTw, rfftTw + quarterN, nfft);
        return;
    }

    cfftCore<T, false>(inputRealSequence, outRaw, cfftTw, halfN, scratchRaw);
    rfftForwardUnscramble<T>(outRaw, rfftTw, rfftTw + quarterN, nfft);
}

template <typename T>
inline void rfftInversePack(const T* inRaw, T* scratchRaw,
                            const T* __restrict twRe, const T* __restrict twIm,
                            std::size_t nfft, T scale) noexcept
{
    constexpr std::size_t B = static_cast<std::size_t>(Vec<T>::W);
    const std::size_t halfN = nfft / 2;
    const std::size_t quarterN = nfft / 4;

    const T dc = inRaw[0];
    const T nyq = inRaw[2 * halfN];
    scratchRaw[0] = scale * (dc + nyq);
    scratchRaw[1] = scale * (dc - nyq);

    if (quarterN == 0) {
        return;
    }

    alignas(16) T ar[B], ai[B], br[B], bi[B], trBuf[B], tiBuf[B];
    alignas(16) T oLoR[B], oLoI[B], oHiR[B], oHiI[B];

    std::size_t idx = 1;
    // Load-before-store per B-element block makes inRaw == scratchRaw safe
    for (; idx + B <= quarterN; idx += B) {
        const T* pLo = inRaw + 2 * idx;
        const T* pHiFwd = inRaw + 2 * (halfN - idx - B + 1);
        const T* __restrict wr = twRe + idx;
        const T* __restrict wi = twIm + idx;

        for (std::size_t k = 0; k < B; ++k) {
            ar[k] = pLo[2 * k];
            ai[k] = pLo[2 * k + 1];
            trBuf[k] = pHiFwd[2 * k];
            tiBuf[k] = pHiFwd[2 * k + 1];
        }
        for (std::size_t k = 0; k < B; ++k) {
            br[k] = trBuf[B - 1 - k];
            bi[k] = tiBuf[B - 1 - k];
        }

        for (std::size_t k = 0; k < B; ++k) {
            const T er = scale * (ar[k] + br[k]);
            const T ei = scale * (ai[k] - bi[k]);
            const T orr = -scale * (ai[k] + bi[k]);
            const T ori = scale * (ar[k] - br[k]);
            const T tr = orr * wr[k] - ori * wi[k];
            const T ti = orr * wi[k] + ori * wr[k];
            oLoR[k] = er + tr;
            oLoI[k] = ei + ti;
            oHiR[k] = er - tr;
            oHiI[k] = -(ei - ti);
        }

        for (std::size_t k = 0; k < B; ++k) {
            trBuf[k] = oHiR[B - 1 - k];
            tiBuf[k] = oHiI[B - 1 - k];
        }

        T* dLo = scratchRaw + 2 * idx;
        T* dHiFwd = scratchRaw + 2 * (halfN - idx - B + 1);
        for (std::size_t k = 0; k < B; ++k) {
            dLo[2 * k] = oLoR[k];
            dLo[2 * k + 1] = oLoI[k];
            dHiFwd[2 * k] = trBuf[k];
            dHiFwd[2 * k + 1] = tiBuf[k];
        }
    }

    for (; idx < quarterN; ++idx) {
        const T aR = inRaw[2 * idx], aI = inRaw[2 * idx + 1];
        const std::size_t mir = halfN - idx;
        const T bR = inRaw[2 * mir], bI = inRaw[2 * mir + 1];
        const T er = scale * (aR + bR);
        const T ei = scale * (aI - bI);
        const T orr = -scale * (aI + bI);
        const T ori = scale * (aR - bR);
        const T wR = twRe[idx], wI = twIm[idx];
        const T tr = orr * wR - ori * wI;
        const T ti = orr * wI + ori * wR;
        scratchRaw[2 * idx] = er + tr;
        scratchRaw[2 * idx + 1] = ei + ti;
        scratchRaw[2 * mir] = er - tr;
        scratchRaw[2 * mir + 1] = -(ei - ti);
    }

    const T qR = inRaw[2 * quarterN];
    const T qI = inRaw[2 * quarterN + 1];
    scratchRaw[2 * quarterN] = (T(2) * scale) * qR;
    scratchRaw[2 * quarterN + 1] = -(T(2) * scale) * qI;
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

    if (halfN >= 16 && halfN < kL2BlockedMinN<T>) {
        rfftInversePack<T>(inRaw, scratch0Raw, rfftTw, rfftTw + quarterN, nfft,
                           scale);
        if constexpr (sizeof(T) == 4) {
            cfftStockham<T, true>(scratch0Raw, outputRealSequence, scratch1Raw,
                                  cfftTw, halfN);
        } else {
            cfftL1Iterative<T, true>(scratch0Raw, outputRealSequence, cfftTw,
                                     halfN);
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

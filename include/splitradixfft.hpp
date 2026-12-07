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
 * Simple library for an fft. By composition of the algorithm, the rfft is by
 * default normalized but the cfft is currently not normalized.
 *
 * ==============================================================================
 */

#pragma once
#include <complex>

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

// removed constexpr, unsupported in clang
template <typename T>
static T invSqrt2{T(1.0 / std::sqrt((T)2))};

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
inline C rot90(C input)
{
    return F ? C(-input.imag(), input.real()) : C(input.imag(), -input.real());
}

template <typename T, typename C, bool F>
inline C rot45(C input)
{
    return F ? (C(input.real() - input.imag(), input.real() + input.imag())) *
                   invSqrt2<T>
             : (C(input.real() + input.imag(), -input.real() + input.imag())) *
                   invSqrt2<T>;
}

template <typename T, typename C, bool F>
inline C rot135(C input)
{
    return F ? (C(-input.real() - input.imag(), input.real() - input.imag())) *
                   invSqrt2<T>
             : (C(-input.real() + input.imag(), -input.real() - input.imag())) *
                   invSqrt2<T>;
}

template <typename T>
void populateCfftTwiddles(std::complex<T>* twiddleFactors, std::size_t nfft,
                          bool inverseTransform)
{
    T pi{std::acos((T)-1)};
    for (std::size_t i = 0; i < nfft; i++) {
        twiddleFactors[i] =
            inverseTransform
                ? std::exp(std::complex<T>(0, (T)i * (T)2 * pi / ((T)nfft)))
                : std::exp(std::complex<T>(0, -(T)i * (T)2 * pi / ((T)nfft)));
    }
}

template <typename T, bool F>
void transformRecursion(const std::complex<T>* __restrict in,
                        std::complex<T>* __restrict out,
                        const std::complex<T>* __restrict twiddle,
                        std::size_t offset, std::size_t stride, std::size_t N,
                        std::size_t mask)
{
    using C = std::complex<T>;
    switch (N) {
    case 1: {
        out[0] = in[offset & mask];
        break;
    }
    case 2: {
        C y0{in[(offset)&mask]};
        C y1{in[(offset + stride) & mask]};
        out[0] = y0 + y1;
        out[1] = y0 - y1;
        break;
    }
    case 4: {
        C y0{in[(offset)&mask]};
        C y1{in[(offset + stride) & mask]};
        C y2{in[(offset + 2 * stride) & mask]};
        C y3{in[(offset + 3 * stride) & mask]};
        const C a0 = y0 + y2;
        const C a1 = y0 - y2;
        const C b0 = y1 + y3;
        const C b1 = rot90<C, F>(y1 - y3);
        out[0] = a0 + b0;
        out[1] = a1 + b1;
        out[2] = a0 - b0;
        out[3] = a1 - b1;
        break;
    }
    case 8: {
        C y0{in[offset & mask]};
        C y1{in[(offset + stride) & mask]};
        C y2{in[(offset + 2 * stride) & mask]};
        C y3{in[(offset + 3 * stride) & mask]};
        C y4{in[(offset + 4 * stride) & mask]};
        C y5{in[(offset + 5 * stride) & mask]};
        C y6{in[(offset + 6 * stride) & mask]};
        C y7{in[(offset + 7 * stride) & mask]};
        const C s0 = y0 + y4;
        const C d0 = y0 - y4;
        const C s1 = y1 + y5;
        const C d1 = y1 - y5;
        const C s2 = y2 + y6;
        const C d2 = y2 - y6;
        const C s3 = y3 + y7;
        const C d3 = y3 - y7;

        const C e0 = s0 + s2;
        const C e1 = s0 - s2;
        const C e2 = s1 + s3;
        const C e3 = rot90<C, F>(s1 - s3);
        out[0] = e0 + e2;
        out[4] = e0 - e2;
        out[2] = e1 + e3;
        out[6] = e1 - e3;

        const C t1 = rot45<T, C, F>(d1);
        const C t2 = rot90<C, F>(d2);
        const C t3 = rot135<T, C, F>(d3);
        const C o0 = d0 + t2;
        const C o1 = d0 - t2;
        const C o2 = t1 + t3;
        const C o3 = rot90<C, F>(t1 - t3);
        out[1] = o0 + o2;
        out[5] = o0 - o2;
        out[3] = o1 + o3;
        out[7] = o1 - o3;
        break;
    }
    default: {
        transformRecursion<T, F>(in, out, twiddle, offset, 2 * stride, N / 2,
                                 mask);
        transformRecursion<T, F>(in, out + N / 2, twiddle, offset + stride,
                                 4 * stride, N / 4, mask);
        transformRecursion<T, F>(in, out + 3 * N / 4, twiddle, offset - stride,
                                 4 * stride, N / 4, mask);
        const std::size_t q = N / 4;
        C* __restrict p0 = out;
        C* __restrict p1 = out + q;
        C* __restrict p2 = out + 2 * q;
        C* __restrict p3 = out + 3 * q;

        // i == 0: twiddle[0] == (1, 0)
        {
            const C u1 = p0[0];
            const C u3 = p1[0];
            const C z1 = p2[0];
            const C z3 = p3[0];
            const C tSum = z1 + z3;
            const C tDiff = rot90<C, F>(z1 - z3);
            p0[0] = u1 + tSum;
            p2[0] = u1 - tSum;
            p1[0] = u3 + tDiff;
            p3[0] = u3 - tDiff;
        }

        for (std::size_t i = 1; i < q; i++) {
            const C u1 = p0[i];
            const C u3 = p1[i];
            const C w = twiddle[i * stride];
            const C z1 = cmul(p2[i], w);
            const C z3 = cmulConj(p3[i], w);
            const C tSum = z1 + z3;
            const C tDiff = rot90<C, F>(z1 - z3);
            p0[i] = u1 + tSum;
            p2[i] = u1 - tSum;
            p1[i] = u3 + tDiff;
            p3[i] = u3 - tDiff;
        }
    }
    }
}

template <typename T, bool F = false>
void cfftForward(const std::complex<T>* in, std::complex<T>* out,
                 const std::complex<T>* twiddle, std::size_t nfft)
{
    transformRecursion<T, F>(in, out, twiddle, (std::size_t)0, (std::size_t)1,
                             nfft, nfft - 1);
}

template <typename T, bool F = true>
void cfftInverse(const std::complex<T>* in, std::complex<T>* out,
                 const std::complex<T>* twiddle, std::size_t nfft)
{
    transformRecursion<T, F>(in, out, twiddle, 0, 1, nfft, nfft - 1);
}

template <typename T>
void populateRfftTwiddles(std::complex<T>* twiddleFactors,
                          const std::size_t nfft, bool inverseTransform)
{
    // Populate twiddle factors for the real-valued fft. I.e. the first half
    // should only contain the even numbered entries of the twiddle factors
    // corresponding to a FFT of nfft/2. The second half should be the
    // corresponding odd entries.
    T pi{std::acos((T)-1)};
    for (std::size_t idx = 0; idx < nfft / 2; idx++) {
        twiddleFactors[idx] =
            inverseTransform ? std::exp(std::complex<T>(0, (T)(2 * idx) * (T)2 *
                                                               pi / ((T)nfft)))
                             : std::exp(std::complex<T>(
                                   0, -(T)(2 * idx) * (T)2 * pi / ((T)nfft)));
    }
    for (std::size_t idx = nfft / 2; idx < nfft; idx++) {
        twiddleFactors[idx] =
            inverseTransform
                ? std::exp(std::complex<T>(0, (T)(2 * idx + 1) * (T)2 * pi /
                                                  ((T)nfft)))
                : std::exp(std::complex<T>(0, -(T)(2 * idx + 1) * (T)2 * pi /
                                                  ((T)nfft)));
    }
}

template <typename T>
void interleaveSequence(const T* in, std::complex<T>* out,
                        const std::size_t nfft)
{
    // Interleave the real input sequence with even samples as the real values
    // and odd samples as the imaginary values of the complex output array.
    for (std::size_t idx = 0; idx < nfft / 2; idx++) {
        out[idx].real(in[idx * 2]);
        out[idx].imag(in[idx * 2 + 1]);
    }
}

template <typename T>
void deinterleaveSequence(const std::complex<T>* in, T* out,
                          const std::size_t nfft)
{
    for (std::size_t idx = 0; idx < nfft / 2; idx++) {
        out[2 * idx] = in[idx].real();
        out[2 * idx + 1] = in[idx].imag();
    }
}

template <typename T>
void rfftForward(std::complex<T>* in, std::complex<T>* out,
                 const std::complex<T>* twiddleFactors, const std::size_t nfft)
{
    using C = std::complex<T>;
    // Perform the fft on two real sequences (encoded using the real and
    // imaginary values of the input array) simultaneously.
    cfftForward<T>(in, out, twiddleFactors, nfft / 2);

    // Unscramble the intermediate spectrum into the symmetric half-spectrum
    // Tmp variables
    C xEven, xOdd, xEvenInv, xOddInv;
    C j{0, 1};
    // Handle the i=0 and Nyquist case seperately
    out[0] = std::conj(out[0]) + j * std::conj(out[0]);
    out[nfft / 2].real(out[0].imag());
    out[nfft / 2].imag(0);
    out[0].imag(0);

    for (unsigned int idx = 1; idx < nfft / 4; ++idx) {
        xEven = T(0.5) * (out[idx] + std::conj(out[nfft / 2 - idx]));
        xOdd = -T(0.5) * j * (out[idx] - std::conj(out[nfft / 2 - idx]));
        xEvenInv = T(0.5) * (out[nfft / 2 - idx] + std::conj(out[idx]));
        xOddInv = -T(0.5) * j * (out[nfft / 2 - idx] - std::conj(out[idx]));
        // Even / Odd entry lookup of the twiddle factors. This is done to reuse
        // the twiddle factors for the cfft of size nfft/2.
        if (idx % 2 == 0) {
            out[idx] = xEven + xOdd * twiddleFactors[idx / 2];
            out[nfft / 2 - idx] =
                xEvenInv + xOddInv * twiddleFactors[nfft / 4 - (idx / 2)];
        } else {
            out[idx] = xEven + xOdd * twiddleFactors[nfft / 2 + idx / 2];
            out[nfft / 2 - idx] =
                xEvenInv +
                xOddInv * twiddleFactors[nfft / 2 + nfft / 4 - 1 - (idx / 2)];
        }
    }
    xEven = T(0.5) * (out[nfft / 4] + std::conj(out[nfft / 4]));
    xOdd = -T(0.5) * j * (out[nfft / 4] - std::conj(out[nfft / 4]));
    out[nfft / 4] = xEven + xOdd * twiddleFactors[nfft / 8];
}

template <typename T>
void rfftForward(const T* inputRealSequence,
                 std::complex<T>* complexInterleavedScratch,
                 std::complex<T>* outputHalfSpectrum,
                 const std::complex<T>* twiddleFactors, const std::size_t nfft)
{
    interleaveSequence<T>(inputRealSequence, complexInterleavedScratch, nfft);
    rfftForward<T>(complexInterleavedScratch, outputHalfSpectrum,
                   twiddleFactors, nfft);
}

template <typename T>
void rfftInverse(const std::complex<T>* in, std::complex<T>* scratch,
                 std::complex<T>* out, const std::complex<T>* twiddleFactors,
                 std::size_t nfft)
{
    // Note that this function will overwrite the input!
    using C = std::complex<T>;
    // Tmp variables
    C xEven, xOdd, xEvenInv, xOddInv;
    C j{0, 1};

    scratch[0].imag(in[nfft / 2].real());
    // Handle i = 0 seperately because the Nyquist sample is
    // stored as spectrum[0].imag().
    xEven.real(T(0.5) * (in[0].real() + scratch[0].imag()));
    xEven.imag(0);
    xOdd.real(T(0.5) * (in[0].real() - scratch[0].imag()));
    xOdd.imag(0);
    scratch[0] = xEven + j * xOdd;
    for (std::size_t idx = 1; idx < nfft / 4; ++idx) {
        xEven = T(0.5) * (in[idx] + std::conj(in[nfft / 2 - idx]));
        xOdd = T(0.5) * j * (in[idx] - std::conj(in[nfft / 2 - idx]));
        xEvenInv = T(0.5) * (in[nfft / 2 - idx] + std::conj(in[idx]));
        xOddInv = T(0.5) * j * (in[nfft / 2 - idx] - std::conj(in[idx]));
        // Even / Odd entry lookup of the twiddle factors. This is done to reuse
        // the twiddle factors for the cfft of size nfft/2.
        if (idx % 2 == 0) {
            scratch[idx] = xEven + xOdd * twiddleFactors[idx / 2];
            scratch[nfft / 2 - idx] =
                xEvenInv + xOddInv * twiddleFactors[nfft / 4 - (idx / 2)];
        } else {
            scratch[idx] = xEven + xOdd * twiddleFactors[nfft / 2 + idx / 2];
            scratch[nfft / 2 - idx] =
                xEvenInv +
                xOddInv * twiddleFactors[nfft / 2 + nfft / 4 - 1 - (idx / 2)];
        }
    }
    xEven = T(0.5) * (in[nfft / 4] + std::conj(in[nfft / 4]));
    xOdd = T(0.5) * j * (in[nfft / 4] - std::conj(in[nfft / 4]));
    scratch[nfft / 4] = xEven + xOdd * twiddleFactors[nfft / 8];

    // Perform a complex valued FFT of the half-length complex sequence
    cfftInverse(scratch, out, twiddleFactors, nfft / 2);
}

template <typename T>
void rfftInverse(const std::complex<T>* inputHalfSpectrum,
                 std::complex<T>* complexInterleavedScratchInput,
                 std::complex<T>* complexInterleavedScratchOutput,
                 T* outputRealSequence, const std::complex<T>* twiddleFactors,
                 const std::size_t nfft)
{
    // Note that the inputHalfSpectrum will be overwritten!
    rfftInverse<T>(inputHalfSpectrum, complexInterleavedScratchInput,
                   complexInterleavedScratchOutput, twiddleFactors, nfft);
    deinterleaveSequence<T>(complexInterleavedScratchOutput, outputRealSequence,
                            nfft);
    for (size_t idx = 0; idx < nfft; idx++) {
        outputRealSequence[idx] *= (T)(2);
    }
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

inline bool isRadix2(const std::size_t N) {
    return  (N > 0) && ((N & (N - 1)) == 0);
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
                    std::complex<T>* scratch1, std::size_t scratchSize)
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

    internal::rfftInverse<T>(in, scratch0, scratch1, out, twiddleFactors, nfft);

    return FFTSTATUS::OK;
}

template <typename T>
FFTSTATUS performRfftBackwardWithInputAsScratch(
    const std::size_t nfft, std::complex<T>* twiddleFactors,
    const std::size_t twiddleFactorSize, std::complex<T>* in,
    const std::size_t inSize, T* out, const std::size_t outSize,
    std::complex<T>* scratch, std::size_t scratchSize)
{
    FFTSTATUS status;
    status =
        performRfftBackward<T>(nfft, twiddleFactors, twiddleFactorSize, in,
                               inSize, out, outSize, in, scratch, scratchSize);

    return status;
}
} // namespace splitradixfft

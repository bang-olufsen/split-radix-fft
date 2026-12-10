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
 * detail/kernels_neon.hpp
 * Portable, allocation-free 1D real & complex power-of-2 FFT library.
 * Uses an L1-resident mixed radix-8/4 engine for small/medium transforms and
 * a cache-blocked Four-Step (Bailey's) SoA-vectorized algorithm for large
 * transforms.
 *
 * ==============================================================================
 */

#pragma once
#include "plan.hpp"

#if defined(SRFFT_USE_AARCH64_NEON)

namespace splitradixfft {
namespace internal {
namespace neon {

inline float32x4_t rev4(float32x4_t v) noexcept
{
    v = vrev64q_f32(v);
    return vextq_f32(v, v, 2);
}

inline void transpose4x4(float32x4_t& r0, float32x4_t& r1,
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

inline void store4x4Strided(float* __restrict dst, std::size_t stride,
                                float32x4_t r0, float32x4_t r1,
                                float32x4_t r2, float32x4_t r3) noexcept
{
    transpose4x4(r0, r1, r2, r3);
    vst1q_f32(dst, r0);
    vst1q_f32(dst + stride, r1);
    vst1q_f32(dst + 2 * stride, r2);
    vst1q_f32(dst + 3 * stride, r3);
}

inline void load4x4Strided(const float* __restrict src, std::size_t stride,
                               float32x4_t& r0, float32x4_t& r1,
                               float32x4_t& r2, float32x4_t& r3) noexcept
{
    r0 = vld1q_f32(src);
    r1 = vld1q_f32(src + stride);
    r2 = vld1q_f32(src + 2 * stride);
    r3 = vld1q_f32(src + 3 * stride);
    transpose4x4(r0, r1, r2, r3);
}

inline float64x2_t rev2(float64x2_t v) noexcept
{
    return vextq_f64(v, v, 1);
}

inline void transpose2x2(float64x2_t& a, float64x2_t& b) noexcept
{
    const float64x2_t t0 = vtrn1q_f64(a, b);
    const float64x2_t t1 = vtrn2q_f64(a, b);
    a = t0;
    b = t1;
}

inline void store2x2Strided(double* __restrict dst, std::size_t stride,
                            float64x2_t a, float64x2_t b) noexcept
{
    transpose2x2(a, b);
    vst1q_f64(dst, a);
    vst1q_f64(dst + stride, b);
}

inline void load2x2Strided(const double* __restrict src, std::size_t stride,
                           float64x2_t& a, float64x2_t& b) noexcept
{
    a = vld1q_f64(src);
    b = vld1q_f64(src + stride);
    transpose2x2(a, b);
}

// =============================================================================
// Four-Step SoA-Vectorized Radix-8/4 Butterflies & Transposed Stores (float)
// =============================================================================

template <bool F>
inline void vecStage0Radix8(Vec<float>* __restrict data, std::size_t n) noexcept
{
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
}

template <bool F>
inline void vecStage0Radix4(Vec<float>* __restrict data, std::size_t n) noexcept
{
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
}

template <bool F>
SRFFT_NOINLINE void vecStageRadix4(Vec<float>* __restrict data, std::size_t n,
                                   std::size_t m,
                                   const float* __restrict tw) noexcept
{
    const std::size_t step = 4 * m;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + m;
    const float* __restrict w2r = tw + 2 * m;
    const float* __restrict w2i = tw + 3 * m;
    const float* __restrict w3r = tw + 4 * m;
    const float* __restrict w3i = tw + 5 * m;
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
}

template <bool F>
SRFFT_NOINLINE void vecStageRadix8(Vec<float>* __restrict data, std::size_t n,
                                   std::size_t m,
                                   const float* __restrict tw) noexcept
{
    const std::size_t step = 8 * m;
    const float* __restrict w1r = tw;
    const float* __restrict w1i = tw + m;
    const float* __restrict w2r = tw + 2 * m;
    const float* __restrict w2i = tw + 3 * m;
    const float* __restrict w3r = tw + 4 * m;
    const float* __restrict w3i = tw + 5 * m;
    const float* __restrict w4r = tw + 6 * m;
    const float* __restrict w4i = tw + 7 * m;
    const float* __restrict w5r = tw + 8 * m;
    const float* __restrict w5i = tw + 9 * m;
    const float* __restrict w6r = tw + 10 * m;
    const float* __restrict w6i = tw + 11 * m;
    const float* __restrict w7r = tw + 12 * m;
    const float* __restrict w7i = tw + 13 * m;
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
}

inline void storeTransposedTileCols(const Vec<float>* __restrict tile,
                                    float* __restrict out, std::size_t R,
                                    const std::size_t* cols) noexcept
{
    float* __restrict d0 = out + 2 * (cols[0] * R);
    float* __restrict d1 = out + 2 * (cols[1] * R);
    float* __restrict d2 = out + 2 * (cols[2] * R);
    float* __restrict d3 = out + 2 * (cols[3] * R);
    for (std::size_t k1 = 0; k1 < R; k1 += 4) {
        float32x4_t r0 = vld1q_f32(tile[k1 + 0].re);
        float32x4_t r1 = vld1q_f32(tile[k1 + 1].re);
        float32x4_t r2 = vld1q_f32(tile[k1 + 2].re);
        float32x4_t r3 = vld1q_f32(tile[k1 + 3].re);
        transpose4x4(r0, r1, r2, r3);
        float32x4_t i0 = vld1q_f32(tile[k1 + 0].im);
        float32x4_t i1 = vld1q_f32(tile[k1 + 1].im);
        float32x4_t i2 = vld1q_f32(tile[k1 + 2].im);
        float32x4_t i3 = vld1q_f32(tile[k1 + 3].im);
        transpose4x4(i0, i1, i2, i3);
        const float32x4x2_t p0{{r0, i0}};
        const float32x4x2_t p1{{r1, i1}};
        const float32x4x2_t p2{{r2, i2}};
        const float32x4x2_t p3{{r3, i3}};
        vst2q_f32(d0 + 2 * k1, p0);
        vst2q_f32(d1 + 2 * k1, p1);
        vst2q_f32(d2 + 2 * k1, p2);
        vst2q_f32(d3 + 2 * k1, p3);
    }
}

inline void storeTransposedTile(const Vec<float>* __restrict tile,
                                float* __restrict out, std::size_t R,
                                std::size_t c0) noexcept
{
    float* __restrict d0 = out + 2 * ((c0 + 0) * R);
    float* __restrict d1 = out + 2 * ((c0 + 1) * R);
    float* __restrict d2 = out + 2 * ((c0 + 2) * R);
    float* __restrict d3 = out + 2 * ((c0 + 3) * R);
    for (std::size_t k1 = 0; k1 < R; k1 += 4) {
        float32x4_t r0 = vld1q_f32(tile[k1 + 0].re);
        float32x4_t r1 = vld1q_f32(tile[k1 + 1].re);
        float32x4_t r2 = vld1q_f32(tile[k1 + 2].re);
        float32x4_t r3 = vld1q_f32(tile[k1 + 3].re);
        transpose4x4(r0, r1, r2, r3);
        float32x4_t i0 = vld1q_f32(tile[k1 + 0].im);
        float32x4_t i1 = vld1q_f32(tile[k1 + 1].im);
        float32x4_t i2 = vld1q_f32(tile[k1 + 2].im);
        float32x4_t i3 = vld1q_f32(tile[k1 + 3].im);
        transpose4x4(i0, i1, i2, i3);
        const float32x4x2_t p0{{r0, i0}};
        const float32x4x2_t p1{{r1, i1}};
        const float32x4x2_t p2{{r2, i2}};
        const float32x4x2_t p3{{r3, i3}};
        vst2q_f32(d0 + 2 * k1, p0);
        vst2q_f32(d1 + 2 * k1, p1);
        vst2q_f32(d2 + 2 * k1, p2);
        vst2q_f32(d3 + 2 * k1, p3);
    }
}

// =============================================================================
// Fused Four-Step RFFT Mirror Unscramble & Pack Helpers (float)
// =============================================================================

template <std::size_t B>
inline void rfftFwdUnscrambleStrip(const float* __restrict sA,
                                   const float* __restrict sB,
                                   float* __restrict dA, float* __restrict dB,
                                   const float* __restrict cReA,
                                   const float* __restrict cImA, float wrRow,
                                   float wiRow) noexcept
{
    const float32x4_t vWrRow = vdupq_n_f32(wrRow);
    const float32x4_t vWiRow = vdupq_n_f32(wiRow);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const float32x4_t vNegHalf = vdupq_n_f32(-0.5f);
    for (std::size_t u = 0; u < B; u += 4) {
        const std::size_t uMirBase = B - u - 4;
        const float32x4x2_t a = vld2q_f32(sA + 2 * u);
        const float32x4x2_t bRaw = vld2q_f32(sB + 2 * uMirBase);
        const float32x4_t br = rev4(bRaw.val[0]);
        const float32x4_t bi = rev4(bRaw.val[1]);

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
        oB.val[0] = rev4(vsubq_f32(er, tr));
        oB.val[1] = rev4(vsubq_f32(ti, ei));
        vst2q_f32(dB + 2 * uMirBase, oB);
    }
}

template <std::size_t B>
inline void rfftInvPackStrip(const float* __restrict pA,
                             const float* __restrict pB, float* __restrict dA,
                             float* __restrict dB, const float* __restrict cReA,
                             const float* __restrict cImA, float wrRow,
                             float wiRow, float scale) noexcept
{
    const float32x4_t vWrRow = vdupq_n_f32(wrRow);
    const float32x4_t vWiRow = vdupq_n_f32(wiRow);
    const float32x4_t vS = vdupq_n_f32(scale);
    const float32x4_t vNegS = vdupq_n_f32(-scale);
    for (std::size_t u = 0; u < B; u += 4) {
        const std::size_t uMirBase = B - u - 4;
        const float32x4x2_t a = vld2q_f32(pA + 2 * u);
        const float32x4x2_t bRaw = vld2q_f32(pB + 2 * uMirBase);
        const float32x4_t br = rev4(bRaw.val[0]);
        const float32x4_t bi = rev4(bRaw.val[1]);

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
        oB.val[0] = rev4(vsubq_f32(er, tr));
        oB.val[1] = rev4(vsubq_f32(ti, ei));
        vst2q_f32(dB + 2 * uMirBase, oB);
    }
}

inline void rfftFwdUnscrambleTile(const Vec<float>& vA, const Vec<float>& vB,
                                  float* __restrict dA, float* __restrict dB,
                                  const float* __restrict cReA,
                                  const float* __restrict cImA, float wrRow,
                                  float wiRow) noexcept
{
    const float32x4_t ar = vld1q_f32(vA.re);
    const float32x4_t ai = vld1q_f32(vA.im);
    const float32x4_t br = rev4(vld1q_f32(vB.re));
    const float32x4_t bi = rev4(vld1q_f32(vB.im));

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
    oB.val[0] = rev4(vsubq_f32(er, tr));
    oB.val[1] = rev4(vsubq_f32(ti, ei));
    vst2q_f32(dB, oB);
}

inline void rfftInvPackTile(const float* __restrict pA,
                            const float* __restrict pB, Vec<float>& vA,
                            Vec<float>& vB, const float* __restrict cReA,
                            const float* __restrict cImA, float wrRow,
                            float wiRow, float scale) noexcept
{
    const float32x4x2_t a = vld2q_f32(pA);
    const float32x4x2_t bRaw = vld2q_f32(pB);
    const float32x4_t br = rev4(bRaw.val[0]);
    const float32x4_t bi = rev4(bRaw.val[1]);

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
    vst1q_f32(vB.re, rev4(vsubq_f32(er, tr)));
    vst1q_f32(vB.im, rev4(vsubq_f32(ti, ei)));
}

// =============================================================================
// AArch64 NEON Native Real-Valued Stockham Radix-4/8/16 (float, 64 <= N <= 4096)
// Register-only 4-wide NEON: 4x4 register-transpose Stage 0/Final, hoisted
// StageM16 twiddles, zero-scalar-tail aligned radix-4 blocks, and pre-scaled
// inverse final stages (no separate unscramble/pack pass, zero spills).
// =============================================================================

inline SRFFT_NOINLINE void rfftNativeFwdStage0_R8Neon(const float* __restrict in,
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
        store4x4Strided(d, 8, vaddq_f32(e0, e2), vsubq_f32(e0, e2),
                            vaddq_f32(d0, t1), vnegq_f32(vaddq_f32(d2, t2)));
        store4x4Strided(d + 4, 8, e1, vnegq_f32(e3), vsubq_f32(d0, t1),
                            vsubq_f32(d2, t2));
    }
}

inline SRFFT_NOINLINE void rfftNativeFwdStage0_R16Neon(const float* __restrict in,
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
        store4x4Strided(d + 0, 16, vaddq_f32(s0, s1), vsubq_f32(s0, s1),
                            vaddq_f32(a0r, b0r), vaddq_f32(a0i, b0i));
        store4x4Strided(d + 4, 16, vaddq_f32(aNyq, t1),
                            vnegq_f32(vaddq_f32(cNyq, t2)), vsubq_f32(a1r, b1r),
                            vsubq_f32(b1i, a1i));
        store4x4Strided(d + 8, 16, d0, vnegq_f32(d1), vaddq_f32(a1r, b1r),
                            vaddq_f32(a1i, b1i));
        store4x4Strided(d + 12, 16, vsubq_f32(aNyq, t1),
                            vsubq_f32(cNyq, t2), vsubq_f32(a0r, b0r),
                            vsubq_f32(b0i, a0i));
    }
}

inline SRFFT_NOINLINE void rfftNativeFwdStageM8Neon(const float* __restrict src,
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
        load4x4Strided(sA, 8, a0, aN, a1r, a1i);
        load4x4Strided(sB, 8, b0, bN, b1r, b1i);
        load4x4Strided(sC, 8, c0, cN, c1r, c1i);
        load4x4Strided(sD, 8, d0, dN, d1r, d1i);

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

        store4x4Strided(d + 0, 32, vaddq_f32(ts0, ts1), vsubq_f32(ts0, ts1),
                            vaddq_f32(ea0r, eb0r), vaddq_f32(ea0i, eb0i));
        store4x4Strided(d + 16, 32, td0, vnegq_f32(td1),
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
        load4x4Strided(sA + 4, 8, a2r, a2i, a3r, a3i);
        load4x4Strided(sB + 4, 8, b2r, b2i, b3r, b3i);
        load4x4Strided(sC + 4, 8, c2r, c2i, c3r, c3i);
        load4x4Strided(sD + 4, 8, d2r, d2i, d3r, d3i);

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
            store4x4Strided(d + 12, 32, vsubq_f32(p1r, q1r),
                                vsubq_f32(q1i, p1i), m1_14, m1_15);
            store4x4Strided(d + 28, 32, vsubq_f32(p0r, q0r),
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
            store4x4Strided(d + 4, 32, k2_4, k2_5, vaddq_f32(p0r, q0r),
                                vaddq_f32(p0i, q0i));
            store4x4Strided(d + 20, 32, k2_20, k2_21, vaddq_f32(p1r, q1r),
                                vaddq_f32(p1i, q1i));
            store4x4Strided(d + 8, 32, k4_8, k4_9, vsubq_f32(p1r, q1r),
                                vsubq_f32(q1i, p1i));
            store4x4Strided(d + 24, 32, k4_24, k4_25, vsubq_f32(p0r, q0r),
                                vsubq_f32(q0i, p0i));
        }
    }
}

inline SRFFT_NOINLINE void rfftNativeFwdStageM16Neon(const float* __restrict src,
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
        o.val[0] = rev4(vsubq_f32(a1r, b1r));
        o.val[1] = rev4(vsubq_f32(b1i, a1i));
        vst2q_f32(pY + 2 * (m - k - 3), o);
        o.val[0] = rev4(vsubq_f32(a0r, b0r));
        o.val[1] = rev4(vsubq_f32(b0i, a0i));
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
            o.val[0] = rev4(vsubq_f32(a1r, b1r));
            o.val[1] = rev4(vsubq_f32(b1i, a1i));
            vst2q_f32(pY + 2 * (m - k - 3), o);
            o.val[0] = rev4(vsubq_f32(a0r, b0r));
            o.val[1] = rev4(vsubq_f32(b0i, a0i));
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

inline SRFFT_NOINLINE void rfftNativeInvStageM8Neon(const float* __restrict src,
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
        load4x4Strided(s + 0, 32, s0, s1, s2, s3);
        load4x4Strided(s + 16, 32, s16, s17, s18, s19);
        load4x4Strided(s + 12, 32, s12, s13, s14, s15);
        load4x4Strided(s + 28, 32, s28, s29, s30, s31);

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
        load4x4Strided(s + 8, 32, s8, s9, s10, s11);
        load4x4Strided(s + 24, 32, s24, s25, s26, s27);
        const float32x4_t aN = vmulq_f32(v2, vaddq_f32(s8, s24));
        const float32x4_t cN = vmulq_f32(v2, vsubq_f32(s25, s9));
        const float32x4_t dr = vsubq_f32(s8, s24), si = vaddq_f32(s9, s25);
        const float32x4_t bN = vmulq_f32(vs2, vsubq_f32(dr, si));
        const float32x4_t dN = vmulq_f32(vs2, vnegq_f32(vaddq_f32(dr, si)));

        store4x4Strided(dA, 8, a0, aN, a1r, a1i);
        store4x4Strided(dB, 8, b0, bN, b1r, b1i);
        store4x4Strided(dC, 8, c0, cN, c1r, c1i);
        store4x4Strided(dD, 8, d0, dN, d1r, d1i);

        float32x4_t s4, s5, s6, s7, s20, s21, s22, s23;
        load4x4Strided(s + 4, 32, s4, s5, s6, s7);
        load4x4Strided(s + 20, 32, s20, s21, s22, s23);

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
            store4x4Strided(dA + 4, 8, a2r, a2i, vaddq_f32(p0r, q0r),
                                vaddq_f32(p0i, q0i));
            const float32x4_t u1r = vaddq_f32(p1r, q1r),
                              u1i = vaddq_f32(p1i, q1i);
            store4x4Strided(
                dB + 4, 8, b2r, b2i,
                vfmsq_f32(vmulq_n_f32(u1r, w1r[3]), u1i, vdupq_n_f32(w1i[3])),
                vfmaq_f32(vmulq_n_f32(u1r, w1i[3]), u1i, vdupq_n_f32(w1r[3])));
            const float32x4_t u2r = vsubq_f32(p0r, q0r),
                              u2i = vsubq_f32(p0i, q0i);
            store4x4Strided(
                dC + 4, 8, c2r, c2i,
                vfmsq_f32(vmulq_n_f32(u2r, w2r[3]), u2i, vdupq_n_f32(w2i[3])),
                vfmaq_f32(vmulq_n_f32(u2r, w2i[3]), u2i, vdupq_n_f32(w2r[3])));
            const float32x4_t u3r = vsubq_f32(p1r, q1r),
                              u3i = vsubq_f32(p1i, q1i);
            store4x4Strided(
                dD + 4, 8, d2r, d2i,
                vfmsq_f32(vmulq_n_f32(u3r, w3r[3]), u3i, vdupq_n_f32(w3i[3])),
                vfmaq_f32(vmulq_n_f32(u3r, w3i[3]), u3i, vdupq_n_f32(w3r[3])));
        }
    }
}

inline SRFFT_NOINLINE void rfftNativeInvStageM16Neon(const float* __restrict src,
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
        const float32x4_t y2r = rev4(y2Raw.val[0]);
        const float32x4_t y2i = vnegq_f32(rev4(y2Raw.val[1]));
        const float32x4_t a0r = vaddq_f32(y0.val[0], y2r),
                          a0i = vaddq_f32(y0.val[1], y2i);
        const float32x4_t a1r = vsubq_f32(y0.val[0], y2r),
                          a1i = vsubq_f32(y0.val[1], y2i);

        const float32x4x2_t y1 = vld2q_f32(pY + 2 * (m + k));
        const float32x4x2_t y3Raw = vld2q_f32(pY + 2 * (m - k - 3));
        const float32x4_t y3r = rev4(y3Raw.val[0]);
        const float32x4_t y3i = vnegq_f32(rev4(y3Raw.val[1]));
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
            const float32x4_t y2r = rev4(y2Raw.val[0]);
            const float32x4_t y2i = vnegq_f32(rev4(y2Raw.val[1]));
            const float32x4_t a0r = vaddq_f32(y0.val[0], y2r),
                              a0i = vaddq_f32(y0.val[1], y2i);
            const float32x4_t a1r = vsubq_f32(y0.val[0], y2r),
                              a1i = vsubq_f32(y0.val[1], y2i);

            const float32x4x2_t y1 = vld2q_f32(pY + 2 * (m + k));
            const float32x4x2_t y3Raw = vld2q_f32(pY + 2 * (m - k - 3));
            const float32x4_t y3r = rev4(y3Raw.val[0]);
            const float32x4_t y3i = vnegq_f32(rev4(y3Raw.val[1]));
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

inline SRFFT_NOINLINE void rfftNativeInvFinalStage_R8Neon(const float* __restrict src,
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
        load4x4Strided(src + 8 * j, 8, x0, x4, x1r, x1i);
        load4x4Strided(src + 8 * j + 4, 8, x2r, x2i, x3r, x3i);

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

inline SRFFT_NOINLINE void rfftNativeInvFinalStage_R16Neon(const float* __restrict src,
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
        load4x4Strided(src + 16 * j + 0, 16, s0, s1, s2, s3);
        load4x4Strided(src + 16 * j + 4, 16, s4, s5, s6, s7);
        load4x4Strided(src + 16 * j + 8, 16, s8, s9, s10, s11);
        load4x4Strided(src + 16 * j + 12, 16, s12, s13, s14, s15);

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

// =============================================================================
// AArch64 NEON Native Real-Valued Stockham Radix-4/8/16 (double, 64 <= N <= 2048)
// 2-wide float64x2_t: 2x2 register-transpose Stage 0/Final, zero-scalar-tail
// overlapped radix-4 stages (handles m >= 8 in one kernel), and pre-scaled
// inverse final stages (compiler-proof zero-spill codegen on GCC & Clang).
// =============================================================================

inline SRFFT_NOINLINE void
rfftNativeFwdStage0_R8Double(const double* __restrict in,
                             double* __restrict dst, std::size_t nfft) noexcept
{
    const float64x2_t vc = vdupq_n_f64(invSqrt2<double>);
    const std::size_t q = nfft / 8;
    const double* __restrict p0 = in;
    const double* __restrict p1 = in + q;
    const double* __restrict p2 = in + 2 * q;
    const double* __restrict p3 = in + 3 * q;
    const double* __restrict p4 = in + 4 * q;
    const double* __restrict p5 = in + 5 * q;
    const double* __restrict p6 = in + 6 * q;
    const double* __restrict p7 = in + 7 * q;

    for (std::size_t j = 0; j < q; j += 2) {
        const float64x2_t x0 = vld1q_f64(p0 + j), x4 = vld1q_f64(p4 + j);
        const float64x2_t s0 = vaddq_f64(x0, x4), d0 = vsubq_f64(x0, x4);
        const float64x2_t x2 = vld1q_f64(p2 + j), x6 = vld1q_f64(p6 + j);
        const float64x2_t s2 = vaddq_f64(x2, x6), d2 = vsubq_f64(x2, x6);
        const float64x2_t x1 = vld1q_f64(p1 + j), x5 = vld1q_f64(p5 + j);
        const float64x2_t s1 = vaddq_f64(x1, x5), d1 = vsubq_f64(x1, x5);
        const float64x2_t x3 = vld1q_f64(p3 + j), x7 = vld1q_f64(p7 + j);
        const float64x2_t s3 = vaddq_f64(x3, x7), d3 = vsubq_f64(x3, x7);

        const float64x2_t e0 = vaddq_f64(s0, s2), e1 = vsubq_f64(s0, s2);
        const float64x2_t e2 = vaddq_f64(s1, s3), e3 = vsubq_f64(s1, s3);
        const float64x2_t t1 = vmulq_f64(vsubq_f64(d1, d3), vc);
        const float64x2_t t2 = vmulq_f64(vaddq_f64(d1, d3), vc);

        double* __restrict d = dst + 8 * j;
        store2x2Strided(d + 0, 8, vaddq_f64(e0, e2), vsubq_f64(e0, e2));
        store2x2Strided(d + 2, 8, vaddq_f64(d0, t1),
                        vnegq_f64(vaddq_f64(d2, t2)));
        store2x2Strided(d + 4, 8, e1, vnegq_f64(e3));
        store2x2Strided(d + 6, 8, vsubq_f64(d0, t1), vsubq_f64(d2, t2));
    }
}

inline SRFFT_NOINLINE void
rfftNativeFwdStage0_R16Double(const double* __restrict in,
                              double* __restrict dst, std::size_t nfft) noexcept
{
    const float64x2_t vc4 = vdupq_n_f64(invSqrt2<double>);
    const float64x2_t vc8 = vdupq_n_f64(cosPi8<double>);
    const float64x2_t vs8 = vdupq_n_f64(sinPi8<double>);
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += 2) {
        float64x2_t s0, d0, aNyq, cNyq, a0r, a0i, a1r, a1i;
        {
            const float64x2_t x0 = vld1q_f64(in + j);
            const float64x2_t x8 = vld1q_f64(in + 8 * q + j);
            const float64x2_t x4 = vld1q_f64(in + 4 * q + j);
            const float64x2_t x12 = vld1q_f64(in + 12 * q + j);
            const float64x2_t as0 = vaddq_f64(x0, x8), ar1 = vsubq_f64(x0, x8);
            const float64x2_t as1 = vaddq_f64(x4, x12),
                              ai1 = vsubq_f64(x12, x4);
            const float64x2_t aDc = vaddq_f64(as0, as1);
            aNyq = vsubq_f64(as0, as1);

            const float64x2_t x2 = vld1q_f64(in + 2 * q + j);
            const float64x2_t x10 = vld1q_f64(in + 10 * q + j);
            const float64x2_t x6 = vld1q_f64(in + 6 * q + j);
            const float64x2_t x14 = vld1q_f64(in + 14 * q + j);
            const float64x2_t cs0 = vaddq_f64(x2, x10),
                              cr1 = vsubq_f64(x2, x10);
            const float64x2_t cs1 = vaddq_f64(x6, x14),
                              ci1 = vsubq_f64(x14, x6);
            const float64x2_t cDc = vaddq_f64(cs0, cs1);
            cNyq = vsubq_f64(cs0, cs1);

            s0 = vaddq_f64(aDc, cDc);
            d0 = vsubq_f64(aDc, cDc);
            const float64x2_t z2r = vmulq_f64(vaddq_f64(cr1, ci1), vc4);
            const float64x2_t z2i = vmulq_f64(vsubq_f64(ci1, cr1), vc4);
            a0r = vaddq_f64(ar1, z2r);
            a0i = vaddq_f64(ai1, z2i);
            a1r = vsubq_f64(ar1, z2r);
            a1i = vsubq_f64(ai1, z2i);
        }

        const float64x2_t x1 = vld1q_f64(in + q + j);
        const float64x2_t x9 = vld1q_f64(in + 9 * q + j);
        const float64x2_t x5 = vld1q_f64(in + 5 * q + j);
        const float64x2_t x13 = vld1q_f64(in + 13 * q + j);
        const float64x2_t bs0 = vaddq_f64(x1, x9), br1 = vsubq_f64(x1, x9);
        const float64x2_t bs1 = vaddq_f64(x5, x13), bi1 = vsubq_f64(x13, x5);
        const float64x2_t bDc = vaddq_f64(bs0, bs1), bNyq = vsubq_f64(bs0, bs1);

        const float64x2_t x3 = vld1q_f64(in + 3 * q + j);
        const float64x2_t x11 = vld1q_f64(in + 11 * q + j);
        const float64x2_t x7 = vld1q_f64(in + 7 * q + j);
        const float64x2_t x15 = vld1q_f64(in + 15 * q + j);
        const float64x2_t ds0 = vaddq_f64(x3, x11), dr1 = vsubq_f64(x3, x11);
        const float64x2_t ds1 = vaddq_f64(x7, x15), di1 = vsubq_f64(x15, x7);
        const float64x2_t dDc = vaddq_f64(ds0, ds1), dNyq = vsubq_f64(ds0, ds1);

        const float64x2_t s1 = vaddq_f64(bDc, dDc), d1 = vsubq_f64(bDc, dDc);
        const float64x2_t t1 = vmulq_f64(vsubq_f64(bNyq, dNyq), vc4);
        const float64x2_t t2 = vmulq_f64(vaddq_f64(bNyq, dNyq), vc4);

        const float64x2_t z1r = vfmaq_f64(vmulq_f64(br1, vc8), bi1, vs8);
        const float64x2_t z1i = vfmsq_f64(vmulq_f64(bi1, vc8), br1, vs8);
        const float64x2_t z3r = vfmaq_f64(vmulq_f64(dr1, vs8), di1, vc8);
        const float64x2_t z3i = vfmsq_f64(vmulq_f64(di1, vs8), dr1, vc8);
        const float64x2_t b0r = vaddq_f64(z1r, z3r), b0i = vaddq_f64(z1i, z3i);
        const float64x2_t b1r = vsubq_f64(z1i, z3i), b1i = vsubq_f64(z3r, z1r);

        double* __restrict d = dst + 16 * j;
        store2x2Strided(d + 0, 16, vaddq_f64(s0, s1), vsubq_f64(s0, s1));
        store2x2Strided(d + 2, 16, vaddq_f64(a0r, b0r), vaddq_f64(a0i, b0i));
        store2x2Strided(d + 4, 16, vaddq_f64(aNyq, t1),
                        vnegq_f64(vaddq_f64(cNyq, t2)));
        store2x2Strided(d + 6, 16, vsubq_f64(a1r, b1r), vsubq_f64(b1i, a1i));
        store2x2Strided(d + 8, 16, d0, vnegq_f64(d1));
        store2x2Strided(d + 10, 16, vaddq_f64(a1r, b1r), vaddq_f64(a1i, b1i));
        store2x2Strided(d + 12, 16, vsubq_f64(aNyq, t1), vsubq_f64(cNyq, t2));
        store2x2Strided(d + 14, 16, vsubq_f64(a0r, b0r), vsubq_f64(b0i, a0i));
    }
}

template <bool FinalOut>
SRFFT_NOINLINE void
rfftNativeFwdStageRadix4Double(const double* __restrict src,
                               double* __restrict dst,
                               const double* __restrict tw, std::size_t nfft,
                               std::size_t m) noexcept
{
    constexpr double c = invSqrt2<double>;
    const std::size_t halfM = m / 2;
    const std::size_t q = FinalOut ? 1 : (nfft / (4 * m));
    const std::size_t inStep = q * m;
    const std::size_t outStep = 4 * m;
    const double* __restrict w1r = tw;
    const double* __restrict w1i = tw + halfM;
    const double* __restrict w2r = tw + 2 * halfM;
    const double* __restrict w2i = tw + 3 * halfM;
    const double* __restrict w3r = tw + 4 * halfM;
    const double* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; ++j) {
        const double* __restrict pA = src + j * m;
        const double* __restrict pB = pA + inStep;
        const double* __restrict pC = pA + 2 * inStep;
        const double* __restrict pD = pA + 3 * inStep;
        double* __restrict pY = dst + j * outStep;

        {
            const double s0 = pA[0] + pC[0], d0 = pA[0] - pC[0];
            const double s1 = pB[0] + pD[0], d1 = pB[0] - pD[0];
            if constexpr (FinalOut) {
                pY[0] = s0 + s1;
                pY[1] = 0.0;
                pY[4 * m] = s0 - s1;
                pY[4 * m + 1] = 0.0;
            } else {
                pY[0] = s0 + s1;
                pY[1] = s0 - s1;
            }
            pY[2 * m] = d0;
            pY[2 * m + 1] = -d1;
        }
        {
            const double a = pA[1], b = pB[1], cv = pC[1], dv = pD[1];
            const double t1 = (b - dv) * c, t2 = (b + dv) * c;
            pY[2 * halfM] = a + t1;
            pY[2 * halfM + 1] = -(cv + t2);
            pY[2 * (m + halfM)] = a - t1;
            pY[2 * (m + halfM) + 1] = cv - t2;
        }

        auto doNeon2 = [&](std::size_t k) noexcept {
            const float64x2x2_t z0 = vld2q_f64(pA + 2 * k);
            const float64x2x2_t xc = vld2q_f64(pC + 2 * k);
            const float64x2_t t2r = vld1q_f64(w2r + k),
                              t2i = vld1q_f64(w2i + k);
            const float64x2_t z2r =
                vfmsq_f64(vmulq_f64(xc.val[0], t2r), xc.val[1], t2i);
            const float64x2_t z2i =
                vfmaq_f64(vmulq_f64(xc.val[0], t2i), xc.val[1], t2r);
            const float64x2_t a0r = vaddq_f64(z0.val[0], z2r),
                              a0i = vaddq_f64(z0.val[1], z2i);
            const float64x2_t a1r = vsubq_f64(z0.val[0], z2r),
                              a1i = vsubq_f64(z0.val[1], z2i);

            const float64x2x2_t xb = vld2q_f64(pB + 2 * k);
            const float64x2_t t1r = vld1q_f64(w1r + k),
                              t1i = vld1q_f64(w1i + k);
            const float64x2_t z1r =
                vfmsq_f64(vmulq_f64(xb.val[0], t1r), xb.val[1], t1i);
            const float64x2_t z1i =
                vfmaq_f64(vmulq_f64(xb.val[0], t1i), xb.val[1], t1r);
            const float64x2x2_t xd = vld2q_f64(pD + 2 * k);
            const float64x2_t t3r = vld1q_f64(w3r + k),
                              t3i = vld1q_f64(w3i + k);
            const float64x2_t z3r =
                vfmsq_f64(vmulq_f64(xd.val[0], t3r), xd.val[1], t3i);
            const float64x2_t z3i =
                vfmaq_f64(vmulq_f64(xd.val[0], t3i), xd.val[1], t3r);
            const float64x2_t b0r = vaddq_f64(z1r, z3r),
                              b0i = vaddq_f64(z1i, z3i);
            const float64x2_t b1r = vsubq_f64(z1i, z3i),
                              b1i = vsubq_f64(z3r, z1r);

            float64x2x2_t o;
            o.val[0] = vaddq_f64(a0r, b0r);
            o.val[1] = vaddq_f64(a0i, b0i);
            vst2q_f64(pY + 2 * k, o);
            o.val[0] = vaddq_f64(a1r, b1r);
            o.val[1] = vaddq_f64(a1i, b1i);
            vst2q_f64(pY + 2 * (m + k), o);
            o.val[0] = rev2(vsubq_f64(a1r, b1r));
            o.val[1] = rev2(vsubq_f64(b1i, a1i));
            vst2q_f64(pY + 2 * (m - k - 1), o);
            o.val[0] = rev2(vsubq_f64(a0r, b0r));
            o.val[1] = rev2(vsubq_f64(b0i, a0i));
            vst2q_f64(pY + 2 * (2 * m - k - 1), o);
        };

        // halfM >= 4 (m >= 8): k = 1 covers {1, 2}, even k = 2..halfM-2 covers rest
        doNeon2(1);
        for (std::size_t k = 2; k < halfM; k += 2) {
            doNeon2(k);
        }
    }
}

inline SRFFT_NOINLINE void
rfftNativeFwdStageM8Double(const double* __restrict src,
                           double* __restrict dst, const double* __restrict tw,
                           std::size_t nfft) noexcept
{
    const float64x2_t vc = vdupq_n_f64(invSqrt2<double>);
    const std::size_t q = nfft / 32;
    const std::size_t inStep = q * 8;
    const double* __restrict w1r = tw;
    const double* __restrict w1i = tw + 4;
    const double* __restrict w2r = tw + 8;
    const double* __restrict w2i = tw + 12;
    const double* __restrict w3r = tw + 16;
    const double* __restrict w3i = tw + 20;

    for (std::size_t j = 0; j < q; j += 2) {
        const double* __restrict sA = src + j * 8;
        const double* __restrict sB = sA + inStep;
        const double* __restrict sC = sA + 2 * inStep;
        const double* __restrict sD = sA + 3 * inStep;
        double* __restrict d = dst + 32 * j;

        {
            float64x2_t a0, aN, b0, bN, c0, cN, d0, dN;
            load2x2Strided(sA, 8, a0, aN);
            load2x2Strided(sB, 8, b0, bN);
            load2x2Strided(sC, 8, c0, cN);
            load2x2Strided(sD, 8, d0, dN);
            const float64x2_t ts0 = vaddq_f64(a0, c0), td0 = vsubq_f64(a0, c0);
            const float64x2_t ts1 = vaddq_f64(b0, d0), td1 = vsubq_f64(b0, d0);
            const float64x2_t t1 = vmulq_f64(vsubq_f64(bN, dN), vc);
            const float64x2_t t2 = vmulq_f64(vaddq_f64(bN, dN), vc);
            store2x2Strided(d + 0, 32, vaddq_f64(ts0, ts1),
                            vsubq_f64(ts0, ts1));
            store2x2Strided(d + 16, 32, td0, vnegq_f64(td1));
            store2x2Strided(d + 8, 32, vaddq_f64(aN, t1),
                            vnegq_f64(vaddq_f64(cN, t2)));
            store2x2Strided(d + 24, 32, vsubq_f64(aN, t1), vsubq_f64(cN, t2));
        }

        auto doBin = [&](std::size_t k) noexcept {
            float64x2_t ar, ai, br, bi, cr, ci, dr, di;
            load2x2Strided(sA + 2 * k, 8, ar, ai);
            load2x2Strided(sB + 2 * k, 8, br, bi);
            load2x2Strided(sC + 2 * k, 8, cr, ci);
            load2x2Strided(sD + 2 * k, 8, dr, di);
            const float64x2_t z1r =
                vfmsq_n_f64(vmulq_n_f64(br, w1r[k]), bi, w1i[k]);
            const float64x2_t z1i =
                vfmaq_n_f64(vmulq_n_f64(br, w1i[k]), bi, w1r[k]);
            const float64x2_t z2r =
                vfmsq_n_f64(vmulq_n_f64(cr, w2r[k]), ci, w2i[k]);
            const float64x2_t z2i =
                vfmaq_n_f64(vmulq_n_f64(cr, w2i[k]), ci, w2r[k]);
            const float64x2_t z3r =
                vfmsq_n_f64(vmulq_n_f64(dr, w3r[k]), di, w3i[k]);
            const float64x2_t z3i =
                vfmaq_n_f64(vmulq_n_f64(dr, w3i[k]), di, w3r[k]);
            const float64x2_t ea0r = vaddq_f64(ar, z2r),
                              ea0i = vaddq_f64(ai, z2i);
            const float64x2_t ea1r = vsubq_f64(ar, z2r),
                              ea1i = vsubq_f64(ai, z2i);
            const float64x2_t eb0r = vaddq_f64(z1r, z3r),
                              eb0i = vaddq_f64(z1i, z3i);
            const float64x2_t eb1r = vsubq_f64(z1i, z3i),
                              eb1i = vsubq_f64(z3r, z1r);
            store2x2Strided(d + 2 * k, 32, vaddq_f64(ea0r, eb0r),
                            vaddq_f64(ea0i, eb0i));
            store2x2Strided(d + 2 * (8 + k), 32, vaddq_f64(ea1r, eb1r),
                            vaddq_f64(ea1i, eb1i));
            store2x2Strided(d + 2 * (8 - k), 32, vsubq_f64(ea1r, eb1r),
                            vsubq_f64(eb1i, ea1i));
            store2x2Strided(d + 2 * (16 - k), 32, vsubq_f64(ea0r, eb0r),
                            vsubq_f64(eb0i, ea0i));
        };
        doBin(1);
        doBin(2);
        doBin(3);
    }
}

inline void rfftNativeFwdDouble(const double* __restrict in,
                                double* __restrict out,
                                double* __restrict scratch,
                                const double* __restrict tw,
                                std::size_t nfft) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : 16;
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    double* curDst = (numStages & 1u) ? out : scratch;
    double* nextDst = (numStages & 1u) ? scratch : out;

    if (r0 == 16) {
        rfftNativeFwdStage0_R16Double(in, curDst, nfft);
    } else {
        rfftNativeFwdStage0_R8Double(in, curDst, nfft);
    }

    double* curSrc = curDst;
    curDst = nextDst;

    for (std::size_t m = r0; m < nfft; m *= 4) {
        const double* stageTw = tw + (m - r0);
        if (4 * m == nfft) {
            rfftNativeFwdStageRadix4Double<true>(curSrc, out, stageTw, nfft, m);
        } else {
            if (m == 8) {
                rfftNativeFwdStageM8Double(curSrc, curDst, stageTw, nfft);
            } else {
                rfftNativeFwdStageRadix4Double<false>(curSrc, curDst, stageTw,
                                                      nfft, m);
            }
            double* tmp = curSrc;
            curSrc = curDst;
            curDst = tmp;
        }
    }
}

template <bool FirstIn>
SRFFT_NOINLINE void
rfftNativeInvStageRadix4Double(const double* __restrict src,
                               double* __restrict dst,
                               const double* __restrict tw, std::size_t nfft,
                               std::size_t m) noexcept
{
    constexpr double s2 = sqrt2<double>;
    const std::size_t halfM = m / 2;
    const std::size_t q = FirstIn ? 1 : (nfft / (4 * m));
    const std::size_t inStep = 4 * m;
    const std::size_t outStep = q * m;
    const double* __restrict w1r = tw;
    const double* __restrict w1i = tw + halfM;
    const double* __restrict w2r = tw + 2 * halfM;
    const double* __restrict w2i = tw + 3 * halfM;
    const double* __restrict w3r = tw + 4 * halfM;
    const double* __restrict w3i = tw + 5 * halfM;

    for (std::size_t j = 0; j < q; ++j) {
        const double* __restrict pY = src + j * inStep;
        double* __restrict pA = dst + j * m;
        double* __restrict pB = pA + outStep;
        double* __restrict pC = pA + 2 * outStep;
        double* __restrict pD = pA + 3 * outStep;

        {
            const double y0 = pY[0];
            const double y2 = FirstIn ? pY[4 * m] : pY[1];
            const double s0 = y0 + y2, d0 = y0 - y2;
            const double t1r = 2.0 * pY[2 * m], t1i = 2.0 * pY[2 * m + 1];
            pA[0] = s0 + t1r;
            pC[0] = s0 - t1r;
            pB[0] = d0 - t1i;
            pD[0] = d0 + t1i;
        }
        {
            const double ur = pY[2 * halfM], ui = pY[2 * halfM + 1];
            const double vr = pY[2 * (m + halfM)],
                         vi = pY[2 * (m + halfM) + 1];
            pA[1] = 2.0 * (ur + vr);
            pC[1] = 2.0 * (vi - ui);
            const double dr = ur - vr, si = ui + vi;
            pB[1] = s2 * (dr - si);
            pD[1] = s2 * (-dr - si);
        }

        auto doNeon2 = [&](std::size_t k) noexcept {
            const float64x2x2_t y0 = vld2q_f64(pY + 2 * k);
            const float64x2x2_t y2Raw = vld2q_f64(pY + 2 * (2 * m - k - 1));
            const float64x2_t y2r = rev2(y2Raw.val[0]);
            const float64x2_t y2i = vnegq_f64(rev2(y2Raw.val[1]));
            const float64x2_t a0r = vaddq_f64(y0.val[0], y2r),
                              a0i = vaddq_f64(y0.val[1], y2i);
            const float64x2_t a1r = vsubq_f64(y0.val[0], y2r),
                              a1i = vsubq_f64(y0.val[1], y2i);

            const float64x2x2_t y1 = vld2q_f64(pY + 2 * (m + k));
            const float64x2x2_t y3Raw = vld2q_f64(pY + 2 * (m - k - 1));
            const float64x2_t y3r = rev2(y3Raw.val[0]);
            const float64x2_t y3i = vnegq_f64(rev2(y3Raw.val[1]));
            const float64x2_t b0r = vaddq_f64(y1.val[0], y3r),
                              b0i = vaddq_f64(y1.val[1], y3i);
            const float64x2_t b1r = vsubq_f64(y3i, y1.val[1]),
                              b1i = vsubq_f64(y1.val[0], y3r);

            float64x2x2_t o;
            o.val[0] = vaddq_f64(a0r, b0r);
            o.val[1] = vaddq_f64(a0i, b0i);
            vst2q_f64(pA + 2 * k, o);
            const float64x2_t u1r = vaddq_f64(a1r, b1r),
                              u1i = vaddq_f64(a1i, b1i);
            const float64x2_t t1r = vld1q_f64(w1r + k),
                              t1i = vld1q_f64(w1i + k);
            o.val[0] = vfmsq_f64(vmulq_f64(u1r, t1r), u1i, t1i);
            o.val[1] = vfmaq_f64(vmulq_f64(u1r, t1i), u1i, t1r);
            vst2q_f64(pB + 2 * k, o);
            const float64x2_t u2r = vsubq_f64(a0r, b0r),
                              u2i = vsubq_f64(a0i, b0i);
            const float64x2_t t2r = vld1q_f64(w2r + k),
                              t2i = vld1q_f64(w2i + k);
            o.val[0] = vfmsq_f64(vmulq_f64(u2r, t2r), u2i, t2i);
            o.val[1] = vfmaq_f64(vmulq_f64(u2r, t2i), u2i, t2r);
            vst2q_f64(pC + 2 * k, o);
            const float64x2_t u3r = vsubq_f64(a1r, b1r),
                              u3i = vsubq_f64(a1i, b1i);
            const float64x2_t t3r = vld1q_f64(w3r + k),
                              t3i = vld1q_f64(w3i + k);
            o.val[0] = vfmsq_f64(vmulq_f64(u3r, t3r), u3i, t3i);
            o.val[1] = vfmaq_f64(vmulq_f64(u3r, t3i), u3i, t3r);
            vst2q_f64(pD + 2 * k, o);
        };

        doNeon2(1);
        for (std::size_t k = 2; k < halfM; k += 2) {
            doNeon2(k);
        }
    }
}

inline SRFFT_NOINLINE void
rfftNativeInvFinalStage_R8Double(const double* __restrict src,
                                 double* __restrict out, std::size_t nfft,
                                 double scale) noexcept
{
    const float64x2_t vS = vdupq_n_f64(scale);
    const float64x2_t v2S = vdupq_n_f64(2.0 * scale);
    const float64x2_t vs2S = vdupq_n_f64(sqrt2<double> * scale);
    const std::size_t q = nfft / 8;

    for (std::size_t j = 0; j < q; j += 2) {
        float64x2_t x0, x4, x1r, x1i, x2r, x2i, x3r, x3i;
        load2x2Strided(src + 8 * j + 0, 8, x0, x4);
        load2x2Strided(src + 8 * j + 2, 8, x1r, x1i);
        load2x2Strided(src + 8 * j + 4, 8, x2r, x2i);
        load2x2Strided(src + 8 * j + 6, 8, x3r, x3i);

        const float64x2_t s0 = vmulq_f64(vaddq_f64(x0, x4), vS);
        const float64x2_t d0 = vmulq_f64(vsubq_f64(x0, x4), vS);
        const float64x2_t r2 = vmulq_f64(x2r, v2S), i2 = vmulq_f64(x2i, v2S);
        const float64x2_t e0 = vaddq_f64(s0, r2), e2 = vsubq_f64(s0, r2);
        const float64x2_t e1 = vsubq_f64(d0, i2), e3 = vaddq_f64(d0, i2);

        const float64x2_t o0 = vmulq_f64(vaddq_f64(x1r, x3r), v2S);
        const float64x2_t o2 = vmulq_f64(vsubq_f64(x3i, x1i), v2S);
        const float64x2_t dr = vsubq_f64(x1r, x3r), si = vaddq_f64(x1i, x3i);
        const float64x2_t o1 = vmulq_f64(vsubq_f64(dr, si), vs2S);
        const float64x2_t o3 = vmulq_f64(vnegq_f64(vaddq_f64(dr, si)), vs2S);

        vst1q_f64(out + j, vaddq_f64(e0, o0));
        vst1q_f64(out + 4 * q + j, vsubq_f64(e0, o0));
        vst1q_f64(out + q + j, vaddq_f64(e1, o1));
        vst1q_f64(out + 5 * q + j, vsubq_f64(e1, o1));
        vst1q_f64(out + 2 * q + j, vaddq_f64(e2, o2));
        vst1q_f64(out + 6 * q + j, vsubq_f64(e2, o2));
        vst1q_f64(out + 3 * q + j, vaddq_f64(e3, o3));
        vst1q_f64(out + 7 * q + j, vsubq_f64(e3, o3));
    }
}

inline SRFFT_NOINLINE void
rfftNativeInvFinalStage_R16Double(const double* __restrict src,
                                  double* __restrict out, std::size_t nfft,
                                  double scale) noexcept
{
    const float64x2_t vS = vdupq_n_f64(scale);
    const float64x2_t v2S = vdupq_n_f64(2.0 * scale);
    const float64x2_t vs2S = vdupq_n_f64(sqrt2<double> * scale);
    const float64x2_t vc8_2S = vdupq_n_f64(2.0 * cosPi8<double> * scale);
    const float64x2_t vs8_2S = vdupq_n_f64(2.0 * sinPi8<double> * scale);
    const std::size_t q = nfft / 16;

    for (std::size_t j = 0; j < q; j += 2) {
        float64x2_t s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13,
            s14, s15;
        load2x2Strided(src + 16 * j + 0, 16, s0, s1);
        load2x2Strided(src + 16 * j + 2, 16, s2, s3);
        load2x2Strided(src + 16 * j + 4, 16, s4, s5);
        load2x2Strided(src + 16 * j + 6, 16, s6, s7);
        load2x2Strided(src + 16 * j + 8, 16, s8, s9);
        load2x2Strided(src + 16 * j + 10, 16, s10, s11);
        load2x2Strided(src + 16 * j + 12, 16, s12, s13);
        load2x2Strided(src + 16 * j + 14, 16, s14, s15);

        {
            const float64x2_t ts0 = vmulq_f64(vaddq_f64(s0, s1), vS);
            const float64x2_t r0 = vmulq_f64(s8, v2S);
            const float64x2_t aDc = vaddq_f64(ts0, r0),
                              cDc = vsubq_f64(ts0, r0);
            const float64x2_t aNyq = vmulq_f64(vaddq_f64(s4, s12), v2S);
            const float64x2_t cNyq = vmulq_f64(vsubq_f64(s13, s5), v2S);
            const float64x2_t a0r = vaddq_f64(s2, s14),
                              a0i = vsubq_f64(s3, s15);
            const float64x2_t b0r = vaddq_f64(s10, s6),
                              b0i = vsubq_f64(s11, s7);
            const float64x2_t rA = vmulq_f64(vaddq_f64(a0r, b0r), v2S);
            const float64x2_t iA = vmulq_f64(vaddq_f64(a0i, b0i), v2S);
            const float64x2_t sA = vaddq_f64(aDc, aNyq),
                              dA = vsubq_f64(aDc, aNyq);
            vst1q_f64(out + j, vaddq_f64(sA, rA));
            vst1q_f64(out + 8 * q + j, vsubq_f64(sA, rA));
            vst1q_f64(out + 4 * q + j, vsubq_f64(dA, iA));
            vst1q_f64(out + 12 * q + j, vaddq_f64(dA, iA));

            const float64x2_t u2r = vsubq_f64(a0r, b0r),
                              u2i = vsubq_f64(a0i, b0i);
            const float64x2_t rC = vmulq_f64(vsubq_f64(u2r, u2i), vs2S);
            const float64x2_t iC = vmulq_f64(vaddq_f64(u2r, u2i), vs2S);
            const float64x2_t sC = vaddq_f64(cDc, cNyq),
                              dC = vsubq_f64(cDc, cNyq);
            vst1q_f64(out + 2 * q + j, vaddq_f64(sC, rC));
            vst1q_f64(out + 10 * q + j, vsubq_f64(sC, rC));
            vst1q_f64(out + 6 * q + j, vsubq_f64(dC, iC));
            vst1q_f64(out + 14 * q + j, vaddq_f64(dC, iC));
        }
        {
            const float64x2_t td0 = vmulq_f64(vsubq_f64(s0, s1), vS);
            const float64x2_t i0 = vmulq_f64(s9, v2S);
            const float64x2_t bDc = vsubq_f64(td0, i0),
                              dDc = vaddq_f64(td0, i0);
            const float64x2_t dr = vsubq_f64(s4, s12), si = vaddq_f64(s5, s13);
            const float64x2_t bNyq = vmulq_f64(vsubq_f64(dr, si), vs2S);
            const float64x2_t dNyq =
                vmulq_f64(vnegq_f64(vaddq_f64(dr, si)), vs2S);
            const float64x2_t a1r = vsubq_f64(s2, s14),
                              a1i = vaddq_f64(s3, s15);
            const float64x2_t b1r = vnegq_f64(vaddq_f64(s11, s7)),
                              b1i = vsubq_f64(s10, s6);

            const float64x2_t u1r = vaddq_f64(a1r, b1r),
                              u1i = vaddq_f64(a1i, b1i);
            const float64x2_t rB =
                vfmsq_f64(vmulq_f64(u1r, vc8_2S), u1i, vs8_2S);
            const float64x2_t iB =
                vfmaq_f64(vmulq_f64(u1r, vs8_2S), u1i, vc8_2S);
            const float64x2_t sB = vaddq_f64(bDc, bNyq),
                              dB = vsubq_f64(bDc, bNyq);
            vst1q_f64(out + q + j, vaddq_f64(sB, rB));
            vst1q_f64(out + 9 * q + j, vsubq_f64(sB, rB));
            vst1q_f64(out + 5 * q + j, vsubq_f64(dB, iB));
            vst1q_f64(out + 13 * q + j, vaddq_f64(dB, iB));

            const float64x2_t u3r = vsubq_f64(a1r, b1r),
                              u3i = vsubq_f64(a1i, b1i);
            const float64x2_t rD =
                vfmsq_f64(vmulq_f64(u3r, vs8_2S), u3i, vc8_2S);
            const float64x2_t iD =
                vfmaq_f64(vmulq_f64(u3r, vc8_2S), u3i, vs8_2S);
            const float64x2_t sD = vaddq_f64(dDc, dNyq),
                              dD = vsubq_f64(dDc, dNyq);
            vst1q_f64(out + 3 * q + j, vaddq_f64(sD, rD));
            vst1q_f64(out + 11 * q + j, vsubq_f64(sD, rD));
            vst1q_f64(out + 7 * q + j, vsubq_f64(dD, iD));
            vst1q_f64(out + 15 * q + j, vaddq_f64(dD, iD));
        }
    }
}

inline SRFFT_NOINLINE void
rfftNativeInvStageM8Double(const double* __restrict src,
                           double* __restrict dst, const double* __restrict tw,
                           std::size_t nfft) noexcept
{
    const float64x2_t vs2 = vdupq_n_f64(sqrt2<double>);
    const float64x2_t v2 = vdupq_n_f64(2.0);
    const std::size_t q = nfft / 32;
    const std::size_t outStep = q * 8;
    const double* __restrict w1r = tw;
    const double* __restrict w1i = tw + 4;
    const double* __restrict w2r = tw + 8;
    const double* __restrict w2i = tw + 12;
    const double* __restrict w3r = tw + 16;
    const double* __restrict w3i = tw + 20;

    for (std::size_t j = 0; j < q; j += 2) {
        const double* __restrict s = src + 32 * j;
        double* __restrict dA = dst + j * 8;
        double* __restrict dB = dA + outStep;
        double* __restrict dC = dA + 2 * outStep;
        double* __restrict dD = dA + 3 * outStep;

        {
            float64x2_t s0, s1, s16, s17, s8, s9, s24, s25;
            load2x2Strided(s + 0, 32, s0, s1);
            load2x2Strided(s + 16, 32, s16, s17);
            load2x2Strided(s + 8, 32, s8, s9);
            load2x2Strided(s + 24, 32, s24, s25);
            const float64x2_t ts0 = vaddq_f64(s0, s1), td0 = vsubq_f64(s0, s1);
            const float64x2_t t1r = vmulq_f64(v2, s16),
                              t1i = vmulq_f64(v2, s17);
            const float64x2_t aN = vmulq_f64(v2, vaddq_f64(s8, s24));
            const float64x2_t cN = vmulq_f64(v2, vsubq_f64(s25, s9));
            const float64x2_t dr = vsubq_f64(s8, s24), si = vaddq_f64(s9, s25);
            const float64x2_t bN = vmulq_f64(vs2, vsubq_f64(dr, si));
            const float64x2_t dN = vmulq_f64(vs2, vnegq_f64(vaddq_f64(dr, si)));
            store2x2Strided(dA, 8, vaddq_f64(ts0, t1r), aN);
            store2x2Strided(dB, 8, vsubq_f64(td0, t1i), bN);
            store2x2Strided(dC, 8, vsubq_f64(ts0, t1r), cN);
            store2x2Strided(dD, 8, vaddq_f64(td0, t1i), dN);
        }

        auto doBin = [&](std::size_t k) noexcept {
            float64x2_t y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            load2x2Strided(s + 2 * k, 32, y0r, y0i);
            load2x2Strided(s + 2 * (16 - k), 32, y2r, y2i);
            load2x2Strided(s + 2 * (8 + k), 32, y1r, y1i);
            load2x2Strided(s + 2 * (8 - k), 32, y3r, y3i);
            const float64x2_t p0r = vaddq_f64(y0r, y2r),
                              p0i = vsubq_f64(y0i, y2i);
            const float64x2_t p1r = vsubq_f64(y0r, y2r),
                              p1i = vaddq_f64(y0i, y2i);
            const float64x2_t q0r = vaddq_f64(y1r, y3r),
                              q0i = vsubq_f64(y1i, y3i);
            const float64x2_t q1r = vnegq_f64(vaddq_f64(y1i, y3i)),
                              q1i = vsubq_f64(y1r, y3r);
            store2x2Strided(dA + 2 * k, 8, vaddq_f64(p0r, q0r),
                            vaddq_f64(p0i, q0i));
            const float64x2_t u1r = vaddq_f64(p1r, q1r),
                              u1i = vaddq_f64(p1i, q1i);
            store2x2Strided(dB + 2 * k, 8,
                            vfmsq_n_f64(vmulq_n_f64(u1r, w1r[k]), u1i, w1i[k]),
                            vfmaq_n_f64(vmulq_n_f64(u1r, w1i[k]), u1i, w1r[k]));
            const float64x2_t u2r = vsubq_f64(p0r, q0r),
                              u2i = vsubq_f64(p0i, q0i);
            store2x2Strided(dC + 2 * k, 8,
                            vfmsq_n_f64(vmulq_n_f64(u2r, w2r[k]), u2i, w2i[k]),
                            vfmaq_n_f64(vmulq_n_f64(u2r, w2i[k]), u2i, w2r[k]));
            const float64x2_t u3r = vsubq_f64(p1r, q1r),
                              u3i = vsubq_f64(p1i, q1i);
            store2x2Strided(dD + 2 * k, 8,
                            vfmsq_n_f64(vmulq_n_f64(u3r, w3r[k]), u3i, w3i[k]),
                            vfmaq_n_f64(vmulq_n_f64(u3r, w3i[k]), u3i, w3r[k]));
        };
        doBin(1);
        doBin(2);
        doBin(3);
    }
}

inline void rfftNativeInvDouble(const double* __restrict in,
                                double* __restrict out,
                                double* __restrict scratch,
                                const double* __restrict tw, std::size_t nfft,
                                double scale) noexcept
{
    const unsigned e = log2Pow2(nfft);
    const std::size_t r0 = (e & 1u) ? 8 : 16;
    const unsigned numStages = 1u + (e - log2Pow2(r0)) / 2u;

    double* curDst = (numStages & 1u) ? out : scratch;
    double* nextDst = (numStages & 1u) ? scratch : out;

    std::size_t m = nfft / 4;
    rfftNativeInvStageRadix4Double<true>(in, curDst, tw + (m - r0), nfft, m);

    double* curSrc = curDst;
    curDst = nextDst;

    while (m > r0) {
        m /= 4;
        if (m == 8) {
            rfftNativeInvStageM8Double(curSrc, curDst, tw + (m - r0), nfft);
        } else {
            rfftNativeInvStageRadix4Double<false>(curSrc, curDst, tw + (m - r0),
                                                  nfft, m);
        }
        double* tmp = curSrc;
        curSrc = curDst;
        curDst = tmp;
    }

    if (r0 == 16) {
        rfftNativeInvFinalStage_R16Double(curSrc, out, nfft, scale);
    } else {
        rfftNativeInvFinalStage_R8Double(curSrc, out, nfft, scale);
    }
}

} // namespace neon
} // namespace internal
} // namespace splitradixfft

#endif // SRFFT_USE_AARCH64_NEON

#include "splitradixfft.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

volatile double g_sink = 0.0;

template <typename Fn>
double measureUs(Fn&& fn, std::size_t minIters = 5, double targetMs = 150.0)
{
    using Clock = std::chrono::steady_clock;

    // Warmup
    fn();

    // Calibrate iteration count for a single timed batch (~30ms)
    auto t0 = Clock::now();
    fn();
    auto t1 = Clock::now();
    double singleUs =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (singleUs < 0.05) {
        singleUs = 0.05;
    }

    const double batchTargetUs = (targetMs * 1000.0) / 5.0;
    std::size_t batchIters =
        static_cast<std::size_t>(batchTargetUs / singleUs);
    if (batchIters < 1) {
        batchIters = 1;
    }
    if (batchIters * 5 < minIters) {
        batchIters = (minIters + 4) / 5;
    }

    double samples[5];
    for (int b = 0; b < 5; ++b) {
        auto s0 = Clock::now();
        for (std::size_t it = 0; it < batchIters; ++it) {
            fn();
        }
        auto s1 = Clock::now();
        samples[b] =
            std::chrono::duration<double, std::micro>(s1 - s0).count() /
            static_cast<double>(batchIters);
    }
    std::sort(samples, samples + 5);
    return samples[2]; // median of 5 batches
}

template <typename T>
void benchRfft(std::size_t nfft, const char* typeName, bool includeSetup = false)
{
    const std::size_t half = nfft / 2 + 1;
    std::vector<std::complex<T>> twFwd(nfft);
    std::vector<std::complex<T>> twInv(nfft);
    std::vector<T> in(nfft);
    std::vector<std::complex<T>> spec(half);
    std::vector<std::complex<T>> scratch0(half);
    std::vector<std::complex<T>> scratch1(half);
    std::vector<T> out(nfft);

    for (std::size_t i = 0; i < nfft; ++i) {
        in[i] = static_cast<T>(
            std::sin(0.013 * static_cast<double>(i)) +
            0.5 * std::cos(0.071 * static_cast<double>(i)));
    }

    double setupUs = 0.0;
    if (includeSetup) {
        setupUs = measureUs([&]() {
            splitradixfft::populateRfftTwiddleFactorsForward<T>(
                nfft, twFwd.data(), nfft);
            splitradixfft::populateRfftTwiddleFactorsBackward<T>(
                nfft, twInv.data(), nfft);
            g_sink = static_cast<double>(twFwd[nfft / 4].real());
        }, 3, 80.0);
    } else {
        splitradixfft::populateRfftTwiddleFactorsForward<T>(
            nfft, twFwd.data(), nfft);
        splitradixfft::populateRfftTwiddleFactorsBackward<T>(
            nfft, twInv.data(), nfft);
    }

    // Sanity roundtrip check
    splitradixfft::performRfftForward<T>(
        nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
        scratch0.data(), half);
    splitradixfft::performRfftBackward<T>(
        nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
        scratch0.data(), scratch1.data(), half);

    double maxErr = 0.0;
    const double invN = 1.0 / static_cast<double>(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        double err = std::abs(static_cast<double>(out[i]) * invN -
                              static_cast<double>(in[i]));
        if (err > maxErr) {
            maxErr = err;
        }
    }

    const double fwdUs = measureUs([&]() {
        splitradixfft::performRfftForward<T>(
            nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
            scratch0.data(), half);
        g_sink = static_cast<double>(spec[1].real());
    });

    const double invUs = measureUs([&]() {
        splitradixfft::performRfftBackward<T>(
            nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
            scratch0.data(), scratch1.data(), half);
        g_sink = static_cast<double>(out[1]);
    });

    const double fwdNs = (fwdUs * 1000.0) / static_cast<double>(nfft);
    const double invNs = (invUs * 1000.0) / static_cast<double>(nfft);
    if (includeSetup) {
        std::printf("RFFT %-6s N=%7zu | fwd=%9.2f us (%6.2f ns/pt) | "
                    "inv=%9.2f us (%6.2f ns/pt) | setup=%8.2f us | err=%.2e\n",
                    typeName, nfft, fwdUs, fwdNs, invUs, invNs, setupUs, maxErr);
    } else {
        std::printf("RFFT %-6s N=%7zu | fwd=%9.2f us (%6.2f ns/pt) | "
                    "inv=%9.2f us (%6.2f ns/pt) | err=%.2e\n",
                    typeName, nfft, fwdUs, fwdNs, invUs, invNs, maxErr);
    }
    std::fflush(stdout);
}

template <typename T>
void benchCfft(std::size_t nfft, const char* typeName)
{
    std::vector<std::complex<T>> twFwd(nfft);
    std::vector<std::complex<T>> twInv(nfft);
    std::vector<std::complex<T>> in(nfft);
    std::vector<std::complex<T>> spec(nfft);
    std::vector<std::complex<T>> out(nfft);

    for (std::size_t i = 0; i < nfft; ++i) {
        in[i] = std::complex<T>(
            static_cast<T>(std::sin(0.013 * static_cast<double>(i))),
            static_cast<T>(std::cos(0.037 * static_cast<double>(i))));
    }

    splitradixfft::populateCfftTwiddleFactorsForward<T>(nfft, twFwd.data(), nfft);
    splitradixfft::populateCfftTwiddleFactorsBackward<T>(nfft, twInv.data(), nfft);

    splitradixfft::performCfftForward<T>(
        nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), nfft);
    splitradixfft::performCfftBackward<T>(
        nfft, twInv.data(), nfft, spec.data(), nfft, out.data(), nfft);

    double maxErr = 0.0;
    const double invN = 1.0 / static_cast<double>(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        double err = std::abs(std::complex<double>(out[i].real(), out[i].imag()) * invN -
                              std::complex<double>(in[i].real(), in[i].imag()));
        if (err > maxErr) {
            maxErr = err;
        }
    }

    const double fwdUs = measureUs([&]() {
        splitradixfft::performCfftForward<T>(
            nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), nfft);
        g_sink = static_cast<double>(spec[1].real());
    });

    const double invUs = measureUs([&]() {
        splitradixfft::performCfftBackward<T>(
            nfft, twInv.data(), nfft, spec.data(), nfft, out.data(), nfft);
        g_sink = static_cast<double>(out[1].real());
    });

    const double fwdNs = (fwdUs * 1000.0) / static_cast<double>(nfft);
    const double invNs = (invUs * 1000.0) / static_cast<double>(nfft);
    std::printf("CFFT %-6s N=%7zu | fwd=%9.2f us (%6.2f ns/pt) | "
                "inv=%9.2f us (%6.2f ns/pt) | err=%.2e\n",
                typeName, nfft, fwdUs, fwdNs, invUs, invNs, maxErr);
    std::fflush(stdout);
}

template <typename T>
void runLoopRfft(std::size_t nfft, std::size_t iters)
{
    const std::size_t half = nfft / 2 + 1;
    std::vector<std::complex<T>> twFwd(nfft);
    std::vector<std::complex<T>> twInv(nfft);
    std::vector<T> in(nfft);
    std::vector<std::complex<T>> spec(half);
    std::vector<std::complex<T>> scratch0(half);
    std::vector<std::complex<T>> scratch1(half);
    std::vector<T> out(nfft);

    for (std::size_t i = 0; i < nfft; ++i) {
        in[i] = static_cast<T>(std::sin(0.013 * static_cast<double>(i)));
    }
    splitradixfft::populateRfftTwiddleFactorsForward<T>(nfft, twFwd.data(), nfft);
    splitradixfft::populateRfftTwiddleFactorsBackward<T>(nfft, twInv.data(), nfft);

    for (std::size_t it = 0; it < iters; ++it) {
        splitradixfft::performRfftForward<T>(
            nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
            scratch0.data(), half);
        splitradixfft::performRfftBackward<T>(
            nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
            scratch0.data(), scratch1.data(), half);
        g_sink = static_cast<double>(out[it & (nfft - 1)]);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 4 && std::strcmp(argv[1], "loop") == 0) {
        // Usage: bench loop rfft_f32|rfft_f64 <nfft> [iters]
        const std::string mode = argv[2];
        const std::size_t nfft = static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10));
        const std::size_t iters =
            (argc >= 5) ? static_cast<std::size_t>(std::strtoull(argv[4], nullptr, 10)) : 50;
        if (mode == "rfft_f32") {
            runLoopRfft<float>(nfft, iters);
        } else if (mode == "rfft_f64") {
            runLoopRfft<double>(nfft, iters);
        }
        return 0;
    }

    std::printf("=== RFFT float ===\n");
    for (std::size_t n : {1024ul, 2048ul, 4096ul, 8192ul, 16384ul, 32768ul,
                          65536ul, 131072ul, 262144ul, 524288ul, 1048576ul}) {
        benchRfft<float>(n, "float", n == 65536ul || n == 524288ul);
    }

    std::printf("\n=== RFFT double ===\n");
    for (std::size_t n : {512ul, 1024ul, 2048ul, 4096ul, 8192ul, 16384ul,
                          32768ul, 65536ul}) {
        benchRfft<double>(n, "double", n == 1024ul || n == 2048ul);
    }

    std::printf("\n=== CFFT float ===\n");
    for (std::size_t n : {1024ul, 4096ul, 16384ul, 65536ul, 262144ul, 524288ul}) {
        benchCfft<float>(n, "float");
    }

    return 0;
}

#include "splitradixfft.hpp"

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

std::uint64_t nextRand(std::uint64_t& state)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

template <typename T>
T randUnit(std::uint64_t& state)
{
    const double u =
        static_cast<double>(nextRand(state) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<T>(2.0 * u - 1.0);
}

template <typename T>
void refDft(const std::vector<std::complex<T>>& in,
            std::vector<std::complex<double>>& out, bool inverse)
{
    const std::size_t N = in.size();
    out.assign(N, {0.0, 0.0});
    const double sign = inverse ? 1.0 : -1.0;
    const double twoPiOverN = 2.0 * kPi / static_cast<double>(N);
    for (std::size_t k = 0; k < N; ++k) {
        std::complex<double> acc(0.0, 0.0);
        for (std::size_t n = 0; n < N; ++n) {
            const double angle =
                sign * twoPiOverN * static_cast<double>((k * n) % N);
            const std::complex<double> w(std::cos(angle), std::sin(angle));
            acc += std::complex<double>(in[n].real(), in[n].imag()) * w;
        }
        out[k] = acc;
    }
}

template <typename T>
void checkCfftAgainstDft(std::size_t nfft, double relTol)
{
    std::uint64_t rng = 0x123456789abcdef0ull ^ nfft;
    std::vector<std::complex<T>> in(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        in[i] = {randUnit<T>(rng), randUnit<T>(rng)};
    }
    const auto inCopy = in;

    std::vector<std::complex<T>> twFwd(nfft), twInv(nfft), spec(nfft), out(nfft);
    REQUIRE(splitradixfft::populateCfftTwiddleFactorsForward<T>(
                nfft, twFwd.data(), nfft) == splitradixfft::FFTSTATUS::OK);
    REQUIRE(splitradixfft::populateCfftTwiddleFactorsBackward<T>(
                nfft, twInv.data(), nfft) == splitradixfft::FFTSTATUS::OK);

    REQUIRE(splitradixfft::performCfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), nfft) ==
            splitradixfft::FFTSTATUS::OK);
    REQUIRE(in == inCopy);

    std::vector<std::complex<double>> refSpec;
    refDft(in, refSpec, false);

    double errSq = 0.0, refSq = 0.0;
    for (std::size_t i = 0; i < nfft; ++i) {
        const std::complex<double> got(spec[i].real(), spec[i].imag());
        errSq += std::norm(got - refSpec[i]);
        refSq += std::norm(refSpec[i]);
    }
    REQUIRE(std::sqrt(errSq / refSq) < relTol);

    REQUIRE(splitradixfft::performCfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), nfft, out.data(),
                nfft) == splitradixfft::FFTSTATUS::OK);

    double rtErrSq = 0.0, inSq = 0.0;
    const double invN = 1.0 / static_cast<double>(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        const std::complex<double> got =
            std::complex<double>(out[i].real(), out[i].imag()) * invN;
        const std::complex<double> expVal(in[i].real(), in[i].imag());
        rtErrSq += std::norm(got - expVal);
        inSq += std::norm(expVal);
    }
    REQUIRE(std::sqrt(rtErrSq / inSq) < relTol);
}

template <typename T>
void checkRfftAgainstDft(std::size_t nfft, double relTol)
{
    std::uint64_t rng = 0xfedcba9876543210ull ^ nfft;
    std::vector<T> in(nfft);
    std::vector<std::complex<T>> inCplx(nfft);
    for (std::size_t i = 0; i < nfft; ++i) {
        in[i] = randUnit<T>(rng);
        inCplx[i] = {in[i], T(0)};
    }

    const std::size_t half = nfft / 2 + 1;
    std::vector<std::complex<T>> twFwd(nfft), twInv(nfft), spec(half),
        scratch0(half), scratch1(half);
    std::vector<T> out(nfft);

    REQUIRE(splitradixfft::populateRfftTwiddleFactorsForward<T>(
                nfft, twFwd.data(), nfft) == splitradixfft::FFTSTATUS::OK);
    REQUIRE(splitradixfft::populateRfftTwiddleFactorsBackward<T>(
                nfft, twInv.data(), nfft) == splitradixfft::FFTSTATUS::OK);

    REQUIRE(splitradixfft::performRfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
                scratch0.data(), half) == splitradixfft::FFTSTATUS::OK);

    std::vector<std::complex<double>> refSpec;
    refDft(inCplx, refSpec, false);

    double errSq = 0.0, refSq = 0.0;
    for (std::size_t i = 0; i < half; ++i) {
        const std::complex<double> got(spec[i].real(), spec[i].imag());
        errSq += std::norm(got - refSpec[i]);
        refSq += std::norm(refSpec[i]);
    }
    REQUIRE(std::sqrt(errSq / refSq) < relTol);

    // Dual scratch backward (must not mutate spec)
    const auto specCopy = spec;
    REQUIRE(splitradixfft::performRfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), scratch1.data(), half) ==
            splitradixfft::FFTSTATUS::OK);
    REQUIRE(spec == specCopy);

    const double invN = 1.0 / static_cast<double>(nfft);
    double rtErrSq = 0.0, inSq = 0.0;
    for (std::size_t i = 0; i < nfft; ++i) {
        const double diff = static_cast<double>(out[i]) * invN -
                            static_cast<double>(in[i]);
        rtErrSq += diff * diff;
        inSq += static_cast<double>(in[i]) * static_cast<double>(in[i]);
    }
    REQUIRE(std::sqrt(rtErrSq / inSq) < relTol);

    // Normalized backward (dual scratch)
    std::fill(out.begin(), out.end(), T(0));
    REQUIRE(splitradixfft::performRfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), scratch1.data(), half, true) ==
            splitradixfft::FFTSTATUS::OK);
    REQUIRE(spec == specCopy);
    rtErrSq = 0.0;
    for (std::size_t i = 0; i < nfft; ++i) {
        const double diff =
            static_cast<double>(out[i]) - static_cast<double>(in[i]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / inSq) < relTol);

    // Input-as-scratch backward (normalized)
    std::fill(out.begin(), out.end(), T(0));
    REQUIRE(splitradixfft::performRfftBackwardWithInputAsScratch<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), half, true) == splitradixfft::FFTSTATUS::OK);

    rtErrSq = 0.0;
    for (std::size_t i = 0; i < nfft; ++i) {
        const double diff =
            static_cast<double>(out[i]) - static_cast<double>(in[i]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / inSq) < relTol);
}

template <typename T>
void checkLargeCfft(std::size_t nfft, double relTol)
{
    // 1) Analytical multi-tone check (verifies exact bins, signs, ordering)
    const std::size_t bins[5] = {0, 1, 7, nfft / 3, nfft - 13};
    const std::complex<double> amps[5] = {
        {1.25, -0.5}, {-0.75, 1.5}, {0.5, 0.25}, {1.0, -1.25}, {-0.6, -0.8}};

    std::vector<std::complex<T>> in(nfft);
    const double twoPiOverN = 2.0 * kPi / static_cast<double>(nfft);
    for (std::size_t n = 0; n < nfft; ++n) {
        std::complex<double> v(0.0, 0.0);
        for (int b = 0; b < 5; ++b) {
            const double ang =
                twoPiOverN * static_cast<double>((bins[b] * n) % nfft);
            v += amps[b] * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        in[n] = {static_cast<T>(v.real()), static_cast<T>(v.imag())};
    }

    std::vector<std::complex<T>> twFwd(nfft), twInv(nfft), spec(nfft), out(nfft);
    REQUIRE(splitradixfft::populateCfftTwiddleFactorsForward<T>(
                nfft, twFwd.data(), nfft) == splitradixfft::FFTSTATUS::OK);
    REQUIRE(splitradixfft::populateCfftTwiddleFactorsBackward<T>(
                nfft, twInv.data(), nfft) == splitradixfft::FFTSTATUS::OK);

    REQUIRE(splitradixfft::performCfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), nfft) ==
            splitradixfft::FFTSTATUS::OK);

    double toneErrSq = 0.0, toneRefSq = 0.0;
    for (std::size_t k = 0; k < nfft; ++k) {
        std::complex<double> expected(0.0, 0.0);
        for (int b = 0; b < 5; ++b) {
            if (k == bins[b]) {
                expected = amps[b] * static_cast<double>(nfft);
            }
        }
        const std::complex<double> got(spec[k].real(), spec[k].imag());
        toneErrSq += std::norm(got - expected);
        toneRefSq += std::norm(expected);
    }
    REQUIRE(std::sqrt(toneErrSq / toneRefSq) < relTol);

    // 2) Pseudo-random roundtrip + Parseval check
    std::uint64_t rng = 0x55aa123456789abfull ^ nfft;
    double timeEnergy = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        in[n] = {randUnit<T>(rng), randUnit<T>(rng)};
        timeEnergy += std::norm(std::complex<double>(in[n].real(), in[n].imag()));
    }
    REQUIRE(splitradixfft::performCfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), nfft) ==
            splitradixfft::FFTSTATUS::OK);

    double freqEnergy = 0.0;
    for (std::size_t k = 0; k < nfft; ++k) {
        freqEnergy +=
            std::norm(std::complex<double>(spec[k].real(), spec[k].imag()));
    }
    const double parsevalRelErr =
        std::abs(freqEnergy / static_cast<double>(nfft) - timeEnergy) /
        timeEnergy;
    REQUIRE(parsevalRelErr < relTol);

    REQUIRE(splitradixfft::performCfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), nfft, out.data(),
                nfft) == splitradixfft::FFTSTATUS::OK);

    const double invN = 1.0 / static_cast<double>(nfft);
    double rtErrSq = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        const std::complex<double> got =
            std::complex<double>(out[n].real(), out[n].imag()) * invN;
        const std::complex<double> expVal(in[n].real(), in[n].imag());
        rtErrSq += std::norm(got - expVal);
    }
    REQUIRE(std::sqrt(rtErrSq / timeEnergy) < relTol);
}

template <typename T>
void checkLargeRfft(std::size_t nfft, double relTol)
{
    const std::size_t half = nfft / 2 + 1;

    // 1) Analytical multi-tone real signal (DC, Nyquist, low, mid, high bins)
    const std::size_t k1 = 1;
    const std::size_t k2 = 17;
    const std::size_t k3 = nfft / 4 - 3;
    const std::size_t k4 = nfft / 2 - 5;

    std::vector<T> in(nfft);
    const double twoPiOverN = 2.0 * kPi / static_cast<double>(nfft);
    for (std::size_t n = 0; n < nfft; ++n) {
        const double dn = static_cast<double>(n);
        double v = 0.75; // DC
        v += (n & 1) ? 0.4 : -0.4; // Nyquist (-0.4 * (-1)^n)
        v += 1.2 * std::cos(twoPiOverN * static_cast<double>((k1 * n) % nfft)) +
             0.6 * std::sin(twoPiOverN * static_cast<double>((k1 * n) % nfft));
        v += -0.9 * std::cos(twoPiOverN * static_cast<double>((k2 * n) % nfft)) +
             0.5 * std::sin(twoPiOverN * static_cast<double>((k2 * n) % nfft));
        v += 0.8 * std::cos(twoPiOverN * static_cast<double>((k3 * n) % nfft)) -
             1.1 * std::sin(twoPiOverN * static_cast<double>((k3 * n) % nfft));
        v += -0.7 * std::cos(twoPiOverN * static_cast<double>((k4 * n) % nfft)) -
             0.3 * std::sin(twoPiOverN * static_cast<double>((k4 * n) % nfft));
        (void)dn;
        in[n] = static_cast<T>(v);
    }

    std::vector<std::complex<T>> twFwd(nfft), twInv(nfft), spec(half),
        scratch0(half), scratch1(half);
    std::vector<T> out(nfft);

    REQUIRE(splitradixfft::populateRfftTwiddleFactorsForward<T>(
                nfft, twFwd.data(), nfft) == splitradixfft::FFTSTATUS::OK);
    REQUIRE(splitradixfft::populateRfftTwiddleFactorsBackward<T>(
                nfft, twInv.data(), nfft) == splitradixfft::FFTSTATUS::OK);

    REQUIRE(splitradixfft::performRfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
                scratch0.data(), half) == splitradixfft::FFTSTATUS::OK);

    const double N = static_cast<double>(nfft);
    double toneErrSq = 0.0, toneRefSq = 0.0;
    for (std::size_t k = 0; k < half; ++k) {
        std::complex<double> expected(0.0, 0.0);
        if (k == 0) {
            expected = {0.75 * N, 0.0};
        } else if (k == nfft / 2) {
            expected = {-0.4 * N, 0.0};
        } else if (k == k1) {
            expected = {0.6 * N, -0.3 * N};
        } else if (k == k2) {
            expected = {-0.45 * N, -0.25 * N};
        } else if (k == k3) {
            expected = {0.4 * N, 0.55 * N};
        } else if (k == k4) {
            expected = {-0.35 * N, 0.15 * N};
        }
        const std::complex<double> got(spec[k].real(), spec[k].imag());
        toneErrSq += std::norm(got - expected);
        toneRefSq += std::norm(expected);
    }
    REQUIRE(std::sqrt(toneErrSq / toneRefSq) < relTol);

    // 2) Pseudo-random roundtrip (dual scratch + input-as-scratch) + Parseval
    std::uint64_t rng = 0xabcdef0123456789ull ^ nfft;
    double timeEnergy = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        in[n] = randUnit<T>(rng);
        timeEnergy += static_cast<double>(in[n]) * static_cast<double>(in[n]);
    }

    REQUIRE(splitradixfft::performRfftForward<T>(
                nfft, twFwd.data(), nfft, in.data(), nfft, spec.data(), half,
                scratch0.data(), half) == splitradixfft::FFTSTATUS::OK);

    double freqEnergy =
        std::norm(std::complex<double>(spec[0].real(), spec[0].imag())) +
        std::norm(
            std::complex<double>(spec[half - 1].real(), spec[half - 1].imag()));
    for (std::size_t k = 1; k + 1 < half; ++k) {
        freqEnergy +=
            2.0 * std::norm(std::complex<double>(spec[k].real(), spec[k].imag()));
    }
    REQUIRE(std::abs(freqEnergy / N - timeEnergy) / timeEnergy < relTol);

    REQUIRE(splitradixfft::performRfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), scratch1.data(), half) ==
            splitradixfft::FFTSTATUS::OK);

    const double invN = 1.0 / N;
    double rtErrSq = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        const double diff =
            static_cast<double>(out[n]) * invN - static_cast<double>(in[n]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / timeEnergy) < relTol);

    // Normalized backward (dual scratch, must not mutate spec)
    const auto specCopy = spec;
    REQUIRE(splitradixfft::performRfftBackward<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), scratch1.data(), half, true) ==
            splitradixfft::FFTSTATUS::OK);
    REQUIRE(spec == specCopy);
    rtErrSq = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        const double diff =
            static_cast<double>(out[n]) - static_cast<double>(in[n]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / timeEnergy) < relTol);

    // Also test input-as-scratch variant (unnormalized + normalized)
    REQUIRE(splitradixfft::performRfftBackwardWithInputAsScratch<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), half) == splitradixfft::FFTSTATUS::OK);
    rtErrSq = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        const double diff =
            static_cast<double>(out[n]) * invN - static_cast<double>(in[n]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / timeEnergy) < relTol);

    spec = specCopy;
    REQUIRE(splitradixfft::performRfftBackwardWithInputAsScratch<T>(
                nfft, twInv.data(), nfft, spec.data(), half, out.data(), nfft,
                scratch0.data(), half, true) == splitradixfft::FFTSTATUS::OK);
    rtErrSq = 0.0;
    for (std::size_t n = 0; n < nfft; ++n) {
        const double diff =
            static_cast<double>(out[n]) - static_cast<double>(in[n]);
        rtErrSq += diff * diff;
    }
    REQUIRE(std::sqrt(rtErrSq / timeEnergy) < relTol);
}

} // namespace

TEST_CASE("CFFT exact DFT verification across small/medium sizes", "[multisize]")
{
    for (std::size_t n : {1ul, 2ul, 4ul, 8ul, 16ul, 32ul, 64ul, 128ul, 256ul,
                          512ul, 1024ul}) {
        checkCfftAgainstDft<float>(n, 1e-5);
        checkCfftAgainstDft<double>(n, 1e-12);
    }
}

TEST_CASE("RFFT exact DFT verification across small/medium sizes", "[multisize]")
{
    for (std::size_t n :
         {2ul, 4ul, 8ul, 16ul, 32ul, 64ul, 128ul, 256ul, 512ul, 1024ul,
          2048ul}) {
        checkRfftAgainstDft<float>(n, 1e-5);
        checkRfftAgainstDft<double>(n, 1e-12);
    }
}

TEST_CASE("CFFT large sizes analytical + roundtrip", "[multisize][large]")
{
    for (std::size_t n : {2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul,
                          131072ul, 262144ul, 524288ul, 2097152ul}) {
        checkLargeCfft<float>(n, 2e-5);
    }
    for (std::size_t n : {2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul}) {
        checkLargeCfft<double>(n, 1e-12);
    }
}

TEST_CASE("RFFT large sizes analytical + roundtrip", "[multisize][large]")
{
    for (std::size_t n : {4096ul, 8192ul, 16384ul, 32768ul, 65536ul, 131072ul,
                          262144ul, 524288ul, 1048576ul}) {
        checkLargeRfft<float>(n, 2e-5);
    }
    for (std::size_t n : {4096ul, 8192ul, 16384ul, 32768ul, 65536ul, 131072ul}) {
        checkLargeRfft<double>(n, 1e-12);
    }
}

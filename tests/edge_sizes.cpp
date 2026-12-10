#include "splitradixfft.hpp"

#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstddef>
#include <vector>

using splitradixfft::FFTSTATUS;

template <typename T>
static void checkRejectsSize(std::size_t n)
{
    using C = std::complex<T>;
    const std::size_t h = n / 2 + 1;
    std::vector<C> tw(n), cin(n), cout(n), spec(h), s0(h), s1(h);
    std::vector<T> rin(n), rout(n);

    CHECK(splitradixfft::populateCfftTwiddleFactorsForward<T>(n, tw.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::populateCfftTwiddleFactorsBackward<T>(n, tw.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::populateRfftTwiddleFactorsForward<T>(n, tw.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::populateRfftTwiddleFactorsBackward<T>(n, tw.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performCfftForward<T>(n, tw.data(), n, cin.data(), n, cout.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performCfftBackward<T>(n, tw.data(), n, cin.data(), n, cout.data(), n) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performRfftForward<T>(n, tw.data(), n, rin.data(), n, spec.data(), h, s0.data(), h) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performRfftBackward<T>(n, tw.data(), n, spec.data(), h, rout.data(), n, s0.data(), s1.data(), h) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performRfftBackwardWithInputAsScratch<T>(n, tw.data(), n, spec.data(), h, rout.data(), n, s0.data(), h) == FFTSTATUS::INVALID_SIZE);
}

TEST_CASE("Non power-of-2 sizes are rejected", "[edge]")
{
    for (std::size_t n : {3ul, 6ul, 12ul, 24ul}) {
        checkRejectsSize<float>(n);
        checkRejectsSize<double>(n);
    }
}

TEST_CASE("RFFT of size 1 is rejected", "[edge]")
{
    std::vector<std::complex<float>> tw(1), spec(1), s0(1), s1(1);
    std::vector<float> in{0.3f}, out(1);
    CHECK(splitradixfft::populateRfftTwiddleFactorsForward<float>(1, tw.data(), 1) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::populateRfftTwiddleFactorsBackward<float>(1, tw.data(), 1) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performRfftForward<float>(1, tw.data(), 1, in.data(), 1, spec.data(), 1, s0.data(), 1) == FFTSTATUS::INVALID_SIZE);
    CHECK(splitradixfft::performRfftBackward<float>(1, tw.data(), 1, spec.data(), 1, out.data(), 1, s0.data(), s1.data(), 1) == FFTSTATUS::INVALID_SIZE);
}

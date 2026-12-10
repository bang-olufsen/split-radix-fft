# split-radix-fft

A small, header-only C++20 library for 1D real and complex power-of-2 FFTs (`float` and `double`).

This library was originally created by the talented Martin Bo Møller as an exploration project, and has since been aggressively optimised by AI for the ARM Cortex-A53.

The library never allocates heap memory — you pass in your own input, output, twiddle, and scratch buffers. All functions are stand-alone and can be called directly or wrapped in your own class.

## Performance & Portability

- **Moderately fast portable C++**: Works on any platform with a C++20 compiler, using cache-friendly algorithms (mixed radix-4/8/16 Stockham for smaller sizes, and a cache-blocked Four-Step algorithm for large sizes).
- **Highly tuned for ARM Cortex-A53**: Includes hand-written, non-portable AArch64 NEON intrinsic kernels (for both `float` and small `double` real FFTs) plus cache blocking sized for Cortex-A53's L1/L2 caches. These NEON kernels are automatically enabled on 64-bit ARM and fall back cleanly to portable C++ everywhere else.
- Originally started as a split-radix conjugate-pair FFT (which is still kept as a fallback for very large sizes).

See [doc/benchmarks.md](doc/benchmarks.md) for ARM Cortex-A53 benchmark numbers (including GCC vs Clang and comparisons against NE10).

## Code Layout

Include `include/splitradixfft.hpp` (or link the `SplitRadixFft::SplitRadixFft` CMake interface target). Internal headers live in `include/detail/`:

- `include/splitradixfft.hpp` — public API.
- `include/detail/plan.hpp` — size planning, lookup tables, and twiddle generation.
- `include/detail/kernels_portable.hpp` — portable C++20 FFT kernels.
- `include/detail/kernels_neon.hpp` — all AArch64 NEON intrinsic kernels in one place.

If you vendor this library without CMake, copy the whole `include/` directory (not just `splitradixfft.hpp`).

## Size Rules

- `nfft` must be a power of 2 (`nfft >= 1` for complex FFT, `nfft >= 2` for real FFT). Other sizes return `FFTSTATUS::INVALID_SIZE`.
- Fast paths cover complex FFT up to `nfft = 1,048,576` and real FFT up to `nfft = 2,097,152`. Larger power-of-2 sizes still work, but fall back to a slower recursive split-radix implementation.
- Twiddle buffers are opaque — always generate them with the matching `populate*` function before running a transform.

## API

### Complex FFT
- `populateCfftTwiddleFactorsForward` / `populateCfftTwiddleFactorsBackward`: Fill the twiddle buffer (`nfft` complex elements).
- `performCfftForward`: Forward complex-to-complex FFT.
- `performCfftBackward`: Inverse complex-to-complex FFT (unnormalized — divide by `nfft` if needed).

### Real FFT
- `populateRfftTwiddleFactorsForward` / `populateRfftTwiddleFactorsBackward`: Fill the twiddle buffer (`nfft` complex elements).
- `performRfftForward`: Forward real-to-complex FFT. Produces the non-redundant half-spectrum of length `nfft/2 + 1` (DC and Nyquist have zero imaginary part). Requires one scratch buffer of length `nfft/2 + 1`.
- `performRfftBackward`: Inverse complex-to-real FFT. Requires two scratch buffers of length `nfft/2 + 1`. Pass `normalize = true` to scale by `1/nfft` at no extra cost.
- `performRfftBackwardWithInputAsScratch`: Same as `performRfftBackward`, but reuses the input half-spectrum as one of the two scratch buffers (overwriting the input).

## Development

A Docker build environment is provided via `build.sh`:

```bash
./build.sh -d   # build the Docker image
./build.sh      # build the library and tests
./build.sh -t   # run tests (native, then AArch64/NEON under QEMU)
```

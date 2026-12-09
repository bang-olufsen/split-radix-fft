# split-radix-fft
A small lib for computing the real or complex fft for 1D arrays of radix2 length

This repo contains code for implementing the split radix conjugate pair fft algorithm. The code does not allocate memory, hence, the user is required to pass the required data-structures to the functions. The functions are stand-alone and can be used as is or wrapped in a class if that is desired.

Small and medium sizes use Stockham radix-8/4 (plus native real-valued kernels and AArch64 NEON for `float`); large sizes use a cache-blocked Four-Step algorithm.

Size rules:
- `nfft` must be a power of 2 (`nfft >= 1` for cfft, `nfft >= 2` for rfft). Other sizes return `FFTSTATUS::INVALID_SIZE`.
- Fast paths cover CFFT `nfft <= 1048576` and RFFT `nfft <= 2097152`. Larger sizes work but fall back to a recursive split-radix that is about 7x slower per point.

## Options:
- performCfftForward: Perform the fft assuming complex valued input sequence.
- performCfftBackward: Perform the inverse fft assuming complex valued output sequence. Note that this inverse is not normalized. If a normalized inverse is desired, divide the result by the length of the sequence.
- populateCfftTwiddleFactorsForward: Calculates the twiddle factors for the forward cfft transforms.
- populateCfftTwiddleFactorsBackward: Calculates the twiddle factors for the backward cfft transform.

- performRfftForward: Perform the fft assuming real-valued input sequence. The output is the first half of the symmetric half-spectrum of size = nfft/2 + 1, where the value at DC and Nyquist have zero imaginary components.
- performRfftBackward: Perform the inverse fft assuming a real-valued output sequence. Note that this function requires two scratch spaces. Pass `normalize = true` to fuse `1/nfft` normalization at zero extra cost.
- performRfftBackwardWithInputAsScratch: Perform the inverse fft assuming a real-valued output sequence. This function uses the input as one of the two required scratch spaces, which means that the input half-spectrum may be overwritten! Pass `normalize = true` to fuse `1/nfft` normalization.
- populateRfftTwiddleFactorsForward: Calculates the twiddle factors for the forward rfft transform.
- populateRfftTwiddleFactorsBackward: Calculates the twiddle factors for the backward rfft transform.

See [doc/benchmarks.md](doc/benchmarks.md) for ARM Cortex-A53 benchmarks.



## Known issues:

## Development:
In order to further develop the `split-radix-fft`, we provide a docker build environment. To build the container:
```bash
./build.sh -d
```
To build the code:
```bash
./build.sh
```
To run the tests (native, then AArch64/NEON under qemu):
```bash
./build.sh -t
```



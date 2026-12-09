#!/bin/bash
set -e


# Shell
shell() {
    if [ $LOCAL ]; then
        $@
    else
        docker run \
            -it \
            -v $(pwd):/workspace/ \
            -u $(id -u):$(id -g) \
            split-radix-fft-dev:latest \
            $@
    fi
}

# Function to perform a standard build
build_normal() {
    echo "Performing a normal build..."
    mkdir -p .build
    shell cmake \
            -B .build \
            -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DBUILD_TESTS_SPLIT_RADIX_FFT=ON \
            -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    shell cmake --build .build
}

# Function to run tests
run_tests() {
    echo "Running tests..."
    shell ./.build/tests/tests
}

# Cross-build for Cortex-A53 and run under qemu so the NEON paths get tested
run_tests_aarch64() {
    echo "Running AArch64 (NEON) tests under qemu..."
    shell cmake \
            -B .build-aarch64 \
            -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_SYSTEM_NAME=Linux \
            -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
            -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
            -DCMAKE_CXX_FLAGS="-mcpu=cortex-a53" \
            -DBUILD_TESTS_SPLIT_RADIX_FFT=ON
    shell cmake --build .build-aarch64
    shell qemu-aarch64 -L /usr/aarch64-linux-gnu ./.build-aarch64/tests/tests
}

# Function to build Docker image
build_docker() {
    echo "Building Docker image..."
    docker build -t split-radix-fft-dev:latest .
}

# Check if no argument is provided
if [ $# -eq 0 ]; then
    build_normal
    exit 0
fi

# Parse command line options
while getopts ":tds" opt; do
    case ${opt} in
        t )
            build_normal
            run_tests
            run_tests_aarch64
            ;;
        d )
            build_docker
            ;;
        s )
            shell
            ;;
        \? )
            echo "Usage: cmd [-t] for tests, [-d] for docker build, no option for normal build"
            exit 1
            ;;
    esac
done


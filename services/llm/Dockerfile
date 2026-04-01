# ═══════════════════════════════════════════════════════
# LLM Service — LlamaLib server for arm64 + CUDA
# Multi-stage: build from source, then slim runtime image
# ═══════════════════════════════════════════════════════

ARG CUDA_VERSION=12.6.0
ARG UBUNTU_VERSION=22.04

# ── Build Stage ───────────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libssl-dev \
    libcurl4-openssl-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy LlamaLib source (build context is ../sources)
COPY LlamaLib/ /build/LlamaLib/

# Apply arm64 patch: skip x86 FeatureDetector on aarch64
WORKDIR /build/LlamaLib
RUN sed -i 's|if(CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux")|if((CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64\|AMD64\|i[3-6]86")|' \
    third_party/CMakeLists.txt
RUN sed -i 's|if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")|if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64\|AMD64\|i[3-6]86")|' \
    src/CMakeLists.txt

# Patch LLM_runtime.cpp: guard has_avx* calls with aarch64 check
# On aarch64, there are no AVX variants — skip CPU arch detection entirely
RUN sed -i 's|#if defined(_WIN32) || defined(__linux__)\n        if (has_avx512|#if (defined(_WIN32) || defined(__linux__)) \&\& !defined(__aarch64__)\n        if (has_avx512|' \
    src/LLM_runtime.cpp || true
# Simpler approach: provide stub has_avx functions for aarch64
RUN echo '#ifdef __aarch64__' > /build/LlamaLib/src/archchecker_stub.cpp && \
    echo 'extern "C" {' >> /build/LlamaLib/src/archchecker_stub.cpp && \
    echo 'const bool has_avx() { return false; }' >> /build/LlamaLib/src/archchecker_stub.cpp && \
    echo 'const bool has_avx2() { return false; }' >> /build/LlamaLib/src/archchecker_stub.cpp && \
    echo 'const bool has_avx512() { return false; }' >> /build/LlamaLib/src/archchecker_stub.cpp && \
    echo '}' >> /build/LlamaLib/src/archchecker_stub.cpp && \
    echo '#endif' >> /build/LlamaLib/src/archchecker_stub.cpp
# Add stub to CMake build: append to runtime library sources
RUN sed -i '/add_library(${lib_name} ${lib_type} LLM_runtime.cpp/s|LLM_runtime.cpp|LLM_runtime.cpp archchecker_stub.cpp|' \
    src/CMakeLists.txt

# Build LlamaLib with CUDA support for arm64
RUN mkdir -p /build/output && \
    cd /build/output && \
    cmake /build/LlamaLib \
      -DARCHITECTURE=linux-arm64_cublas \
      -DLLAMALIB_BUILD_TESTS=OFF \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/build/output/bin \
      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=/build/output/lib \
      -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=/build/output/lib && \
    cmake --build . --config Release -j$(nproc)

# ── Runtime Stage ─────────────────────────────────────
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    libcurl4 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy built server binary and shared libraries
COPY --from=builder /build/output/bin/llamalib_linux-arm64_server /app/llamalib_server
COPY --from=builder /build/output/lib/*.so* /app/lib/

ENV LD_LIBRARY_PATH="/app/lib:${LD_LIBRARY_PATH}"

# Models are bind-mounted at runtime
VOLUME /models

EXPOSE 13333

ENTRYPOINT ["/app/llamalib_server"]
# CMD args are passed from docker-compose via 'command:'

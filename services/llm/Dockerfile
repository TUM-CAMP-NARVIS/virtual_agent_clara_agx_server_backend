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

# Apply all arm64 patches in a single layer:
# 1. Skip x86 FeatureDetector compilation on aarch64
# 2. Skip x86 archchecker linkage on aarch64
# 3. Fix platform_name() to return "linux-arm64" instead of "linux-x64"
# 4. Provide stub has_avx* functions (return false on aarch64)
# 5. Add stub to CMake build
WORKDIR /build/LlamaLib
RUN set -e && \
    sed -i 's|if(CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux")|if((CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64\|AMD64\|i[3-6]86")|' \
        third_party/CMakeLists.txt && \
    sed -i 's|if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")|if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64\|AMD64\|i[3-6]86")|' \
        src/CMakeLists.txt && \
    sed -i 's|return "linux-x64"|return "linux-arm64"|' \
        src/LLM_runtime.cpp && \
    printf '#ifdef __aarch64__\nextern "C" {\nconst bool has_avx() { return false; }\nconst bool has_avx2() { return false; }\nconst bool has_avx512() { return false; }\n}\n#endif\n' \
        > src/archchecker_stub.cpp && \
    sed -i '/add_library(${lib_name} ${lib_type} LLM_runtime.cpp/s|LLM_runtime.cpp|LLM_runtime.cpp archchecker_stub.cpp|' \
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

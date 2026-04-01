# Virtual Agent Pipeline — Clara AGX Server Backend

Docker-based inference pipeline for a conversational virtual agent, optimized for NVIDIA Clara AGX (arm64) with discrete GPU. Provides three services — Speech-to-Text, Large Language Model, and Text-to-Speech — orchestrated via docker-compose.

Designed as the server backend for the [agent-pipeline-minimal](https://github.com/stytim/agent-pipeline-minimal) Unity client.

## Target Platforms

| Platform | CPU | dGPU | CUDA | Status |
|----------|-----|------|------|--------|
| Clara AGX (Xavier) | arm64 Tegra | Quadro RTX 6000 24GB (SM 7.5) | 12.6 | Tested |
| Clara AGX Orin | arm64 Tegra | RTX A6000 48GB (SM 8.6) | 12.6+ | Planned |

## Architecture

```
Unity Client (external)
    |              |               |
    v              v               v
 ┌──────┐    ┌──────────┐    ┌──────┐
 │ STT  │    │   LLM    │    │ TTS  │
 │:8011 │    │  :13333  │    │:8880 │
 │:8012 │    │          │    │      │
 └──────┘    └──────────┘    └──────┘
   WebSocket    HTTP/REST     HTTP/REST
   (control     (llama.cpp    (OpenAI TTS
    + data)      compat.)      compat.)
```

All three services run as independent Docker containers on a shared network, each with GPU access via the NVIDIA container runtime.

## Prerequisites

- NVIDIA GPU driver (tested with 560.35.05)
- CUDA toolkit 12.6 on the host
- Docker 24+ with Docker Compose v2
- NVIDIA Container Toolkit (`nvidia-container-runtime`)
- Git

Verify GPU access from Docker:
```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-runtime-ubuntu22.04 nvidia-smi
```

## Quick Start

### 1. Clone with source repositories

```bash
git clone git@github.com:TUM-CAMP-NARVIS/virtual_agent_clara_agx_server_backend.git va_pipeline
cd va_pipeline

# Clone source repositories (required for building STT and LLM)
mkdir -p ../sources
git clone --recurse-submodules https://github.com/stytim/LlamaLib.git ../sources/LlamaLib
git clone --recurse-submodules https://github.com/stytim/RealtimeSTT-docker.git ../sources/RealtimeSTT-docker
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env to select your model and ports
```

### 3. Download LLM model

```bash
./scripts/download-models.sh
```

This downloads the GGUF model and multimodal projection file specified in `.env` to `models/llm/`.

### 4. Build

```bash
# Build all three services (first build takes ~60-90 min due to CUDA compilation)
docker compose build

# Or build individually:
docker compose build va-llm   # ~40 min (compiles LlamaLib C++ with CUDA)
docker compose build va-stt   # ~50 min (compiles CTranslate2 C++ with CUDA)
docker compose build va-tts   # ~15 min (pip installs only)
```

### 5. Run

```bash
docker compose up -d
```

First run of TTS will download the Kokoro voice model (~170MB). First run of STT will download the Whisper model to the cache volume.

### 6. Verify

```bash
./scripts/health-check.sh
```

Or test manually:
```bash
# LLM
curl -s http://localhost:13333/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":50}'

# TTS
curl -s http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello world","voice":"af_heart","model":"kokoro"}' \
  --output test.wav
```

## Configuration Reference

All configuration is in `.env`. Copy `.env.example` and adjust as needed.

### Platform

| Variable | Default | Description |
|----------|---------|-------------|
| `CUDA_VERSION` | `12.6.0` | CUDA version for base Docker images |
| `UBUNTU_VERSION` | `22.04` | Ubuntu version for base Docker images |

### STT Service (RealtimeSTT / faster-whisper)

| Variable | Default | Description |
|----------|---------|-------------|
| `STT_MODEL` | `large-v2` | Whisper model for final transcription. Options: `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large-v1`, `large-v2`, or a HuggingFace model ID |
| `STT_REALTIME_MODEL` | `tiny.en` | Whisper model for real-time preview transcription (should be fast) |
| `STT_LANGUAGE` | `en` | Language code (e.g., `en`, `de`). Empty string = auto-detect |
| `STT_CONTROL_PORT` | `8011` | WebSocket port for control commands (JSON) |
| `STT_DATA_PORT` | `8012` | WebSocket port for audio data and transcription output |

### LLM Service (LlamaLib)

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL` | `Qwen3.5-4B-Q4_K_M.gguf` | GGUF model filename (must be in `models/llm/`) |
| `LLM_MMPROJ` | `mmproj-F16.gguf` | Multimodal projection file for vision models |
| `LLM_PORT` | `13333` | HTTP server port (llama.cpp compatible API) |
| `LLM_CONTEXT_SIZE` | `4096` | Context window size in tokens |
| `LLM_BATCH_SIZE` | `512` | Batch size for prompt processing |
| `LLM_GPU_LAYERS` | `99` | Number of model layers offloaded to GPU (99 = all) |
| `LLM_THREADS` | `-1` | CPU threads (-1 = auto-detect) |
| `LLM_PARALLEL_CLIENTS` | `1` | Number of parallel client slots |
| `LLM_FLASH_ATTENTION` | `off` | Flash attention (`on`/`off`) |

**Supported models** (download via `scripts/download-models.sh`):

| Model | Size | VRAM (Q4_K_M) | Quality |
|-------|------|---------------|---------|
| `Qwen3.5-0.8B-Q4_K_M.gguf` | 508 MB | ~1 GB | Testing only |
| `Qwen3.5-2B-Q4_K_M.gguf` | 1.5 GB | ~2 GB | Basic |
| `Qwen3.5-4B-Q4_K_M.gguf` | 2.8 GB | ~3 GB | Good (recommended) |
| `Qwen3.5-9B-Q4_K_M.gguf` | 5.5 GB | ~6 GB | Best quality |

All models include multimodal (vision) support via the `mmproj-F16.gguf` projection file.

### TTS Service (Kokoro-FastAPI)

| Variable | Default | Description |
|----------|---------|-------------|
| `TTS_PORT` | `8880` | HTTP server port (OpenAI TTS-compatible API) |
| `TTS_DEFAULT_VOICE` | `af_heart` | Default voice. See Kokoro-FastAPI docs for full list of 67 voices |

### Paths

| Variable | Default | Description |
|----------|---------|-------------|
| `MODELS_DIR` | `./models` | Path to model files directory (bind-mounted into LLM container) |

## GPU Memory Budget

All three services share the GPU. Typical VRAM usage:

| Component | VRAM |
|-----------|------|
| STT (faster-whisper large-v2) | ~2-3 GB |
| LLM (Qwen 3.5 4B Q4) | ~3 GB |
| TTS (Kokoro) | ~1-2 GB |
| **Total** | **~6-8 GB** |

The RTX 6000 (24 GB) has ample headroom. Even with the 9B model (~6 GB), total usage stays under 12 GB.

## Service Details

### STT — RealtimeSTT with faster-whisper

- **Protocol**: Dual WebSocket — control port (JSON commands/settings) + data port (audio streaming/transcription)
- **Engine**: faster-whisper backed by CTranslate2
- **VAD**: Silero VAD (voice activity detection) + WebRTC VAD
- **GPU status**: CTranslate2 runs on CPU on aarch64 (see [Platform Notes](#ctranslate2-cuda-on-aarch64) below). PyTorch (for Silero VAD) runs on GPU via JetPack wheel.

### LLM — LlamaLib (custom llama.cpp server)

- **Protocol**: HTTP REST API, compatible with llama.cpp / OpenAI chat completions format
- **Engine**: LlamaLib (custom fork of llama.cpp with multimodal support), compiled from source for `linux-arm64_cublas`
- **GPU**: Full CUDA acceleration via cuBLAS
- **Models**: GGUF format, Qwen 3.5 series tested (0.8B to 9B)

### TTS — Kokoro-FastAPI

- **Protocol**: HTTP REST API, OpenAI TTS-compatible (`/v1/audio/speech`)
- **Engine**: Kokoro TTS with PyTorch backend
- **GPU**: Full CUDA acceleration via NVIDIA JetPack PyTorch wheel
- **Voices**: 67 built-in voice packs, configurable via API
- **Web UI**: Available at `http://localhost:8880/web/`
- **API docs**: Available at `http://localhost:8880/docs`

## Managing Services

```bash
# Start all
docker compose up -d

# Stop all
docker compose down

# Restart a single service
docker compose restart va-llm

# View logs
docker compose logs va-tts --tail 50 -f

# Rebuild after config changes
docker compose build va-stt
docker compose up -d va-stt

# Check container status
docker ps --filter "name=va-"
```

## Directory Structure

```
va_pipeline/
├── .env.example              # Configuration template
├── .env                      # Active configuration (not tracked in git)
├── docker-compose.yml        # Service orchestration
├── services/
│   ├── stt/
│   │   ├── Dockerfile        # Multi-stage: CTranslate2 CUDA build + runtime
│   │   └── launch.sh         # Reference copy of entrypoint script
│   ├── llm/
│   │   └── Dockerfile        # Multi-stage: LlamaLib arm64 CUDA build + runtime
│   └── tts/
│       ├── Dockerfile        # Kokoro-FastAPI with JetPack PyTorch
│       └── launch.sh         # Entrypoint: model download + uvicorn
├── models/
│   └── llm/                  # GGUF model files (not tracked in git)
├── scripts/
│   ├── download-models.sh    # Download LLM models from HuggingFace
│   └── health-check.sh       # Check all service endpoints
└── patches/
    └── llamalib-arm64.patch  # Documentation of LlamaLib arm64 patches
```

## Platform Notes — Clara AGX arm64 Adaptations

Building this pipeline on the Clara AGX required solving several arm64-specific issues. This section documents every adaptation made, useful for porting to similar platforms.

### PyTorch CUDA on aarch64

**Problem**: Standard PyTorch wheels from `download.pytorch.org/whl/cu126` only include kernels for SM 8.0+ (Ampere and newer). The RTX 6000 is Turing (SM 7.5) and is not supported.

**Solution**: Use NVIDIA's JetPack v6.1 pre-built PyTorch wheel, which includes SM 7.0 through SM 8.7:

```
https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/
  torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
```

This wheel requires:
- `nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04` base image (cuDNN 9)
- `libcusparselt0` and `cuda-cupti-12-6` system packages
- `numpy<2.0.0` (compiled against NumPy 1.x)

**Clara AGX Orin note**: The RTX A6000 is Ampere (SM 8.6), which IS supported by standard PyTorch cu126 wheels. On Orin, you can use the simpler `pip install torch --index-url https://download.pytorch.org/whl/cu126` approach.

### LlamaLib arm64 Patches

LlamaLib's upstream CI only builds for x86_64 Linux. Five patches are applied at Docker build time to compile for `linux-arm64_cublas`:

#### 1. FeatureDetector compilation guard

**File**: `third_party/CMakeLists.txt`

The FeatureDetector library detects x86 CPU features (AVX, AVX2, AVX512) and is unconditionally compiled on Linux. On arm64, the x86 assembly intrinsics fail to compile.

**Fix**: Add CPU architecture check to the OS guard:
```cmake
# Before:
if(CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
# After:
if((CMAKE_SYSTEM_NAME STREQUAL "Windows" OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
```

#### 2. Archchecker linkage guard

**File**: `src/CMakeLists.txt`

Same issue — the CPU feature detection objects are linked into the runtime library on all non-Darwin Linux.

**Fix**: Add the same `CMAKE_SYSTEM_PROCESSOR` check:
```cmake
# Before:
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
# After:
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin"
    AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
```

#### 3. Platform name fix

**File**: `src/LLM_runtime.cpp`, function `platform_name()`

The runtime library loader returns hardcoded `"linux-x64"` for all Linux platforms. On arm64, this causes the server to search for `libllamalib_linux-x64_cublas.so` instead of `libllamalib_linux-arm64_cublas.so`.

**Fix**: Replace the platform string:
```cpp
// Before:
return "linux-x64";
// After (applied via sed for arm64 builds only):
return "linux-arm64";
```

#### 4. AVX function stubs

**File**: `src/archchecker_stub.cpp` (new file)

The `LLM_runtime.cpp` calls `has_avx()`, `has_avx2()`, `has_avx512()` on Linux to determine which CPU-optimized libraries to load. With FeatureDetector removed on arm64, these symbols are undefined.

**Fix**: Provide stub implementations that return `false`:
```cpp
#ifdef __aarch64__
extern "C" {
const bool has_avx() { return false; }
const bool has_avx2() { return false; }
const bool has_avx512() { return false; }
}
#endif
```

#### 5. Disable test binary

**CMake flag**: `-DLLAMALIB_BUILD_TESTS=OFF`

The test binary links against `libcuda.so.1`, which is only available at runtime (provided by nvidia-container-runtime), not at Docker build time.

### CTranslate2 CUDA on aarch64

**Problem**: The CTranslate2 pip wheel for aarch64 is CPU-only — no CUDA support. The Python bindings cannot be easily built separately from the C++ library due to header/linkage coupling.

**Current status**: The STT Dockerfile builds CTranslate2 C++ with CUDA from source and installs the CPU Python wheel from pip. The library overlay approach was attempted but the Python extension's internal bindings don't pick up the CUDA-enabled shared library. STT currently uses CPU inference for Whisper.

**Impact**: Whisper transcription runs on CPU. For short VAD-triggered utterances this is acceptable. LLM and TTS both run on GPU.

**Future options**:
- Build CTranslate2 C++ and Python together in a single stage (needs correct pybind11 setup)
- Switch to PyTorch-based Whisper (`openai-whisper`) using the JetPack wheel for GPU inference
- Use HuggingFace `transformers` Whisper pipeline with PyTorch CUDA

### pvporcupine on aarch64

**Problem**: The `pvporcupine` wake word detection library does not support aarch64 Linux. It's imported at module level in RealtimeSTT's `audio_recorder.py`, causing an immediate crash even when wake words are not used.

**Fix**: A stub Python module is created in the Dockerfile that provides the expected API but raises `NotImplementedError` if actually called. Wake word detection is not used in our configuration.

### OpenMP runtime for CTranslate2

**Problem**: CTranslate2's CMake defaults to Intel OpenMP (`libiomp5`), which doesn't exist on aarch64.

**Fix**: Build with `-DOPENMP_RUNTIME=COMP` to use GCC's OpenMP implementation (`libgomp`).

## Troubleshooting

### GPU not visible in container
```bash
# Verify nvidia-container-runtime
docker run --rm --gpus all nvidia/cuda:12.6.0-runtime-ubuntu22.04 nvidia-smi
# If --gpus fails, check /etc/docker/daemon.json has the nvidia runtime
```

### LLM: "Couldn't load a backend"
The server is looking for shared libraries. Check that the build completed and libraries are present:
```bash
docker run --rm --entrypoint ls va-llm:latest -la /app/lib/
```

### TTS: "CUDA error: no kernel image"
PyTorch doesn't support your GPU architecture. Check:
```bash
docker run --rm --gpus all --entrypoint python3 va-tts:latest -c \
  "import torch; print(torch.cuda.get_arch_list()); print(torch.cuda.get_device_capability(0))"
```
The arch list must include your GPU's SM version (e.g., `sm_75` for RTX 6000).

### STT: Model download slow
Whisper models are downloaded on first run to a Docker volume. The `large-v2` model is ~3 GB. Use `STT_MODEL=tiny.en` for faster initial testing.

### Build takes very long
CUDA compilation on arm64 is slow (~40-60 min per service with CUDA kernels). The LLM and STT services both compile CUDA code. Subsequent builds are faster due to Docker layer caching — only changed layers rebuild.

## References

- [agent-pipeline-minimal](https://github.com/stytim/agent-pipeline-minimal) — Unity client (vlm branch)
- [LlamaLib](https://github.com/stytim/LlamaLib) — Custom LLM server
- [RealtimeSTT-docker](https://github.com/stytim/RealtimeSTT-docker) — STT server
- [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) — TTS server
- [NVIDIA JetPack PyTorch](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)

## Citation

This pipeline is developed for research projects at TUM CAMP NARVIS. If you find it useful, please cite:

```bibtex
@ARTICLE{song2025Enhancing,
  author={Song, Tianyu and Pabst, Felix and Eck, Ulrich and Navab, Nassir},
  journal={IEEE Transactions on Visualization and Computer Graphics},
  title={Enhancing Patient Acceptance of Robotic Ultrasound through
         Conversational Virtual Agent and Immersive Visualizations},
  year={2025}, volume={31}, number={5}, pages={2901-2911},
  doi={10.1109/TVCG.2025.3549181}}
```

#!/usr/bin/env bash
set -euo pipefail

echo "=== [copperstill] Colab Hardware Preflight ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
else
  echo "ERROR: nvidia-smi not found. Select an A100 High-RAM runtime." >&2
  exit 1
fi
free -h
df -h /content

echo "=== [copperstill] Installing Python Dependencies ==="
if command -v uv >/dev/null 2>&1; then
  uv pip install --system -r requirements.txt
else
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q -r requirements.txt
fi

echo "=== [copperstill] Building llama.cpp (CUDA sm_80 for A100) ==="
LLAMA_DIR="${LLAMA_CPP_DIR:-/content/llama.cpp}"
if [ ! -x "${LLAMA_DIR}/build/bin/llama-server" ] || [ ! -x "${LLAMA_DIR}/build/bin/llama-quantize" ]; then
  if [ ! -d "${LLAMA_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
  fi
  cmake "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DLLAMA_CURL=ON
  cmake --build "${LLAMA_DIR}/build" --config Release -j"$(nproc)" \
    --target llama-server llama-quantize llama-cli
else
  echo "llama.cpp binaries already built at ${LLAMA_DIR}/build/bin"
fi

echo "=== [copperstill] Initializing Staging Directory ==="
if [ -d "/content/drive/MyDrive" ]; then
  WORK_DIR="${COPPERSTILL_WORK_DIR:-/content/drive/MyDrive/copperstill_staging}"
  echo "Google Drive detected -> checkpointing to ${WORK_DIR}"
else
  WORK_DIR="${COPPERSTILL_WORK_DIR:-/content/copperstill_work}"
  echo "Drive not mounted -> staging locally at ${WORK_DIR}"
fi
mkdir -p "${WORK_DIR}"/{checkpoints,gguf,results,data,teacher_gguf,logs}
echo "Setup complete. WORK_DIR=${WORK_DIR}"

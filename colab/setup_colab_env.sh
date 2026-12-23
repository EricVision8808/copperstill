#!/usr/bin/env bash
set -euo pipefail

echo "=== [copperstill] Colab Hardware Preflight ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv
else
  echo "ERROR: nvidia-smi not found. Select a G4 or A100 GPU runtime." >&2
  exit 1
fi
CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')"
echo "Detected GPU compute capability: sm_${CUDA_ARCH}"
free -h
df -h /content

echo "=== [copperstill] Installing Python Dependencies ==="
REQ_FILE="requirements.txt"
if python3 -c "import torch; assert torch.cuda.is_available(); print('Preserving preinstalled CUDA torch:', torch.__version__, torch.version.cuda)" 2>/dev/null; then
  grep -Ev '^torch([=<>!~]|$)' requirements.txt > /tmp/reqs_notorch.txt
  REQ_FILE="/tmp/reqs_notorch.txt"
  echo "Filtered out torch from requirements to preserve CUDA-matched build."
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --system -r "${REQ_FILE}"
else
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q -r "${REQ_FILE}"
fi

echo "=== [copperstill] Verifying Qwen3_5ForConditionalGeneration Support ==="
if ! python3 -c "from transformers import Qwen3_5ForConditionalGeneration; print('Qwen3_5ForConditionalGeneration OK')" 2>/dev/null; then
  echo "Upgrading transformers from GitHub main for Qwen3.5 support..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system "git+https://github.com/huggingface/transformers.git"
  else
    python3 -m pip install -q "git+https://github.com/huggingface/transformers.git"
  fi
  python3 -c "import transformers; from transformers import Qwen3_5ForConditionalGeneration; print('transformers', transformers.__version__, 'Qwen3_5ForConditionalGeneration OK')"
fi

echo "=== [copperstill] Building llama.cpp (CUDA sm_${CUDA_ARCH}) ==="
LLAMA_DIR="${LLAMA_CPP_DIR:-/content/llama.cpp}"
if [ ! -x "${LLAMA_DIR}/build/bin/llama-server" ] || [ ! -x "${LLAMA_DIR}/build/bin/llama-quantize" ]; then
  if [ ! -d "${LLAMA_DIR}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
  fi
  cmake "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DLLAMA_CURL=OFF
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

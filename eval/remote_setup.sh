#!/usr/bin/env bash
# Set up a fresh Linux machine for Hush research: system libraries, Python environment and models. Safe to run again.
#   bash eval/remote_setup.sh            # about 4 GB of disk, 5-15 minutes
# No test video is fetched: see "Data and splits" in docs/research/ROUND6.md.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
# libEGL and friends: MediaPipe's face tracker does not start without them.
need=(); command -v ffmpeg >/dev/null || need+=(ffmpeg)
for p in libegl1 libgles2 libgl1; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
[ ${#need[@]} -eq 0 ] || { apt-get update -qq; apt-get install -y -qq "${need[@]}"; }
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q -p .venv/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.15.0+cpu" "torchvision==0.29.2+cpu" "torchaudio==2.11.1+cpu" "numpy==2.5.4" "scipy==1.18.1" "opencv-python==5.1.0.95" \
  "mediapipe==1.4.0" "sentencepiece==0.2.3" "transformers==5.27.1" "accelerate==1.16.0" "pyarrow==26.0.1" "jiwer==4.0.0" \
  "onnx==1.24.0" "onnxruntime==1.32.0" "scikit-image==0.26.0" "matplotlib==3.11.2" "av==19.1.0" "requests" "pytest" "pynput" \
  "pyperclip" "six" "setuptools==78.1.0" "hydra-core"
bash setup_hush.sh
mkdir -p /home/user/data/locks; touch /home/user/data/locks/heavy.lock
.venv/bin/python - <<'PY'
import os, torch
from hush.landmarks import FaceLandmarks68
from hush.recognizer import Recognizer
FaceLandmarks68()
Recognizer(device='cpu', beam=5)
print('ready:', os.cpu_count(), 'CPUs, torch', torch.__version__, ', CUDA', torch.cuda.is_available())
PY

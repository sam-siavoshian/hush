#!/usr/bin/env bash
# Set up a fresh Linux machine for Hush research: Python environment, models, LRS3 test clips. Safe to run again.
#   bash eval/remote_setup.sh            # about 5 GB of disk, 5-15 minutes
# The second half of the LRS3 test set is NOT fetched here on purpose: it is the sealed final exam (docs/research/ROUND6.md).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg; }
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q -p .venv/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.15.0+cpu" "torchvision==0.29.2+cpu" "torchaudio==2.11.1+cpu" "numpy==2.5.4" "scipy==1.18.1" "opencv-python==5.1.0.95" \
  "mediapipe==1.4.0" "sentencepiece==0.2.3" "transformers==5.27.1" "accelerate==1.16.0" "pyarrow==26.0.1" "jiwer==4.0.0" \
  "onnx==1.24.0" "onnxruntime==1.32.0" "scikit-image==0.26.0" "matplotlib==3.11.2" "av==19.1.0" "requests" "pytest" "pynput" \
  "pyperclip" "six" "setuptools==78.1.0" "hydra-core"
bash setup_hush.sh
D=/home/user/data; mkdir -p $D/lrs3test $D/locks; touch $D/locks/heavy.lock
P=$D/lrs3test/p0.parquet
[ -s $P ] || curl -L --fail --retry 4 -o $P https://huggingface.co/datasets/mattymchen/lrs3-test/resolve/main/data/train-00000-of-00002-6d235766a16b101a.parquet
.venv/bin/python - <<'PY'
import os, torch, pyarrow.parquet as pq
n = pq.ParquetFile('/home/user/data/lrs3test/p0.parquet').metadata.num_rows
print('ready:', n, 'LRS3 clips,', os.cpu_count(), 'CPUs, torch', torch.__version__, ', CUDA', torch.cuda.is_available())
PY

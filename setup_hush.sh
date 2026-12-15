#!/usr/bin/env bash
# One-time setup for Hush (macOS / Linux / Windows Git-Bash). Downloads ~1.3 GB of model files.
set -e
cd "$(dirname "$0")"
mkdir -p benchmarks/LRS3/language_models/lm_en_subword benchmarks/LRS3/models/LRS3_V_WER19.1 models/spm
dl() { [ -s "$2" ] || curl -L --fail -o "$2" "$1"; }
HF=https://huggingface.co/Amanvir
dl $HF/lm_en_subword/resolve/main/model.json benchmarks/LRS3/language_models/lm_en_subword/model.json
dl $HF/lm_en_subword/resolve/main/model.pth  benchmarks/LRS3/language_models/lm_en_subword/model.pth
dl $HF/LRS3_V_WER19.1/resolve/main/model.json benchmarks/LRS3/models/LRS3_V_WER19.1/model.json
dl $HF/LRS3_V_WER19.1/resolve/main/model.pth  benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth
dl https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task models/face_landmarker.task
dl https://raw.githubusercontent.com/mpc001/auto_avsr/main/spm/unigram/unigram5000.model models/spm/unigram5000.model
echo "Models ready. Run:  uv run --python 3.12 --with-requirements requirements-hush.txt python -m hush.app"

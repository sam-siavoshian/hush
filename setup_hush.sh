#!/usr/bin/env bash
# One-time setup for Hush (macOS / Linux / Windows Git-Bash). Downloads ~1.3 GB of model files (+1 GB for the optional second model).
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
# Second lip-reading model (Auto-AVSR, trained on 3,291 h). The app uses it with the first one: 23.1% vs 24.7% of
# words wrong on 400 hard sentences. Skip it with HUSH_SINGLE=1 ./setup_hush.sh (the app then uses one model).
if [ -z "$HUSH_SINGLE" ]; then
  M2=benchmarks/LRS3/models/auto_avsr_20.3/vsr_trlrs2lrs3vox2avsp_base.pth
  mkdir -p "$(dirname "$M2")"
  dl https://huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base/resolve/main/vsr_trlrs2lrs3vox2avsp_base.pth "$M2"
  if command -v md5sum >/dev/null; then sum=$(md5sum "$M2" | cut -d' ' -f1); elif command -v md5 >/dev/null; then sum=$(md5 -q "$M2"); fi
  if [ -n "$sum" ] && [ "$sum" != 49f770f2c0d8b8d769347ee47ed1648f ]; then
    echo "Second model download is corrupt or changed (md5 $sum); removed it. The app will use one model."; rm -f "$M2"
  fi
fi
echo "Models ready. Run:  uv run --python 3.12 --with-requirements requirements-hush.txt python -m hush.app"

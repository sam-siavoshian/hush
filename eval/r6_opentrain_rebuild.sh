#!/usr/bin/env bash
# The weights again, from the public videos alone, on a machine set up with eval/remote_setup.sh. Needs about 25 GB of disk, 15 GB of memory
# and 4 CPUs with AMX (without it: right, but much slower). Resumable. Texts are written again by the two recognizers, so the result is close, not equal.
#   OT=/path/to/empty/folder bash eval/r6_opentrain_rebuild.sh VARIANT        # c25, c50 or c25h, as in r6_opentrain_variants.md
# Losses: a held-out clip that did not come back is left out; the "ordinary" set (CREMA-D) is only measured if $OT/crema.npz exists. Neither plays a part in training.
set -euo pipefail; cd "$(dirname "$0")/.."; export OT=${OT:-/home/user/data/ot}; PY=.venv/bin/python; V=$1; L=eval/r6_opentrain_final.jsonl; mkdir -p "$OT/models" "$OT/idx"
$PY -c 'import onnx_asr, faster_whisper' 2>/dev/null || uv pip install -q -p $PY onnx-asr==0.13.0 faster-whisper==1.2.1
Y=$OT/models/yunet.onnx                                                              # face detector, MIT
[ -s "$Y" ] || curl -sSL --fail -o "$Y" https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
sha256sum "$Y" | grep -q ^8f2383e4 || { echo "another face detector file"; exit 1; }
[ -s "$OT/idx/fosdem.json" ] || $PY eval/r6_opentrain_harvest.py index                 # talks and speakers, less the reserved ones
LIST=$L $PY eval/r6_opentrain_share.py install
$PY eval/r6_opentrain_harvest.py run --index fosdem,nasa --segments $L --workers ${WORKERS:-3}
$PY eval/r6_opentrain_harvest.py status
LIST=$L $PY eval/r6_opentrain_share.py compare                                         # a few missing clips (recognizers disagree this time) are normal
LISTED=$L bash eval/r6_opentrain_clear.sh "$V"
$PY eval/r6_opentrain_pack.py --main "runs/${V}_main" --second "runs/${V}_second" --alpha 0.75 --out "$OT/base_adapter.pt"; sha256sum "$OT/base_adapter.pt"

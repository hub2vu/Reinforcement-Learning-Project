#!/usr/bin/env bash
# Send model folders to the car's board - only the folders named, and a list first.
#
#   tools/model_export/send_models.sh <user>@<jetson> <model or group> [...]            lists what would be copied (nothing is sent)
#   tools/model_export/send_models.sh --send <user>@<jetson> <model or group> [...]     copies
#
# <model>: a folder under models/ with spec.yaml, e.g. camera/convnext_aug8.  <group>: a folder of such folders, e.g. camera
# (all its models). Copies {spec.yaml, policy.onnx, guard.onnx, check.npz} to the same place under ~/clean_ws/models/ on the
# board. Nothing else there is touched and nothing is deleted (a TensorRT engine the board built stays in trt_cache).
# On the board the model is named by its path: model:=camera/convnext_aug8.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../models"
SEND=0
[ "${1:-}" = "--send" ] && { SEND=1; shift; }
[ $# -ge 2 ] || { sed -n 2,11p "$0"; exit 2; }
TARGET=$1; shift
MODELS=()
for given in "$@"; do
  given=${given%/}
  if [ -f "$given/spec.yaml" ]; then MODELS+=("$given")
  elif [ -d "$given" ]; then
    found=0
    for spec in "$given"/*/spec.yaml; do [ -f "$spec" ] && { MODELS+=("$(dirname "$spec")"); found=1; }; done
    [ $found = 1 ] || { echo "[send] models/$given holds no model"; exit 1; }
  else echo "[send] no models/$given"; exit 1; fi
done
for name in "${MODELS[@]}"; do
  for file in policy.onnx guard.onnx check.npz; do
    [ -f "$name/$file" ] || { echo "[send] models/$name/$file is missing: export the model first"; exit 1; }
  done
done
for name in "${MODELS[@]}"; do
  if [ $SEND = 1 ]; then
    echo "[send] $name -> $TARGET:clean_ws/models/$name/"
    rsync -aR --itemize-changes --exclude trt_cache "./$name/" "$TARGET:clean_ws/models/"
  else
    echo "[send] would copy $name ($(du -sh "$name" | cut -f1)) -> $TARGET:clean_ws/models/$name/"
    rsync -aRn --itemize-changes --exclude trt_cache "./$name/" "$TARGET:clean_ws/models/"
  fi
done
[ $SEND = 1 ] && echo "[send] done. On the board: ./run_clean.sh car bench --model <group>/<model> --providers TensorrtExecutionProvider CUDAExecutionProvider CPUExecutionProvider" \
              || echo "[send] nothing was sent. Add --send to copy."

#!/usr/bin/env bash
# Завантаження попередньо навчених моделей у каталог models/
# (потрібне лише тоді, коли каталог models/ порожній або пошкоджений).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

get() {
  local url="$1" out="$2" md5="$3"
  if [ -f "$out" ] && [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ]; then
    echo "OK   $out"; return
  fi
  echo "GET  $out"
  curl -fL --retry 3 -o "$out" "$url"
  [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ] || { echo "MD5 mismatch: $out" >&2; exit 1; }
}

get "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite" \
    models/selfie_multiclass.tflite 6ca6a40d84bcb910420a1a43a295100a
get "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" \
    models/pose_landmarker_full.task 5a9ad88919b2231d02b1fdf4a54090ec
get "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model_int8.onnx" \
    models/dinov2_small_int8.onnx 70279b6f33ef8a85966ef8f8493a3f2b
echo "Моделі готові."

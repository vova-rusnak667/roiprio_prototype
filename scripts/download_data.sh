#!/usr/bin/env bash
# Завантаження вихідних наборів даних для відтворення експериментів:
#   data/fuseg/{train,validation}/{images,labels} – Foot Ulcer Segmentation Challenge (FUSeg);
#   data/atr/atr0.parquet                         – перша частина Human Parsing Dataset (ATR).
# Обсяг завантаження близько 650 МБ.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/fuseg data/atr

if [ ! -d data/fuseg/train/images ]; then
  tmp=$(mktemp -d)
  git clone -q --depth 1 --filter=blob:none --sparse \
      https://github.com/uwm-bigdata/wound-segmentation.git "$tmp/ws"
  (cd "$tmp/ws" && git sparse-checkout set \
      "data/Foot Ulcer Segmentation Challenge/train" \
      "data/Foot Ulcer Segmentation Challenge/validation")
  cp -r "$tmp/ws/data/Foot Ulcer Segmentation Challenge/train" data/fuseg/
  cp -r "$tmp/ws/data/Foot Ulcer Segmentation Challenge/validation" data/fuseg/
  rm -rf "$tmp"
  # В експериментах роботи використано 809 кадрів навчальної частини (без 0814.png);
  # вилучення кадру відтворює той самий перелік фрагментів ран.
  rm -f data/fuseg/train/images/0814.png data/fuseg/train/labels/0814.png
fi
echo "FUSeg: $(ls data/fuseg/train/images | wc -l) навчальних, $(ls data/fuseg/validation/images | wc -l) валідаційних кадрів"

ATR=data/atr/atr0.parquet
MD5=98568e21bac9991e87f1b20f3ee1a5a8
if [ ! -f "$ATR" ] || [ "$(md5sum "$ATR" | cut -d' ' -f1)" != "$MD5" ]; then
  curl -fL --retry 3 -o "$ATR" \
      "https://huggingface.co/api/datasets/mattmdjaga/human_parsing_dataset/parquet/default/train/0.parquet"
  [ "$(md5sum "$ATR" | cut -d' ' -f1)" = "$MD5" ] || { echo "MD5 mismatch: $ATR" >&2; exit 1; }
fi
echo "ATR: $ATR"

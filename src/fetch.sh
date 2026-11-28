#!/usr/bin/env bash
set -euo pipefail
data_root="${DATA_ROOT:-data}"
mkdir -p "$data_root"
assets=https://github.com/ultralytics/assets/releases/download
for split in train val; do
    stem="VisDrone2019-DET-$split"
    archive="$data_root/$split.zip"
    if [[ ! -d "$data_root/$stem/images" || ! -d "$data_root/$stem/annotations" ]]; then
        curl -fL --retry 2 "$assets/v0.0.0/$stem.zip" -o "$archive.part"
        mv "$archive.part" "$archive"
        unzip -qo "$archive" -d "$data_root"
    fi
done
if [[ ! -s "$data_root/yolov8n.pt" ]]; then
    curl -fL --retry 2 "$assets/v8.3.0/yolov8n.pt" -o "$data_root/yolov8n.pt.part"
    mv "$data_root/yolov8n.pt.part" "$data_root/yolov8n.pt"
fi

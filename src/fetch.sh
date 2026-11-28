#!/usr/bin/env bash
set -euo pipefail
data_root="${DATA_ROOT:-data}"
mkdir -p "$data_root"
assets=https://github.com/ultralytics/assets/releases/download
complete_split() {
    local path="$1" expected="$2"
    [[ -d "$path/images" && -d "$path/annotations" ]] || return 1
    if [[ "${P09_REQUIRE_FULL_DATASET:-0}" != 1 ]]; then return 0; fi
    [[ "$(find "$path/images" -maxdepth 1 -name '*.jpg' -printf . | wc -c)" == "$expected" ]] &&
        [[ "$(find "$path/annotations" -maxdepth 1 -name '*.txt' -printf . | wc -c)" == "$expected" ]]
}
for split in train val; do
    stem="VisDrone2019-DET-$split"
    archive="$data_root/$split.zip"
    expected=6471
    if [[ "$split" == val ]]; then expected=548; fi
    if ! complete_split "$data_root/$stem" "$expected"; then
        if [[ ! -s "$archive" ]]; then
            curl -fL --retry 2 "$assets/v0.0.0/$stem.zip" -o "$archive.part"
            mv "$archive.part" "$archive"
        fi
        staging="$(mktemp -d "$data_root/.extract-$split.XXXXXX")"
        if ! unzip -qo "$archive" -d "$staging" || ! complete_split "$staging/$stem" "$expected"; then
            mv "$archive" "$staging/invalid.zip"
            echo "Invalid VisDrone archive preserved in $staging. Rerun to download a fresh copy." >&2
            exit 1
        fi
        if [[ -e "$data_root/$stem" ]]; then
            mv "$data_root/$stem" "$staging/previous"
        fi
        mv "$staging/$stem" "$data_root/$stem"
        if [[ ! -e "$staging/previous" ]]; then rmdir "$staging"; fi
    fi
done
if [[ ! -s "$data_root/yolov8n.pt" ]]; then
    curl -fL --retry 2 "$assets/v8.3.0/yolov8n.pt" -o "$data_root/yolov8n.pt.part"
    mv "$data_root/yolov8n.pt.part" "$data_root/yolov8n.pt"
fi

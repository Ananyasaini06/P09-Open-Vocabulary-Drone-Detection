#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
data_root="${DATA_ROOT:-data}"
output="${RUN_DIR:-runs/p09}"
device="${DEVICE:-cpu}"
python_bin="${PYTHON:-python}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PWD/data/ultralytics}"
export HF_HOME="${HF_HOME:-$PWD/data/huggingface}"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/data/matplotlib}"
mkdir -p "$output"
bash src/fetch.sh
"$python_bin" -VV | tee "$output/environment.log"
"$python_bin" -m pip freeze >> "$output/environment.log"
if [[ "${1:-}" == "--replay" ]]; then
    cp results/setup.json "$output/setup.json"
    for prediction in results/predictions/*.json.gz; do
        target="$(basename "$prediction" .gz)"
        gzip -dc "$prediction" > "$output/$target"
    done
    bash src/evaluate_all.sh
    exit
fi
common=(--data-root "$data_root" --output "$output")
"$python_bin" src/prepare.py --data-root "$data_root" --output "$output/setup.json" | tee "$output/setup.log"
"$python_bin" src/train.py "${common[@]}" --device "$device" 2>&1 | tee "$output/train.log"
for target in held_out:yolo held_out:A development:A development:B development:C ablation:B ablation:C; do
    split="${target%:*}"
    method="${target#*:}"
    "$python_bin" src/infer.py "${common[@]}" --device "$device" --split "$split" --method "$method" 2>&1 | tee "$output/${split}_${method}.log"
done
bash src/evaluate_all.sh

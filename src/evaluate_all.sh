#!/usr/bin/env bash
set -euo pipefail
data_root="${DATA_ROOT:-data}"
output="${RUN_DIR:-runs/p09}"
python_bin="${PYTHON:-python}"
common=(--data-root "$data_root" --output "$output")
for split in held_out development ablation; do
    methods=(A B C)
    if [[ "$split" == held_out ]]; then methods=(yolo A); fi
    "$python_bin" src/evaluate.py "${common[@]}" --split "$split" --methods "${methods[@]}" 2>&1 | tee "$output/${split}_metrics.log"
done
"$python_bin" src/failures.py "${common[@]}" 2>&1 | tee "$output/failures.log"
"$python_bin" src/prompt_study.py "$output"
"$python_bin" src/figures.py "$output"

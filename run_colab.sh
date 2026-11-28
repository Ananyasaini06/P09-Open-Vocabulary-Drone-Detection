#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${RUN_DIR:?Set RUN_DIR to the Drive run folder}"
: "${P09_WORK:?Set P09_WORK to local runtime storage}"
export DATA_ROOT="${DATA_ROOT:-$P09_WORK/data}"
export P09_CONFIG="$PWD/configs/colab_t4.json"
export P09_DINO_PATH="$RUN_DIR/models/grounding-dino-tiny"
export YOLO_CONFIG_DIR="$P09_WORK/ultralytics"
export MPLCONFIGDIR="$P09_WORK/matplotlib"
export HF_HOME="$P09_WORK/huggingface"
export PYTHONUNBUFFERED=1
python="${PYTHON:-python}"
mkdir -p "$RUN_DIR/logs" "$P09_WORK"
"$python" -c 'import torch; assert torch.cuda.is_available(), "Select a Colab GPU runtime"; name = torch.cuda.get_device_name(0); assert "T4" in name, f"Select T4 GPU, found {name}"; print(name)'
commit="$(git rev-parse HEAD)"
if [[ -f "$RUN_DIR/source_commit.txt" ]]; then
    [[ "$(cat "$RUN_DIR/source_commit.txt")" == "$commit" ]] || { echo "Existing run uses a different Git commit"; exit 1; }
else
    printf '%s\n' "$commit" > "$RUN_DIR/source_commit.txt"
fi
cp "$P09_CONFIG" "$RUN_DIR/config.json"
nvidia-smi > "$RUN_DIR/logs/gpu.log"
"$python" -m pip freeze > "$RUN_DIR/logs/packages.log"
bash src/fetch.sh
common=(--data-root "$DATA_ROOT" --output "$RUN_DIR")
"$python" src/prepare.py --data-root "$DATA_ROOT" --output "$RUN_DIR/setup.json" | tee "$RUN_DIR/logs/splits.log"
"$python" src/audit.py "${common[@]}" | tee "$RUN_DIR/logs/annotation_audit.log"
"$python" src/stage_dino.py "$P09_DINO_PATH"
train=("$python" src/train_gpu.py "${common[@]}" --work "$P09_WORK/train")
training_log="$RUN_DIR/logs/training.log"
batch_override="$RUN_DIR/training/batch_override.txt"
if "${train[@]}" 2>&1 | tee -a "$training_log"; then
    :
else
    status=("${PIPESTATUS[@]}")
    if [[ "${status[0]}" != 42 || "${status[1]}" != 0 || -e "$batch_override" ]]; then
        exit 1
    fi
    printf '8\n' > "$batch_override.tmp"
    mv "$batch_override.tmp" "$batch_override"
    echo "CUDA ran out of memory at batch 16. Retrying at batch 8." | tee -a "$training_log"
    "${train[@]}" 2>&1 | tee -a "$training_log"
fi

probe="$RUN_DIR/development_A_224.json"
for split in development held_out; do
    if [[ "$split" == held_out ]]; then
        if [[ ! -s "$probe" ]]; then
            "$python" src/infer.py "${common[@]}" --device cuda:0 --split development --method A \
                --dino-size 224 392 --prediction-file "$probe" | tee "$RUN_DIR/logs/resolution_probe.log"
        fi
        "$python" src/calibrate.py "${common[@]}" | tee "$RUN_DIR/logs/calibration.log"
    fi
    for method in yolo A B C; do
        if [[ ! -s "$RUN_DIR/${split}_${method}.json" ]]; then
            "$python" src/infer.py "${common[@]}" --device cuda:0 --split "$split" --method "$method" 2>&1 | tee "$RUN_DIR/logs/${split}_${method}.log"
        fi
    done
done
for split in development held_out; do
    extra=()
    if [[ "$split" == development ]]; then extra=(--probe "$probe"); fi
    "$python" src/evaluate.py "${common[@]}" --thresholds "$RUN_DIR/thresholds.json" --split "$split" \
        "${extra[@]}" --methods yolo A B C | tee "$RUN_DIR/logs/${split}_metrics.log"
done
"$python" src/prompt_study.py "$RUN_DIR"
"$python" src/figures.py "$RUN_DIR"
"$python" src/failures.py "${common[@]}" --thresholds "$RUN_DIR/thresholds.json" | tee "$RUN_DIR/logs/failures.log"
printf "%s\n" "$commit" > "$RUN_DIR/completed.txt"

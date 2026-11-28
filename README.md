# P09 · Evaluating Open-Vocabulary Object Detection in Aerial Imagery

UCS532 project comparing zero-shot GroundingDINO Tiny with YOLOv8n fine-tuned on VisDrone-DET. We measure transfer to aerial imagery and test how prompt wording changes class-wise average precision.

## Reproduce the comparison

Use Python 3.12, Bash, curl, and unzip. From the repository root, install the pinned dependencies and run the experiment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
bash run_all.sh
```

The script downloads the official train and validation archives from the Ultralytics mirror, checks the source layout, downloads YOLOv8n initialization, fine-tunes the model, and runs the shared evaluator. Transformers loads the pinned GroundingDINO snapshot. Allow at least 7 GB of free space for Python, data, weights, and outputs. To use pre-staged data, set `DATA_ROOT` to a directory containing the extracted VisDrone archives and optional local checkpoints. Set `DEVICE=cuda:0` on a configured CUDA host. Use `RUN_DIR` for a separate output directory. The checked run used CPU.

- [VisDrone official dataset and split links](https://github.com/VisDrone/VisDrone-Dataset)
- [Ultralytics VisDrone mirror reference](https://github.com/ultralytics/ultralytics/blob/v8.3.163/ultralytics/cfg/datasets/VisDrone.yaml)
- [GroundingDINO Tiny pinned snapshot](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)
- [COCO-pretrained YOLOv8n initialization](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)

## Protocol

Seed 532 selects 240 training images from official train and 30 development plus 200 held-out images from official validation. Both models receive the same held-out image IDs. Training uses 640-pixel inputs, two completed epochs on the predeclared three-epoch schedule and development checkpoint selection. GroundingDINO uses a 224-pixel target short edge and a 392-pixel long-edge cap, with CPU bfloat16 autocast. The example car prompts are `car`, `a photo of a car`, and `a car seen from a drone view`. Development AP selects the class-wise extreme prompts for held-out comparison. All three formats are scored on all 30 development images and on the same 60-image subset of held-out. The 200-image main table compares class-name GroundingDINO and YOLOv8n.

We report COCO-style AP with the ten VisDrone category IDs. Category 0 and unscored boxes of the ten categories become class-independent crowd regions. Category 11 is excluded. The metric records mAP@0.50, mAP@0.50:0.95 and class-wise AP@0.50 with instance counts. Treat these as shared subset results because the ignored-region implementation differs from the official VisDrone devkit. Precision and recall are micro-averaged at score 0.25 and IoU 0.50. The score floor is 0.001 and the maximum is 300 predictions per image. Timing includes preprocessing and postprocessing, excluding decoding and model loading.

## Hardware and results

CPU-only AMD EPYC 9V74 host with a two-core quota. Training used the checkpoint after the second complete epoch (502.355 seconds according to the trainer CSV). The original run was stopped during epoch 3. The script preserves the original schedule and stops after saving epoch 2. No third-epoch metrics are used.

| Detector | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | ms/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 3.22% | 1.86% | 92.31% | 0.09% | 47 |
| GroundingDINO A | 4.88% | 2.12% | 36.41% | 15.79% | 988 |

Results, version information and provenance logs are in `results/`. The main results are computed from the raw detector outputs by the shared evaluator. With the same dataset, `bash run_all.sh --replay` recreates the tables and figures from the committed prediction logs without retraining or running inference.

## Outputs

- `runs/p09/setup.json` stores IDs and all prompt strings.
- `runs/p09/held_out_main.csv` and `held_out_classes.csv` contain the main experiments.
- `runs/p09/development_main.csv`, `development_classes.csv`, `ablation_main.csv` and `prompt_study.csv` contain the ablation.
- `runs/p09/failure_counts.csv`, `failure_examples.csv` and `failure_examples.png` contain box-level diagnostics.
- Run `python src/check_evaluation.py` for an ignored-region and duplicate-matching smoke test.

## Offline viva demo

Place the pinned GroundingDINO tokenizer, processor, config and `model.safetensors` under `data/grounding-dino-tiny/`. Use the YOLO best weight produced by the experiment. With dependencies installed, run:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python src/demo.py /path/to/local-image.jpg
```

The script writes a side-by-side image to `runs/demo.jpg`. Keep the dataset, model weights, and any identifiable imagery outside GitHub.

## Credits and AI assistance

- The VisDrone team provided the dataset and annotations. [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset)
- IDEA Research provided the GroundingDINO detector and checkpoint. [GroundingDINO implementation](https://github.com/IDEA-Research/GroundingDINO)
- Hugging Face provided the GroundingDINO model and processing APIs used here. [Transformers](https://github.com/huggingface/transformers)
- Ultralytics provided the YOLOv8n training, preprocessing, prediction, and initialization. [YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- COCO API contributors provided the matching and AP implementation. [COCO API](https://github.com/cocodataset/cocoapi)
- The CVPR author kit supplied the report formatting. [CVPR author kit](https://github.com/cvpr-org/author-kit)
- OpenAI Codex assisted with planning, implementation, testing, experiment execution, analysis, and drafting documentation, report and slides. The contribution statement requires the students' review and signatures.

## T4 experiment

[Open the current notebook in Colab](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb). Choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**, and approve Drive mounting. The notebook clones this repository. It runs `run_colab.sh` and stores the run under `MyDrive/P09/runs/t4-v2`. The published CPU run remains available via `bash run_all.sh --replay`. See [the measured baseline audit](results/audit/README.md).

For Python 3.13, setup uses `requirements-colab.txt` and reuses Colab’s installed PyTorch and torchvision when both pass a CUDA NMS check. It uses Colab’s existing Python interpreter directly and stops before pip if CUDA or the T4 check fails. The setup cell prints the GPU and package versions and writes the complete output to `logs/setup-*.log` in the Drive run. Existing runs still check out their recorded training commit after setup.

The GPU recipe fixes seed 532, trains YOLOv8n on 2,000 images at 640 pixels for up to 40 epochs with patience 10 and batch 16, and uses 80 development images for checkpoint and score-threshold selection. The same previously recorded 200 held-out images are reserved for all four detector/prompt rows. The score floor is 0.001 and the export cap is 500 per image. Micro precision and recall use method-specific thresholds chosen by maximum development F1 at IoU 0.50. AP uses the complete saved ranked predictions. Inference latency excludes file decoding and model load and includes preprocessing, inference, postprocessing and transfer of predictions. GroundingDINO uses the pinned Tiny checkpoint at 800/1333 with a 224/392 development resolution probe. No T4 metrics are published until a completed run produces them.

If CUDA runs out of memory, training retries once at batch 8 and records that setting for future resumes. The final recipe uses a new run folder, so previous `t4-v1` checkpoints keep their original settings. On disconnect, run all again using the same run name. The workflow checks out the previous run's commit and restores the last complete epoch, including its optimizer, best checkpoint, epoch table and early-stopping state. Data is staged on the runtime disk. Drive holds weights, the pinned processor, predictions, audit and inference logs, configuration, and tables. The current epoch may repeat after a disconnect. Exact augmentation RNG continuity across runtimes is not guaranteed.

For an offline demo, download `config.json`, `thresholds.json`, `training/yolov8n/weights/best.pt`, and the full `models/grounding-dino-tiny/` folder from the Drive run. Install requirements while online, then use the following command from the repository root. Set `run` to your downloaded run directory.

```bash
run=/path/to/downloaded/run
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 P09_CONFIG="$run/config.json" \
  P09_DINO_PATH="$run/models/grounding-dino-tiny" \
  python src/demo.py drone.jpg --weights "$run/training/yolov8n/weights/best.pt" \
  --thresholds "$run/thresholds.json" --output demo.jpg
```

The T4 notebook and audit changes were implemented with OpenAI Codex assistance. Keep model files and the dataset in Drive or local storage. Only share measured tables, figures without identifying imagery, prediction logs, and configuration from the run.

### Completed T4 results and downloadable model files

The [verified t4-v2 results](results/t4-v2/README.md) cover all four detector/prompt rows on the archived 200 held-out images, including both per-class AP tables and the log-derived 40-epoch training curve.

Download the following files from `MyDrive/P09/runs/t4-v2/` to a local folder and keep their relative paths:

- `config.json`
- `training/yolov8n/weights/best.pt` and optionally `last.pt` for the final epoch snapshot
- `models/grounding-dino-tiny/` including `model.safetensors`, config, tokenizer and processor files. The matching public checkpoint revision is linked above.

Install the model dependencies from `requirements.txt` and the UI dependencies from `requirements-demo.txt` while online. Then start the local comparison interface:

```bash
python -m pip install -r requirements-demo.txt
python src/gradio_demo.py --run-dir /path/to/downloaded/t4-v2
```

Open the localhost link printed by Gradio. Upload an image, set a common score cutoff, and select **Compare models**. The interface shows rendered detections, counts, and milliseconds per model. After installation it uses local weights and serves the interface on loopback with sharing and analytics disabled. Add `--device cuda:0` when a compatible CUDA runtime is available.

### Viva launch options

For offline Windows setup and the one-cell Colab live demo, see the [viva instructions](demo/README.md). Both launch paths use the saved `t4-v2` models and the included licensed aerial samples.

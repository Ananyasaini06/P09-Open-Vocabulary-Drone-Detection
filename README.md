# P09 — Evaluating Open-Vocabulary Object Detection in Aerial Imagery

**UCS532 Computer Vision**

Ananya Saini — 1024030146 · Shambhavi Chaudhary — 1024030885

## Research question

How well does a pretrained open-vocabulary detector transfer to drone imagery, and how much does the wording of its prompts affect detection? We compare zero-shot GroundingDINO Tiny with a closed-set YOLOv8n fine-tuned on VisDrone-DET. Both see the same held-out images and are evaluated on the same ten categories. The experiment measures detection accuracy and inference time, then examines prompt sensitivity and class-specific errors.

## Dataset and method

We used the official VisDrone2019-DET training and validation releases. Seed **532** fixes subset selection and is recorded in the configuration and run logs. The manifest lists the exact image IDs and prompt strings. [VisDrone dataset and downloads](https://github.com/VisDrone/VisDrone-Dataset) · [Frozen split manifest](results/t4-v2/setup.json)

| Split | Source | Images | Purpose |
| --- | --- | ---: | --- |
| Training | Official train | 2,000 | Fine-tune YOLOv8n |
| Development | Official validation | 80 | Checkpoint selection, confidence calibration, and resolution probe |
| Held-out validation | Official validation | 200 | Evaluate YOLOv8n and all three GroundingDINO prompt formats |

Development and held-out IDs are disjoint. The held-out set reuses the 200 IDs from the earlier CPU pilot.

- **YOLOv8n:** COCO-pretrained initialization, 640-pixel input, batch 16, and early-stopping patience 10. The Tesla T4 run completed all 40 epochs and selected epoch 40. The trainer logged 1,898.28 seconds (31.6 minutes) through the final epoch. The CSV records the epoch-by-epoch losses and development metrics. [Training history CSV](results/t4-v2/training_epochs.csv)
- **GroundingDINO Tiny:** Frozen pretrained weights with an 800-pixel target short edge and 1,333-pixel long-edge cap. The development-only resolution probe for prompt A measured 5.69% mAP50 at 224/392 and 20.95% at 800/1333. [Development results](results/t4-v2/development_main.csv) · [Run configuration](results/t4-v2/config.json)
- **Evaluation:** The shared COCO-style evaluator uses the ten VisDrone classes and handles ignored regions as class-independent crowd regions. AP uses ranked predictions with a 0.001 export floor and up to 500 detections per image. Micro precision and recall use IoU 0.50 and method-specific confidence thresholds selected by development F1. Latency includes preprocessing, inference, postprocessing, and prediction transfer. It excludes image decoding and model loading. [Evaluator](src/evaluate.py) · [Thresholds](results/t4-v2/thresholds.json)

## Experimental results

All rows use the same 200 held-out images on the Tesla T4. [Held-out results CSV](results/t4-v2/held_out_main.csv)

| Method | mAP50 | mAP50–95 | Precision | Recall | ms/image | Confidence cutoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 22.41% | 12.54% | 56.29% | 39.12% | 23.9 | 0.15 |
| GroundingDINO A | 18.73% | 11.75% | 50.25% | 34.05% | 659.2 | 0.2 |
| GroundingDINO B | 7.83% | 4.04% | 21.68% | 17.92% | 684.4 | 0.03 |
| GroundingDINO C | 8.84% | 4.26% | 28.12% | 17.58% | 692.2 | 0.15 |

YOLOv8n led GroundingDINO A by 3.68 percentage points on mAP50. GroundingDINO A was the strongest zero-shot configuration and took longer per image.

### Prompt ablation

We used the same checkpoint, resize, and held-out images for all three prompt formats. For the car class, A uses `car`, B uses `a photo of a car`, and C uses `a car seen from a drone view`. Plain class names achieved the highest overall mAP50. Both longer phrases reduced overall AP, although individual classes sometimes benefited. [Prompt study CSV](results/t4-v2/prompt_study.csv)

![Held-out comparison of the three GroundingDINO prompt formats](results/t4-v2/prompt_ap.png)

### Per-class performance and failure analysis

Values below are AP50. [Per-class AP50 CSV](results/t4-v2/held_out_classes.csv) · [Per-class AP50–95 CSV](results/t4-v2/held_out_classes_ap50_95.csv)

| Class | Instances | YOLOv8n | DINO A | DINO B | DINO C |
| --- | ---: | ---: | ---: | ---: | ---: |
| pedestrian | 2,955 | 25.14% | 25.31% | 8.16% | 8.74% |
| people | 2,043 | 15.97% | 13.64% | 0.03% | 0.00% |
| bicycle | 422 | 3.47% | 11.17% | 2.22% | 3.29% |
| car | 5,027 | 68.27% | 69.38% | 31.81% | 38.53% |
| van | 777 | 18.01% | 14.37% | 6.90% | 8.64% |
| truck | 279 | 15.95% | 17.65% | 8.65% | 8.87% |
| tricycle | 395 | 14.63% | 12.70% | 2.98% | 2.80% |
| awning-tricycle | 225 | 6.97% | 0.78% | 0.07% | 1.17% |
| bus | 73 | 30.57% | 22.27% | 17.47% | 16.25% |
| motor | 1,918 | 25.12% | 0.02% | 0.06% | 0.13% |

![Per-class AP50 on the 200 held-out VisDrone images](results/t4-v2/per_class_ap.png)

Cars achieved the highest AP50 for both YOLOv8n and GroundingDINO A. YOLOv8n struggled with bicycles (3.47% AP50), and GroundingDINO A struggled with motor instances (0.02%). The overlap audit found that a bicycle prediction was the best overlap for 516 of 1,918 motor targets, while 1,111 had no qualifying overlap. This diagnostic uses the best overlapping box per target. AP uses class-aware one-to-one matching. [Error audit](results/t4-v2/README.md#error-audit) · [Failure counts](results/t4-v2/failure_counts.csv)

## Reproducibility and Google Colab

**Primary T4 workflow.** Open the notebook, select **Runtime → Change runtime type → T4 GPU**, then run the experiment cells through **3. Train, calibrate, and evaluate** and authorize the Drive mount. The notebook uses Colab's CUDA-enabled PyTorch and installs the dependencies listed in `requirements-colab.txt`. It invokes `bash run_colab.sh` with `RUN_DIR` pointing to Drive and `P09_WORK` pointing to local runtime storage. For a fresh reproduction, use a new `run_name` in the first setup cell, then check out the recorded source commit in the cloned repository after that cell and before dependency setup. The existing completed `t4-v2` folder is reused. An incomplete compatible run can resume from its last saved epoch. [Open in Colab](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb) · [T4 script](run_colab.sh) · [Colab dependencies](requirements-colab.txt) · [Recorded source commit](results/t4-v2/source_commit.txt)

The original predictions, environment logs, and checkpoints are stored under `MyDrive/P09/runs/t4-v2/`. With the saved predictions, manifest, thresholds, and extracted validation data, the held-out tables can be recomputed without inference or training. The replay command and artifact notes are in the run documentation. [T4 replay instructions](results/t4-v2/README.md#error-audit)

**Earlier CPU pilot.** With Python 3.12, Bash, curl, and unzip, install the dependencies and run the pilot from the repository root. The replay variant uses committed CPU prediction logs with the VisDrone annotations. Both commands use the pilot protocol. [Requirements](requirements.txt) · [Pilot script](run_all.sh) · [CPU results](results/README.md)

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
bash run_all.sh
# Replay the CPU pilot from its prediction logs
bash run_all.sh --replay
```

## Gradio demos

- **Colab live demo:** Open the demo section, run **1. Prepare demo** once per runtime, and allow the Drive mount. After **Demo ready**, run **2. Show demo** to open the embedded interface. Use **Show demo** alone to reopen it during the same session. [Open demo cells in Colab](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb#scrollTo=P09PrepareDemo)
- **Windows offline demo:** While online, extract the repository and run `windows/setup.bat`. Download the run configuration, YOLOv8n `best.pt`, and the complete GroundingDINO directory with its processor and tokenizer. Preserve the paths in the demo guide, then double-click `windows/launch.bat`. The launcher uses CUDA when available and falls back to CPU. [Windows setup and Drive download links](demo/README.md)

Both interfaces accept a sample or uploaded image and show side-by-side boxes, confidence scores, counts, and per-image timings. The benchmark section displays the fixed validation results. [Demo interface screenshot](demo/proxy-detections.png) · [Sample licenses](demo/samples/README.md)

## Limitations

The benchmark covers a subset of one drone dataset and ten known classes. It does not measure performance on unseen categories or other aerial domains. The closed-set detector had access to VisDrone labels during training. The shared ignore handling differs from the official VisDrone devkit, so these scores are best used for comparisons within this experiment. The demo latency depends on the device and input image.

## Individual contributions

- **Ananya Saini (1024030146):** Coordinated the project, made experiment decisions, ran the Colab GPU training, reviewed results, and tested the Gradio demonstration.
- **Shambhavi Chaudhary (1024030885):** Individual contributions pending team confirmation.

## Credits and AI Assistance

- VisDrone team for the dataset and annotations. Ultralytics provided the dataset mirror, YOLOv8n implementation and COCO-pretrained initialization. [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) · [Mirror configuration](https://github.com/ultralytics/ultralytics/blob/v8.3.163/ultralytics/cfg/datasets/VisDrone.yaml) · [YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/) · [Initialization weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)
- IDEA Research for GroundingDINO and the pretrained Tiny checkpoint. Hugging Face Transformers provided the model and processor APIs. [GroundingDINO paper](https://arxiv.org/abs/2303.05499) · [Implementation](https://github.com/IDEA-Research/GroundingDINO) · [Pinned checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [Transformers](https://github.com/huggingface/transformers)
- PyTorch and torchvision support training and inference, pycocotools supplies COCO evaluation, NumPy and Pillow support data and image processing, Matplotlib generates the plots, and Gradio serves the demo. OpenCV, pandas, and PyYAML are supporting dependencies listed in the environment files. [PyTorch](https://pytorch.org/) · [Torchvision](https://github.com/pytorch/vision) · [COCO API](https://github.com/cocodataset/cocoapi) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [Matplotlib](https://matplotlib.org/) · [Gradio](https://www.gradio.app/)
- The demo uses credited Wikimedia Commons sample photos, and the report uses the CVPR author kit. [Photo credits](demo/samples/README.md) · [CVPR author kit](https://github.com/cvpr-org/author-kit)

OpenAI Codex assisted with experiment planning, code and demo implementation, testing and troubleshooting, results verification, and drafting project documentation.

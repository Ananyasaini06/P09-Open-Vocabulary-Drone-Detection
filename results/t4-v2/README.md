# Colab T4 run t4-v2

The completed run used a Tesla T4, 2,000 VisDrone training images, batch 16, image size 640 and seed 532. The trainer log, epoch CSV and final resume state agree on 40 completed epochs. The best checkpoint was selected at epoch 40. Drive's best.pt and last.pt had the same SHA-256, `d8dfea22ca56c647bf2537f8b59c23b5f9d053ee42c3a2c8c01ea62051b8228d`. The training source commit and configuration are recorded here.

## Held-out results

| Method | mAP50 | mAP50–95 | Precision | Recall | ms/image |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 22.41% | 12.54% | 56.29% | 39.12% | 23.9 |
| GroundingDINO A · class names | 18.73% | 11.75% | 50.25% | 34.05% | 659.2 |
| GroundingDINO B · photo phrase | 7.83% | 4.04% | 21.68% | 17.92% | 684.4 |
| GroundingDINO C · drone-view phrase | 8.84% | 4.26% | 28.12% | 17.58% | 692.2 |

The four methods used the same ordered 200 held-out IDs from the CPU comparison. YOLOv8n gained 19.19 percentage points over the CPU baseline and GroundingDINO A gained 13.85 points. The comparisons reflect a larger YOLO training budget, larger GroundingDINO input size, and other run settings including the detection export cap. Within the T4 development split, GroundingDINO A rose from 5.69% to 20.95% mAP50 when only the resize setting changed from 224/392 to 800/1333.

Precision and recall use the method-specific cutoffs selected on the 80-image development set. AP uses ranked predictions. The Ultralytics training CSV uses its own development-set evaluator. Use the held-out CSVs for the shared evaluator scores.

## Error audit

All three held-out metric tables were recomputed from the four prediction files and the VisDrone annotations and matched the saved values within floating-point tolerance. GroundingDINO A achieved 0.0164% AP50 for motor. A class-agnostic overlap audit at score 0.20 found that 516 of 1,918 motor targets had a bicycle prediction as their best overlap at IoU ≥0.50. Another 1,111 had no prediction at that overlap. YOLOv8n bicycle AP50 was 3.47%. At score 0.15, 342 of 422 bicycle targets had no overlap at IoU ≥0.50 and 30 best matched a motor prediction. These counts describe the highest-overlap box per target and differ from class-aware one-to-one AP matching.

The prediction files and original logs are in the Drive run. Given the Drive-held predictions, extracted dataset and matching checkout, replay the held-out tables into a local scratch directory:

```bash
P09_CONFIG=results/t4-v2/config.json python src/evaluate.py \
  --data-root data --output /path/to/local-run-copy --split held_out \
  --thresholds /path/to/local-run-copy/thresholds.json --methods yolo A B C
```

Both downloaded Drive YOLO checkpoints loaded locally. The local Linux Gradio verification used Drive's best.pt and processor files with a locally staged copy of the pinned public GroundingDINO checkpoint. The Drive run also saved a demo image after both models ran on Colab.

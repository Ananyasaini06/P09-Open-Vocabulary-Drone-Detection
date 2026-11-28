# Recorded run

The shared comparison uses 200 official validation images. The prompt sweep uses 30 development images and a disjoint-from-development 60-image held-out slice. All three prompt formats share that slice. GroundingDINO A predictions for the 60-image slice are selected from the 200-image pass. Its ablation timing column therefore reuses the main-run latency.

The training log ends during the third planned epoch because the run was stopped. The checkpoint from the second completed epoch was used for every YOLOv8n prediction. The released training script preserves the three-epoch learning-rate schedule and stops after saving the second completed epoch. GroundingDINO timing pilots used development data and are excluded from the experiment. Final inference ran sequentially on CPU.

`setup.json` fixes image IDs and prompt strings. The class-wise and aggregate CSVs are derived from `predictions/` and dataset annotations. The public failure figure uses box coordinates. No original dataset images or model weights are included in the repository. See the project README for checkpoint and dataset downloads.

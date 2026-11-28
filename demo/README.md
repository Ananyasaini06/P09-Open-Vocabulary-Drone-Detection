# P09 Gradio demo in Google Colab

1. Open the [demo section of the P09 notebook](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb#scrollTo=P09PrepareDemo).
2. Run **1. Prepare demo** once per runtime and approve the Google Drive mount if prompted. The cell loads the saved models from `MyDrive/P09/runs/t4-v2/`. It uses a GPU when available and falls back to CPU.
3. Wait for **Demo ready**, then run **2. Show demo** to open the embedded interface. Rerun **Show demo** alone to reopen it in the same session.
4. Select an aerial sample or upload a drone image, set a confidence cutoff, and click **Analyze Image**. The image comparison shows the detections, counts, confidence scores, and per-image timings. The benchmark section shows metrics from the fixed 200-image validation set.

Startup logs are saved in `MyDrive/P09/runs/t4-v2/demo_logs/`. The demo uses the saved `config.json`, `training/yolov8n/weights/best.pt`, and the checkpoint and processor files in `models/grounding-dino-tiny/`.

## Preview and verification

The interface was tested in Chromium behind a nested local proxy that blocked Gradio's file-serving URLs. The test used the saved YOLOv8n weights, Drive processor files, and pinned public GroundingDINO weights on Linux CPU. [Detection screenshot](proxy-detections.png) · [Benchmark screenshot](proxy-benchmarks.png) · [Sample image licenses and credits](samples/README.md)

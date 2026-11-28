# P09 viva demo

## Windows laptop, offline

1. While online, download and extract the [project ZIP](https://github.com/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/archive/refs/heads/main.zip). Install [64-bit Python 3.12](https://www.python.org/downloads/windows/) with the Windows `py` launcher. Keep your NVIDIA driver current for CUDA.
2. Double-click **`windows/setup.bat`** while online. It installs the Windows environment. Its last check prints whether CUDA is available.
3. Make a folder named `t4-v2` next to `src` and `windows`. Download the [saved configuration](https://drive.google.com/file/d/1YX0xNygj8S5w_rSweFy5jG9yZ1U8CPFe/view), [YOLOv8n best.pt](https://drive.google.com/file/d/1v1YOER60f11C-H-j-p8YQbizXungo4m_/view), and the whole [GroundingDINO Tiny folder](https://drive.google.com/drive/folders/1Vc0qbBBSVedrJXA8wdqhuV_BlCdidV3e). Use the layout below. Extract any ZIP that Drive creates for the model folder.
4. Disconnect the laptop from the internet and double-click **`windows/launch.bat`**. Keep the command window open. If your browser does not open automatically, go to the localhost URL printed in that window.
5. Select an included sample or upload your own image. Set a confidence cutoff and click **Analyze Image**. The launcher checks CUDA and selects CPU if CUDA is unavailable. If you need to force CPU, run `windows\launch.bat cpu` from the project folder.

```text
project/
  src/
  windows/
  demo/samples/
  t4-v2/
    config.json
    training/yolov8n/weights/best.pt
    models/grounding-dino-tiny/
      model.safetensors
      config.json
      preprocessor_config.json
      tokenizer.json
      tokenizer_config.json
      vocab.txt
      added_tokens.json
      special_tokens_map.json
```

The offline launcher loads those files from disk. The sample photos are bundled in the project ZIP and covered by [their Wikimedia licenses and attribution](samples/README.md).

## Google Colab, embedded demo

Open the [P09 notebook](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb#scrollTo=P09PrepareDemo). Run **1. Prepare demo** once per runtime and approve the Drive mount. Wait for **Demo ready**. Run **2. Show demo** to display the interface. Reopening the interface uses the running server and loaded models.

Setup logs are saved in `MyDrive/P09/runs/t4-v2/demo_logs/`. Disconnect the runtime when finished.

## Verified preview

[Local comparison screenshot](local-preview.png) and [startup log](local-startup.log). The screenshot uses Robby Van Arsdale’s Lodi Academy aerial sample and includes the second sample thumbnail credited above. Photo material is licensed CC BY-SA 4.0. The timings shown come from the local Linux CPU test with the downloaded Drive YOLOv8n weights and the pinned public GroundingDINO weights. Windows launch and the Colab tunnel require a run on the target runtime.

The redesigned interface was also tested in Chromium behind a nested local proxy that blocked Gradio's file-serving URLs. [Detection screenshot](proxy-detections.png) · [Benchmark screenshot](proxy-benchmarks.png). This test used the saved YOLOv8n weights, the Drive processor files, and the pinned public GroundingDINO weights on Linux CPU.

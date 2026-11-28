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

## Google Colab, temporary public link

1. Open [the P09 notebook](https://colab.research.google.com/github/Ananyasaini06/P09-Open-Vocabulary-Drone-Detection/blob/main/P09_Open_Vocabulary_Detection.ipynb). For GPU, choose **Runtime → Change runtime type → T4 GPU**. A CPU runtime also works, with slower predictions.
2. Scroll to **Live Gradio Demo — run only the cell below** and click that cell’s **▶**. Approve the Drive mount. This cell reads the saved `t4-v2` weights and loads each detector once for the session.
3. Wait for **Running on public URL**, open the temporary `gradio.live` link. If the public tunnel fails, the notebook opens the same server inside Colab. Select a sample or upload an image, then click **Analyze Image**. The cell returns once the link is ready. Disconnect the Colab runtime when you finish. Re-running the cell while the server is active returns its existing link.
4. Startup and error output is saved in `MyDrive/P09/runs/t4-v2/demo_logs/`.

The first launch can need internet for missing dependencies and the Gradio tunnel. Installed, importable dependencies skip pip. Model assets are copied once to local Colab storage for the session. The cell prints startup stages and warns when a stage is quiet for 20 seconds. The T4 benchmark section shows the published aggregate metrics and plots. The tunnel is public while the session runs, so use the bundled samples or another image you can show publicly.

## Verified preview

[Local comparison screenshot](local-preview.png) and [startup log](local-startup.log). The screenshot uses Robby Van Arsdale’s Lodi Academy aerial sample and includes the second sample thumbnail credited above. Photo material is licensed CC BY-SA 4.0. The timings shown come from the local Linux CPU test with the downloaded Drive YOLOv8n weights and the pinned public GroundingDINO weights. Windows launch and the Colab tunnel require a run on the target runtime.

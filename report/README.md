# P09 CVPR report

The final PDF is [P09_CVPR_Report.pdf](P09_CVPR_Report.pdf). The source uses the official [CVPR author kit](https://github.com/cvpr-org/author-kit) files in [template](template/).

Build from this directory with a TeX Live installation that includes latexmk and BibTeX.

~~~bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=/tmp/p09-paper main.tex
~~~

The committed row files are generated from the archived experiment CSVs with Python. The training-history figure uses Matplotlib and the saved Ultralytics epoch CSV. Rebuilding these assets reads results without running training or inference.

~~~bash
python make_evidence.py
python plot_training.py
~~~

| Report evidence | Source |
| --- | --- |
| Main result table and both class AP blocks | [Held-out metrics](../results/t4-v2/held_out_main.csv), [AP50](../results/t4-v2/held_out_classes.csv), [AP50–95](../results/t4-v2/held_out_classes_ap50_95.csv) |
| Split, configuration, selected epoch, and operating cutoffs | [Manifest](../results/t4-v2/setup.json), [config](../results/t4-v2/config.json), [state](../results/t4-v2/state.json), [thresholds](../results/t4-v2/thresholds.json) |
| Training curve and duration | [Epoch history](../results/t4-v2/training_epochs.csv) |
| Prompt and per-class figures | [Prompt comparison](../results/t4-v2/prompt_ap.png), [per-class plot](../results/t4-v2/per_class_ap.png) |
| Development resolution probe and prompt rankings | [Development results](../results/t4-v2/development_main.csv), [prompt study](../results/t4-v2/prompt_study.csv) |
| Error analysis | [T4 failure counts](../results/t4-v2/failure_counts.csv), [T4 overlap audit](../results/t4-v2/README.md#error-audit), [CPU pilot threshold audit](../results/audit/cpu_yolo_thresholds.log), [pilot figure](../results/failure_examples.png), [pilot examples CSV](../results/failure_examples.csv) |

The supplied P09 proposal informed the changes-from-proposal section. The Tesla T4 and training environment were checked against the supplied GPU and training logs.

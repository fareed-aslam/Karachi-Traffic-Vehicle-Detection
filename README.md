# Karachi Traffic Vehicle Detection

YOLO-based detection of **auto-rickshaws, buses and motorcycles** in South Asian mixed traffic, with Karachi as the target setting. The project includes dataset preparation, fine-tuning, evaluation and an interactive Gradio demo.

![Synthetic traffic scene with an auto-rickshaw, a bus and a motorcycle](docs/media/synthetic-traffic.jpg)

*AI-generated traffic scene for the Gradio demo. The image is outside the benchmark. [Demo image and figure sources](docs/media/README.md).*

[Local setup](#local-setup) · [Benchmark](#benchmark) · [Training and evaluation](#training-and-evaluation) · [Repository guide](#repository-guide)

## Benchmark

The table compares the COCO-pretrained YOLO11s baseline, the fine-tuned YOLO11l at 768 px with test-time augmentation, and an exploratory four-model weighted box fusion ensemble. All three rows use the same held-out **proxy benchmark** of 139 images and 659 annotated vehicles.

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [COCO baseline](results/eval_baseline_xl.json) | 0.259 | 0.166 | 0.279 | 0.264 | 0.271 |
| [Fine-tuned YOLO11l](results/eval_xl_yolo11l_768.json) | **0.742** | **0.511** | **0.627** | 0.707 | **0.665** |
| [Four-model ensemble](results/eval_ensemble_best.json) | 0.752 | 0.516 | 0.529 | 0.763 | 0.625 |

![Per-class average precision for the baseline and the fine-tuned detector](docs/media/benchmark-ap50.png)

The fine-tuned model reached **0.706 AP@0.5 for rickshaws**, a class outside the COCO label set. Its overall mAP@0.5 was **0.742** with an image-bootstrap 95% confidence interval of **0.702–0.782**. The ensemble was tuned on the same test split, so the single model is the primary result. The project still needs an independent benchmark on annotated Karachi footage.

[Evaluation protocol](docs/EVALUATION.md) · [Training curves](docs/media/validation-curves.png) · [Benchmark CLI screenshot](docs/media/benchmark-output.png)

## Local setup

From the repository root, install the Python dependencies. A virtual environment is recommended.

```bash
python -m pip install -r requirements.txt
```

Run the demo with a trusted checkpoint trained on the project classes. Train one using the steps below or supply a compatible local checkpoint.

```bash
python -m src.app --weights models/idd_yolo11l_best.pt --imgsz 768
```

Open `http://127.0.0.1:7860`. Upload your own image or use the [synthetic demo image](docs/media/synthetic-traffic.jpg). The app shows boxes, confidence scores and counts by class. Face blur is enabled by default. Plate blur requires a separate compatible model supplied through `--plate-weights`.

## Training and evaluation

The example downloads an India Driving Dataset subset, prepares image-group splits, fine-tunes YOLO11l and evaluates it. It demonstrates the pipeline on IDD alone. See the [dataset guide](data/README.md) for how IDD and DhakaAI were used in the published benchmark.

```bash
python -m src.bootstrap_idd --limit 1400
python -m src.prepare_dataset --clean --include idd --name idd_only
python -m src.train --data data/processed/idd_only/data.yaml --model yolo11l.pt --imgsz 768 --epochs 70 --batch 4 --tag idd_yolo11l
python -m src.evaluate --data data/processed/idd_only/data.yaml --weights models/idd_yolo11l_best.pt --imgsz 768 --split test --tta --tag idd_yolo11l
```

The [configuration](configs/karachi_vehicles.yaml) keeps class IDs `0`, `4` and `5` for existing annotations. Dataset preparation groups related frames and removes near-duplicates before training. For a short end-to-end sanity check, run `python scripts/smoke_test.py`. The training commands download the pretrained model on first use.

## Repository guide

| Path | Contents |
| --- | --- |
| [src/](src/) | Dataset tools, training, evaluation and the Gradio app |
| [configs/](configs/) | Canonical labels, training defaults and dataset mappings |
| [notebooks/](notebooks/) | Colab and Kaggle training workflows |
| [results/](results/) | Aggregate evaluation, comparisons and training histories |
| [docs/](docs/) | Annotation guide, evaluation notes and demo media |
| [tests/](tests/) | Existing metric and pipeline checks |

The [MIT license](LICENSE) applies to the original source code. External datasets and pretrained models have their own terms. Training data and checkpoints are obtained separately.

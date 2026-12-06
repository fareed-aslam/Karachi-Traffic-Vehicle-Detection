# Dataset setup

Each labeled source lives under `data/raw/<source>/` with `images/`, `labels/` and a `source.yaml`. Dataset preparation writes a YOLO dataset to `data/processed/<name>/`. Clips, annotations, per-image manifests and downloaded files stay local.

| Source | How to acquire it | Class mapping |
| --- | --- | --- |
| India Driving Dataset | `python -m src.bootstrap_idd --limit 1400`. Use is subject to the [IDD terms](https://idd.insaan.iiit.ac.in/). | `autorickshaw` → rickshaw, `bus` → bus, `motorcycle` → motorcycle |
| DhakaAI three-fold YOLO dataset | Download and unpack [the annotated YOLO dataset](https://www.kaggle.com/datasets/awsaf49/dhakaai-3-fold-cv-yolo-dataset), then import it. | Use [the reviewed mapping](../configs/mapping_dhakaai.json). The generic pedal-rickshaw label is excluded. |
| Locally captured material | Place authorized clips in `data/videos/`. Extract frames, annotate in YOLO format and import the export. | Use [the class definitions and annotation guide](../docs/ANNOTATION_GUIDE.md). |

Run `python -m src.import_yolo --help` for import options. For DhakaAI, use `--mapping configs/mapping_dhakaai.json --require-mapped` and preserve shot grouping when the source exposes it. For local clips, preserve the original clip group when splitting, and redact faces and plates before sharing any example.

The larger benchmark build combined IDD subsets with DhakaAI and pinned the IDD holdout groups so model comparisons used the same images. The exact held-out manifest remains local. The [aggregate dataset statistics](../results/dataset_stats.json) record its composition and split policy.

# Experiment artifacts

| Pattern | Contents |
| --- | --- |
| `eval_*.json` | Split size, overall and per-class metrics, and available bootstrap intervals |
| `comparison_*.json` | Comparisons computed on shared image sets |
| `train_*.json` | Model size, training settings and validation metrics |
| `train_*_epochs.csv` | Epoch-level losses, validation metrics and learning rates |
| `dataset_stats.json` | Aggregate counts and dataset split metadata |

Start with [the baseline](eval_baseline_xl.json), [the headline single model](eval_xl_yolo11l_768.json) and [their paired comparison](comparison_baseline_xl_xl_yolo11l_768.json). Some exploratory runs use other splits. Compare runs directly only when they share an evaluation set. The ensemble sweep used the primary test split for selection.

To print a table from the aggregate files, run `python scripts/summarize_results.py --per-class` from the repository root. Use locally regenerated per-image results for tools that need individual predictions, including ensemble fusion and error galleries.

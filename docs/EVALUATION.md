# Evaluation protocol

The headline comparison uses a 139-image held-out proxy split with 659 annotated boxes. The fine-tuned YOLO11l uses a 768 px input and test-time augmentation. The reported AP is computed per class and averaged across auto-rickshaws, buses and motorcycles.

Precision, recall and F1 use a confidence threshold of 0.25 and an IoU threshold of 0.50. AP uses predictions from lower confidence thresholds to construct the precision–recall curve. The [paired comparison](../results/comparison_baseline_xl_xl_yolo11l_768.json) uses image-level bootstrap resampling on the matched test images.

The four-model ensemble uses weighted box fusion. The sweep used the test partition for configuration selection, so the resulting score is exploratory. An independent validation set and annotated Karachi road footage would help measure generalization to the intended setting.

The [benchmark chart](media/benchmark-ap50.png) is based on the aggregate test records. The [training chart](media/validation-curves.png) uses validation metrics from the [epoch log](../results/train_xl_yolo11l_768_epochs.csv).

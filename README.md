# Plant Disease Detection (PyTorch)

An end-to-end, reproducible PyTorch image classification project built from scratch on the real-world Makerere AI Lab Bean Leaf Disease dataset (`beans`: `angular_leaf_spot`, `bean_rust`, `healthy`).

## Project Structure

- [src/config.py](src/config.py) — central constants (`SEED=42`, `IMAGE_SIZE=128`, `BATCH_SIZE=32`, split ratios `0.70/0.15/0.15`).
- [src/seed.py](src/seed.py) — deterministic seeding across `random`, `numpy`, `torch`, and `DataLoader` workers.
- [src/prepare_data.py](src/prepare_data.py) — downloads parquet partitions, validates images with PIL, removes exact MD5 duplicates, checks for tiny classes/leakage, and saves one stratified split to [data/splits/splits.csv](data/splits/splits.csv).
- [src/dataset.py](src/dataset.py) — `PlantDiseaseDataset`, train/eval transforms, training-only inverse-frequency class weights, and `create_dataloaders(..., include_test=False)`.
- [src/models/custom_cnn.py](src/models/custom_cnn.py) — `PlantDiseaseCNN` built from scratch (`4 x ConvBlock(Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d)` + `AdaptiveAvgPool2d` + `Dropout` + `Linear` head, `422179` trainable parameters).
- [src/models/transfer_resnet.py](src/models/transfer_resnet.py) — `build_resnet18` with frozen `conv1`..`layer3` and trainable `layer4` + `fc` (`8395267` trainable parameters).
- [src/metrics.py](src/metrics.py) — accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, and training anomaly checks.
- [src/trainer.py](src/trainer.py) — training/validation loop with gradient clipping, `CosineAnnealingLR`, best-validation-macro-F1 checkpointing, and early stopping.
- [src/train.py](src/train.py) — CLI trainer restricted strictly to `train` and `val` splits.
- [src/predict.py](src/predict.py) — single-image softmax inference CLI.
- [src/evaluate_test.py](src/evaluate_test.py) — one-time held-out `test` evaluation and misclassification dump.
- [tests/](tests/) — `pytest` suite covering data preparation, dataset/loaders, model shapes/gradients, training/metrics, transfer learning/inference, and test evaluation.

## Dataset & Split Summary

- Raw rows: `1295` (`0` corrupt, `0` exact MD5 duplicates, all `RGB`, `500x500`).
- Stratified split (`SEED=42`):
  - `train`: `906` (`angular_leaf_spot=302`, `bean_rust=305`, `healthy=299`)
  - `val`: `194` (`angular_leaf_spot=65`, `bean_rust=65`, `healthy=64`)
  - `test`: `195` (`angular_leaf_spot=65`, `bean_rust=66`, `healthy=64`)

## Validation Comparison (Model Selection)

| Model | Trainable Params | Best Epoch | Val Loss | Val Accuracy | Val Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `custom_cnn` | 422179 | 12 | 0.48720723175510916 | 0.7989690721649485 | 0.7952537052582542 |
| `resnet18` | 8395267 | 8 | 0.18004842464795298 | 0.9381443298969072 | 0.93771961710893 |

## Final Held-Out Test Evaluation (`resnet18`, Epoch 8)

- `num_samples`: `195`
- `test_loss`: `0.30222557874826284`
- `test_accuracy`: `0.9179487179487179`
- `test_macro_f1`: `0.9181348367394878`
- `num_misclassified`: `16` (13 of 16 errors are `angular_leaf_spot` vs `bean_rust`).

## Commands

```bash
python -m pytest -v
python -m src.prepare_data
python -u -m src.train --model custom_cnn --epochs 15
python -u -m src.train --model resnet18 --epochs 10 --lr 5e-4 --patience 5
python -u -m src.evaluate_test --model resnet18 --checkpoint checkpoints/resnet18_best.pt
python -m src.predict --image data/raw/healthy/orig_test_0000_...jpg --model resnet18 --checkpoint checkpoints/resnet18_best.pt
```

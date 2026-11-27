# PlantDx: Plant Disease Detection in PyTorch

End-to-end plant leaf disease classification built from scratch in PyTorch using the PlantVillage dataset (`CC0-1.0`).

## Structure
- `src/plantdx/`: Core library (`data.py`, `models.py`, `train.py`, `evaluate.py`, `explain.py`)
- `scripts/`: Runnable stage entrypoints
- `configs/`: Experiment configuration YAML files
- `tests/`: Automated `pytest` test suite
- `results/`: Saved dataset splits (`splits.csv`) and evaluation metrics
- `figures/`: Saved EDA and diagnostic plots

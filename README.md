# PlantDx: Plant Disease Detection in PyTorch

An end-to-end, reproducible PyTorch plant leaf disease classification pipeline covering perceptual-hash deduplication, group-aware splitting, transfer learning vs. scratch CNN benchmarking, class-imbalance loss comparison, OpenCV HSV leaf segmentation, Grad-CAM explainability, and a containerized Streamlit inference app.

---

## 1. Problem & Motivation

Automated leaf disease screening aims to classify crop species and disease conditions from leaf photographs across 38 classes. A central pitfall in public plant pathology benchmarks is **near-duplicate leakage** across naive random splits and **domain shift** from controlled laboratory backgrounds to cluttered outdoor fields. This repository measures both effects directly rather than assuming benchmark accuracy reflects real-world performance.

---

## 2. Dataset, Licensing & Deduplication

- **Source:** `huggingface://BrandonFors/Plant-Diseases-PlantVillage-Dataset` (PlantVillage)
- **License:** `CC0-1.0`
- **Size & Composition:** `54305` RGB images (`256x256`, `0` corrupt skipped) across `38` classes.
- **Class Imbalance:** Largest class `Orange___Haunglongbing_(Citrus_greening)` (`5507` images), smallest class `Potato___healthy` (`152` images), imbalance ratio = `36.23026315789474`.

![Class Distribution](figures/class_distribution.png)

### Near-Duplicate Handling & Limitation
- Using 64-bit perceptual hashing (`imagehash.phash`, Hamming threshold `4`) with Union-Find connected components, `54305` images collapsed into `53318` groups (`434` multi-image duplicate groups containing `1421` images; max group size `171`).
- We constructed a single group-aware stratified split (`70%` / `15%` / `15%`) saved in `results/splits.csv` (`train=37992`, `val=8158`, `test=8155`) so no duplicate group crosses splits and all `38` classes appear in every split.
- **Limit of perceptual hashing:** Perceptual hashing detects digital copies and near-duplicate edits of the *same* photograph, but **will not catch two distinct photographs taken of the same physical leaf** from different angles or lighting.

---

## 3. Leakage Experiment (`TinyBaselineCNN`, `32x32`, 2 Epochs)

From `results/stage1_summary.json`:

| Split Strategy | Validation Accuracy |
|---|---:|
| Naive random stratified split | `0.6408053032163025` |
| Group-aware stratified split (`results/splits.csv`) | `0.4557489580779603` |
| Leakage inflation (`naive - group_aware`) | `+0.18505634513834218` |

Ignoring near-duplicate groups inflates validation accuracy by `0.18505634513834218` even with a tiny 2-epoch CNN.

---

## 4. Method

1. **Models (`src/plantdx/models.py`):**
   - `ScratchCNN`: 4 `ConvBlock(Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d)` stages + `AdaptiveAvgPool2d` + `Dropout(0.3)` + 2-layer MLP head.
   - `ResNet18` (ImageNet pretrained): 2-phase fine-tuning — Phase 1 trains only the new classification head with the backbone frozen (`2` epochs, `lr=0.001`), then Phase 2 unfreezes all layers and fine-tunes (`6` epochs, `lr=0.0001`).
2. **Preprocessing & Augmentation (`src/plantdx/data.py`):** `224x224` ImageNet-normalized inputs; training uses `RandomResizedCrop`, horizontal/vertical flips, `RandomRotation(15)`, and `ColorJitter`; validation and test use clean deterministic `Resize(224, 224)`.
3. **Training Loop (`src/plantdx/train.py`):** `AdamW`, `CosineAnnealingLR`, GPU Automatic Mixed Precision (`AMP`), early stopping on validation loss, best-checkpoint saving, and per-epoch CSV logs in `results/`.
4. **Imbalance Handling (Validation Selection, `seed=42`):** Compared plain cross-entropy vs. Cui et al. effective-number class-balanced loss (`beta=0.999`) on `ResNet18` validation only, selecting `class_balanced_ce` by higher `val_macro_f1` (`0.9922179471591234` vs `0.9919090522716478`).
5. **Leaf Segmentation (`src/plantdx/segment.py`):** OpenCV HSV thresholding + `MORPH_CLOSE` / `MORPH_OPEN` + largest connected component (+ external contour hole filling). `hsv_leaf_lesion` beat `hsv_green_only` on validation (`val_macro_f1`: `0.9884470345395235` vs `0.9816853717415457`) and was evaluated across 3 seeds on `TEST`.

---

## 5. Results (Strictly from `results/`)

### 5.1 Loss Comparison on Validation (`ResNet18`, `seed=42`, `results/stage2_summary.json`)

| Loss Function | Val Loss | Val Accuracy | Val Macro-F1 | Selected |
|---|---:|---:|---:|---|
| `plain_ce` | `0.014745717012004018` | `0.9952194165236578` | `0.9919090522716478` | No |
| `class_balanced_ce` (`beta=0.999`) | `0.016994285699072336` | `0.9950968374601618` | `0.9922179471591234` | **Yes** |

### 5.2 Held-Out `TEST` Set Results Across 3 Seeds (`42, 123, 2026`, `n=8155`)

From `results/stage2_summary.json` and `results/stage3_summary.json`:

| Configuration | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
|---|---|---|
| `ScratchCNN` (4 conv blocks, original images) | `0.9563866748416103` ± `0.0036465656128659` | `0.9378491367585329` ± `0.004563101546029234` |
| `ResNet18` (`class_balanced_ce`, original images) | **`0.994522787655835` ± `0.00043064188648486517`** | **`0.9916694838834217` ± `0.0009433268691262904`** |
| `ResNet18` (`class_balanced_ce`, `hsv_leaf_lesion` segmented) | `0.9919885550786839` ± `0.0005105250765091502` | `0.9886486101973233` ± `0.00043916385506315587` |

- **Pretrained vs. Scratch:** Pretrained `ResNet18` beats `ScratchCNN` by `+0.03813611281422469` test accuracy and `+0.05382034712488881` macro-F1.
- **Does HSV Segmentation Help?** **No.** Segmented `ResNet18` drops `-0.00253423257715113` in test accuracy and `-0.00302087368609838` in macro-F1 relative to original images.

![Training Curves](figures/training_curves.png)
![ResNet18 Confusion Matrix](figures/confusion_matrix_resnet18.png)
![Segmentation Before/After](figures/segmentation_before_after_12.png)

### 5.3 Top Confused Pairs (`ResNet18`, `seed=42`, `results/stage2_summary.json`)
Top 3 most frequent errors on `TEST`:
1. `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` -> `Corn_(maize)___Northern_Leaf_Blight`: `10`
2. `Corn_(maize)___Northern_Leaf_Blight` -> `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`: `5`
3. `Tomato___Early_blight` -> `Tomato___Late_blight`: `4`

*(Full 38-class metrics are saved in `results/test_per_class_resnet18.csv`.)*

---

## 6. Grad-CAM Findings (`figures/gradcam_8correct_8wrong.png`)

Across 8 correct and 8 misclassified `TEST` images (`results/stage2_summary.json`), `ResNet18` Grad-CAM heatmaps consistently concentrate on the leaf blade and symptomatic lesions rather than the studio background (`center_vs_border_cam_ratio` ranges from `1.4235858370399024` to `2.9362727128457116` across all 16 examples). Even on high-confidence mistakes (`0.9420803785324097`–`0.9948175549507141`), attention stays on genuine disease lesions, confusing phenotypically similar disorders within the same crop.

![Grad-CAM 8 Correct 8 Wrong](figures/gradcam_8correct_8wrong.png)

---

## 7. Honest Limitations & Field-Image Collapse

- **Controlled Lab Images Only:** PlantVillage consists of detached leaves photographed on uniform paper backgrounds.
- **No Field Validation During Training:** Evaluated out-of-the-box on `16` real cluttered outdoor field photos from `PlantDoc` (`results/stage3_summary.json`, `figures/field_photos_qualitative.png`), accuracy collapsed from `0.994522787655835` to **`0.25`** (`4/16`) for original `ResNet18` and **`0.1875`** (`3/16`) for HSV-segmented `ResNet18`, often with overconfident wrong predictions (up to `0.9954889416694641`).
- **Fixed HSV Segmentation Failures:** Color thresholding clips cool-tinted powdery mildew leaves (`0.010040283203125` coverage) and fails to remove green outdoor foliage or warm tan backgrounds (`0.81`–`1.0` coverage).

![Field Photos Qualitative Evaluation](figures/field_photos_qualitative.png)

---

## 8. How to Run

### Regenerating Dataset & Model Weights
Model checkpoints (`checkpoints/*.pt`) and raw/segmented datasets (`data/`) are gitignored and not committed to the repository. To regenerate them from scratch:

```bash
pip install -r requirements.txt
# Optional for NVIDIA CUDA GPU (used during experiments):
# pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

python scripts/run_stage1.py
python scripts/run_stage2.py   # generates checkpoints/resnet18_class_balanced_ce_seed42.pt
python scripts/run_stage3.py   # optional segmentation & field-photo evaluation
```

### Run Unit Tests
```bash
pytest -v
```

### Run Streamlit App Locally
```bash
streamlit run app.py
```

### Run with Docker
```bash
docker build -t plantdx-app .
docker run --rm -p 8501:8501 plantdx-app
```
If building without local `checkpoints/`, mount your checkpoints folder at runtime:
```bash
docker run --rm -p 8501:8501 -v "$(pwd)/checkpoints:/app/checkpoints" plantdx-app
```
Then open `http://localhost:8501` in your browser.

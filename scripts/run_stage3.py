"""Stage 3 runner: OpenCV leaf segmentation, val selection, 3-seed test comparison, field photos."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib
import pandas as pd
import requests
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plantdx.data import (
    PlantVillageDataset,
    build_stage2_transforms,
    compute_effective_number_weights,
    seed_worker,
)
from src.plantdx.evaluate import (
    aggregate_seed_metrics,
    evaluate_on_loader,
    save_confusion_matrix_figure,
    top_confused_pairs,
)
from src.plantdx.models import (
    build_resnet18_transfer,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_backbone,
)
from src.plantdx.segment import (
    presegment_split_subset,
    save_before_after_12,
    segment_leaf_bgr,
)
from src.plantdx.train import fit_phase, save_history_csv, set_seed

# 16 real-world cluttered PlantDoc test classes mapped to exact PlantVillage labels
PLANTDOC_TO_PLANTVILLAGE = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Tomato leaf": "Tomato___healthy",
}


def build_loaders_from_df(
    df: pd.DataFrame,
    class_names: List[str],
    root_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    include_test: bool = False,
) -> Tuple[Dict[str, DataLoader], torch.Tensor]:
    """Build train/val DataLoaders (and test only when include_test=True) from an in-memory df."""
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = PlantVillageDataset(
        train_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=True)
    )
    val_ds = PlantVillageDataset(
        val_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=False)
    )
    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    gen = torch.Generator().manual_seed(seed)

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=gen,
            persistent_workers=persistent,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            persistent_workers=persistent,
        ),
    }

    if include_test:
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        test_ds = PlantVillageDataset(
            test_df, root_dir=root_dir, transform=build_stage2_transforms(image_size, is_train=False)
        )
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            persistent_workers=persistent,
        )

    cb_weights = compute_effective_number_weights(
        train_df["label"].tolist(), num_classes=len(class_names), beta=0.999
    )
    return loaders, cb_weights


def train_segmented_resnet18(
    seg_df: pd.DataFrame,
    class_names: List[str],
    preset: str,
    seed: int,
    cfg: Dict,
    project_root: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict], Dict]:
    """Train ResNet18 (2-phase) on segmented train/val splits."""
    ckpt_path = project_root / "checkpoints" / f"resnet18_seg_{preset}_seed{seed}.pt"
    log_csv_path = project_root / "results" / f"resnet18_seg_{preset}_seed{seed}_log.csv"
    if ckpt_path.exists() and log_csv_path.exists():
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        hist_df = pd.read_csv(log_csv_path)
        return ckpt_path, hist_df.to_dict("records"), {
            "best_epoch": int(payload["epoch"]),
            "best_val_loss": float(payload["val_metrics"]["val_loss"]),
            "best_val_metrics": payload["val_metrics"],
            "trainable_params": 11196006,
        }

    set_seed(seed)
    loaders, cb_weights = build_loaders_from_df(
        df=seg_df,
        class_names=class_names,
        root_dir=project_root,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        seed=seed,
        include_test=False,
    )
    rc = cfg["resnet18"]
    model = build_resnet18_transfer(
        num_classes=len(class_names), pretrained=True, dropout=float(rc["dropout"])
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=cb_weights.to(device))

    freeze_backbone(model)
    opt_head = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(rc["head_lr"]),
        weight_decay=float(rc["weight_decay"]),
    )
    sched_head = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_head, T_max=int(rc["head_epochs"]), eta_min=1e-5
    )
    hist_head, best_val_loss, best_ep1 = fit_phase(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=opt_head,
        scheduler=sched_head,
        device=device,
        epochs=int(rc["head_epochs"]),
        checkpoint_path=ckpt_path,
        patience=int(rc["patience"]),
        phase_name=f"seg_{preset}_head_s{seed}",
        num_classes=len(class_names),
        epoch_offset=0,
    )

    best_head_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_head_payload["model_state_dict"])

    unfreeze_backbone(model)
    opt_ft = torch.optim.AdamW(
        model.parameters(), lr=float(rc["finetune_lr"]), weight_decay=float(rc["weight_decay"])
    )
    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ft, T_max=int(rc["finetune_epochs"]), eta_min=1e-6
    )
    hist_ft, best_val_loss_2, best_ep2 = fit_phase(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=opt_ft,
        scheduler=sched_ft,
        device=device,
        epochs=int(rc["finetune_epochs"]),
        checkpoint_path=ckpt_path,
        patience=int(rc["patience"]),
        phase_name=f"seg_{preset}_ft_s{seed}",
        num_classes=len(class_names),
        epoch_offset=len(hist_head),
        initial_best_val_loss=best_val_loss,
    )

    full_hist = hist_head + hist_ft
    save_history_csv(
        full_hist, project_root / "results" / f"resnet18_seg_{preset}_seed{seed}_log.csv"
    )
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    res = {
        "best_epoch": best_ep2 if best_ep2 != -1 else best_ep1,
        "best_val_loss": min(best_val_loss, best_val_loss_2),
        "best_val_metrics": payload["val_metrics"],
        "trainable_params": count_trainable_parameters(model),
    }
    del loaders, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path, full_hist, res


def download_plantdoc_field_sample(
    field_dir: Path,
    max_images: int = 16,
) -> List[Dict]:
    """Download 1 real cluttered-background photo per mapped class from PlantDoc GitHub test."""
    field_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = field_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    records: List[Dict] = []
    for pd_cls, pv_cls in sorted(PLANTDOC_TO_PLANTVILLAGE.items()):
        if len(records) >= max_images:
            break
        api_url = f"https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents/test/{pd_cls}"
        r = requests.get(api_url, timeout=15)
        if r.status_code != 200:
            continue
        files = sorted(
            [f for f in r.json() if f["name"].lower().endswith((".jpg", ".jpeg", ".png"))],
            key=lambda x: x["name"],
        )
        if not files:
            continue
        chosen_rec = None
        for candidate in files:
            safe_name = candidate["name"].replace("/", "_").replace(" ", "_")
            dest = field_dir / f"{pd_cls.replace(' ', '_')}_{safe_name}"
            if not dest.exists():
                try:
                    img_resp = requests.get(candidate["download_url"], timeout=30)
                    if img_resp.status_code != 200:
                        continue
                    dest.write_bytes(img_resp.content)
                except Exception:
                    continue
            if cv2.imread(str(dest)) is None:
                dest.unlink(missing_ok=True)
                continue
            chosen_rec = {
                "filepath": dest.as_posix(),
                "plantdoc_class": pd_cls,
                "plantvillage_class": pv_cls,
            }
            break
        if chosen_rec is not None:
            records.append(chosen_rec)

    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def evaluate_field_photos(
    field_records: List[Dict],
    orig_ckpt: Path,
    seg_ckpt: Path,
    seg_preset: str,
    class_names: List[str],
    image_size: int,
    device: torch.device,
    fig_path: Path,
) -> Dict:
    """Run original and segmented ResNet18 models on real cluttered field photos."""
    tf = build_stage2_transforms(image_size=image_size, is_train=False)

    orig_model = build_resnet18_transfer(num_classes=len(class_names), pretrained=False).to(device)
    orig_model.load_state_dict(
        torch.load(orig_ckpt, map_location=device, weights_only=False)["model_state_dict"]
    )
    orig_model.eval()

    seg_model = build_resnet18_transfer(num_classes=len(class_names), pretrained=False).to(device)
    seg_model.load_state_dict(
        torch.load(seg_ckpt, map_location=device, weights_only=False)["model_state_dict"]
    )
    seg_model.eval()

    rows: List[Dict] = []
    n = len(field_records)
    fig, axes = plt.subplots(4, 8, figsize=(18, 10))

    for idx, rec in enumerate(field_records[:16]):
        img_path = Path(rec["filepath"])
        img_bgr = cv2.imread(str(img_path))
        seg_bgr, _, diag = segment_leaf_bgr(img_bgr, preset=seg_preset)

        orig_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        seg_rgb = Image.fromarray(cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB))

        with torch.no_grad():
            o_logits = orig_model(tf(orig_rgb).unsqueeze(0).to(device))
            o_probs = torch.softmax(o_logits, dim=1).squeeze(0)
            o_conf, o_pred = float(o_probs.max().item()), int(o_probs.argmax().item())

            s_logits = seg_model(tf(seg_rgb).unsqueeze(0).to(device))
            s_probs = torch.softmax(s_logits, dim=1).squeeze(0)
            s_conf, s_pred = float(s_probs.max().item()), int(s_probs.argmax().item())

        true_cls = rec["plantvillage_class"]
        o_cls = class_names[o_pred]
        s_cls = class_names[s_pred]
        rows.append(
            {
                "filepath": rec["filepath"],
                "true_class": true_cls,
                "orig_pred": o_cls,
                "orig_conf": o_conf,
                "orig_correct": bool(o_cls == true_cls),
                "seg_pred": s_cls,
                "seg_conf": s_conf,
                "seg_correct": bool(s_cls == true_cls),
                "mask_fraction": float(diag["mask_fraction"]),
            }
        )

        r_idx = idx // 4
        c_idx = (idx % 4) * 2
        ax_o = axes[r_idx, c_idx]
        ax_s = axes[r_idx, c_idx + 1]
        ax_o.imshow(orig_rgb.resize((224, 224)))
        ax_o.set_title(
            f"T:{true_cls.replace('___',':')[:18]}\nO:{o_cls.replace('___',':')[:18]} ({o_conf:.2f})",
            fontsize=6.5,
            color="green" if o_cls == true_cls else "red",
        )
        ax_o.axis("off")

        ax_s.imshow(seg_rgb.resize((224, 224)))
        ax_s.set_title(
            f"Mask cov={diag['mask_fraction']:.2f}\nS:{s_cls.replace('___',':')[:18]} ({s_conf:.2f})",
            fontsize=6.5,
            color="green" if s_cls == true_cls else "red",
        )
        ax_s.axis("off")

    fig.suptitle(
        f"Real Cluttered Field Photos (PlantDoc, n={n}): Original vs OpenCV Segmented ({seg_preset})",
        fontsize=11,
    )
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    orig_correct = sum(1 for r in rows if r["orig_correct"])
    seg_correct = sum(1 for r in rows if r["seg_correct"])
    return {
        "num_field_images": len(rows),
        "orig_model_correct": orig_correct,
        "orig_model_accuracy": orig_correct / max(len(rows), 1),
        "seg_model_correct": seg_correct,
        "seg_model_accuracy": seg_correct / max(len(rows), 1),
        "samples": rows,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((project_root / "configs" / "stage3.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3 running on device={device}", flush=True)

    splits_df = pd.read_csv(project_root / "results" / "splits.csv")
    class_names = (
        splits_df[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")["class_name"]
        .tolist()
    )
    seeds = [int(s) for s in cfg["seeds"]]
    primary_seed = seeds[0]
    seg_root = project_root / "data" / "segmented"

    # Step 1: Pre-segment train + val ONLY for both candidate presets (test stays untouched!)
    presets = list(cfg["segmentation"]["presets"])
    seg_trainval_dfs: Dict[str, pd.DataFrame] = {}
    seg_trainval_stats: Dict[str, Dict] = {}
    for preset in presets:
        df_tv, st_tv = presegment_split_subset(
            splits_df, ["train", "val"], project_root, seg_root, preset=preset
        )
        seg_trainval_dfs[preset] = df_tv
        seg_trainval_stats[preset] = st_tv
        print(f"Segmentation stats ({preset}, train+val): {json.dumps(st_tv)}", flush=True)

    # Save 12 before/after examples (8 typical + 4 failure/edge cases) from VAL using hsv_leaf_lesion
    val_orig_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    before_after_meta = save_before_after_12(
        val_orig_df,
        project_root,
        preset="hsv_leaf_lesion",
        out_path=project_root / "figures" / "segmentation_before_after_12.png",
    )

    # Step 2: Compare presets on VALIDATION only (seed=42)
    preset_val_results: Dict[str, Dict] = {}
    preset_ckpts: Dict[str, Path] = {}
    for preset in presets:
        ckpt, _, val_res = train_segmented_resnet18(
            seg_df=seg_trainval_dfs[preset],
            class_names=class_names,
            preset=preset,
            seed=primary_seed,
            cfg=cfg,
            project_root=project_root,
            device=device,
        )
        preset_val_results[preset] = val_res
        preset_ckpts[preset] = ckpt

    chosen_preset = max(
        presets,
        key=lambda p: (
            preset_val_results[p]["best_val_metrics"]["val_macro_f1"],
            -preset_val_results[p]["best_val_loss"],
        ),
    )
    print(f"\nChosen segmentation preset on VALIDATION: {chosen_preset}", flush=True)

    # Step 3: Train remaining seeds for chosen preset
    seg_ckpts: Dict[int, Path] = {primary_seed: preset_ckpts[chosen_preset]}
    for s in seeds[1:]:
        ck, _, _ = train_segmented_resnet18(
            seg_df=seg_trainval_dfs[chosen_preset],
            class_names=class_names,
            preset=chosen_preset,
            seed=s,
            cfg=cfg,
            project_root=project_root,
            device=device,
        )
        seg_ckpts[s] = ck

    # Step 4: Pre-segment TEST split ONLY for chosen preset and evaluate all 3 seeds once on TEST
    test_seg_df, test_seg_stats = presegment_split_subset(
        splits_df, ["test"], project_root, seg_root, preset=chosen_preset
    )
    full_chosen_df = pd.concat([seg_trainval_dfs[chosen_preset], test_seg_df], ignore_index=True)

    loaders_test, _ = build_loaders_from_df(
        df=full_chosen_df,
        class_names=class_names,
        root_dir=project_root,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        seed=primary_seed,
        include_test=True,
    )

    seg_test_runs: List[Dict] = []
    for s in seeds:
        m = build_resnet18_transfer(
            num_classes=len(class_names), pretrained=False, dropout=float(cfg["resnet18"]["dropout"])
        ).to(device)
        m.load_state_dict(
            torch.load(seg_ckpts[s], map_location=device, weights_only=False)["model_state_dict"]
        )
        res = evaluate_on_loader(
            m, loaders_test["test"], device, class_names, criterion=nn.CrossEntropyLoss()
        )
        seg_test_runs.append(res)
        del m

    seg_agg = aggregate_seed_metrics(seg_test_runs)
    save_confusion_matrix_figure(
        seg_test_runs[0]["confusion_matrix"],
        class_names,
        project_root / "figures" / "confusion_matrix_resnet18_segmented.png",
        title=f"Segmented ResNet18 ({chosen_preset}, seed={primary_seed}) Test Confusion Matrix",
    )
    seg_top10 = top_confused_pairs(seg_test_runs[0]["confusion_matrix"], class_names, top_k=10)

    stage2_summary = json.loads(
        (project_root / "results" / "stage2_summary.json").read_text(encoding="utf-8")
    )
    orig_agg = stage2_summary["resnet18_test_3seed"]

    # Step 5: Real cluttered field photos (PlantDoc) qualitative test
    field_records = download_plantdoc_field_sample(
        project_root / "data" / "field_plantdoc",
        max_images=int(cfg["field_eval"]["num_images"]),
    )
    field_eval = evaluate_field_photos(
        field_records=field_records,
        orig_ckpt=project_root / "checkpoints" / "resnet18_class_balanced_ce_seed42.pt",
        seg_ckpt=seg_ckpts[primary_seed],
        seg_preset=chosen_preset,
        class_names=class_names,
        image_size=int(cfg["data"]["image_size"]),
        device=device,
        fig_path=project_root / "figures" / "field_photos_qualitative.png",
    )

    summary = {
        "segmentation_stats_trainval": seg_trainval_stats,
        "segmentation_stats_test_chosen": test_seg_stats,
        "before_after_12_samples": before_after_meta,
        "val_preset_comparison_seed42": {
            p: preset_val_results[p]["best_val_metrics"] for p in presets
        },
        "chosen_preset": chosen_preset,
        "segmented_resnet18_test_3seed": seg_agg,
        "original_resnet18_test_3seed": orig_agg,
        "test_comparison_segmented_minus_original": {
            "accuracy_diff": seg_agg["accuracy_mean"] - orig_agg["accuracy_mean"],
            "macro_f1_diff": seg_agg["macro_f1_mean"] - orig_agg["macro_f1_mean"],
        },
        "segmented_seed42_top10_confused_pairs": seg_top10,
        "field_photos_eval": field_eval,
    }
    (project_root / "results" / "stage3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE 3 FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

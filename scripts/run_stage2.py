"""Stage 2 runner: ScratchCNN vs ResNet18, loss selection on val, 3-seed test eval, Grad-CAM."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.plantdx.data import (
    build_stage2_transforms,
    create_stage2_dataloaders,
)
from src.plantdx.evaluate import (
    aggregate_seed_metrics,
    evaluate_on_loader,
    save_confusion_matrix_figure,
    top_confused_pairs,
)
from src.plantdx.explain import save_gradcam_grid
from src.plantdx.models import (
    ScratchCNN,
    build_resnet18_transfer,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_backbone,
)
from src.plantdx.train import (
    fit_phase,
    plot_training_curves,
    save_history_csv,
    set_seed,
)


def train_scratch_cnn_run(
    seed: int,
    cfg: Dict,
    project_root: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict], Dict]:
    """Train 4-block ScratchCNN for one seed using train/val only."""
    set_seed(seed)
    loaders, class_names, _ = create_stage2_dataloaders(
        splits_csv=project_root / "results" / "splits.csv",
        root_dir=project_root,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        seed=seed,
        include_test=False,
    )
    sc = cfg["scratch_cnn"]
    model = ScratchCNN(num_classes=len(class_names), dropout=float(sc["dropout"])).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(sc["lr"]), weight_decay=float(sc["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(sc["epochs"]), eta_min=1e-5
    )

    ckpt_path = project_root / "checkpoints" / f"scratch_cnn_seed{seed}.pt"
    history, best_val_loss, best_epoch = fit_phase(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=int(sc["epochs"]),
        checkpoint_path=ckpt_path,
        patience=int(sc["patience"]),
        phase_name=f"scratch_s{seed}",
        num_classes=len(class_names),
    )
    save_history_csv(history, project_root / "results" / f"scratch_cnn_seed{seed}_log.csv")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    res = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": payload["val_metrics"],
        "trainable_params": count_trainable_parameters(model),
    }
    del loaders, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path, history, res


def train_resnet18_run(
    seed: int,
    loss_mode: str,
    cfg: Dict,
    project_root: Path,
    device: torch.device,
) -> Tuple[Path, List[Dict], Dict]:
    """Train pretrained ResNet18 (phase 1 frozen head -> phase 2 unfrozen fine-tune) on train/val."""
    set_seed(seed)
    loaders, class_names, cb_weights = create_stage2_dataloaders(
        splits_csv=project_root / "results" / "splits.csv",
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

    if loss_mode == "plain_ce":
        criterion = nn.CrossEntropyLoss()
    elif loss_mode == "class_balanced_ce":
        criterion = nn.CrossEntropyLoss(weight=cb_weights.to(device))
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    ckpt_path = project_root / "checkpoints" / f"resnet18_{loss_mode}_seed{seed}.pt"

    # Phase 1: train only classification head with backbone frozen
    freeze_backbone(model)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt_head = torch.optim.AdamW(
        head_params, lr=float(rc["head_lr"]), weight_decay=float(rc["weight_decay"])
    )
    sched_head = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_head, T_max=int(rc["head_epochs"]), eta_min=1e-5
    )
    hist_head, best_val_loss, best_epoch = fit_phase(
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
        phase_name=f"resnet18_{loss_mode}_head_s{seed}",
        num_classes=len(class_names),
        epoch_offset=0,
    )

    # Load best head checkpoint before unfreezing for phase 2 fine-tuning
    best_head_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_head_payload["model_state_dict"])

    # Phase 2: unfreeze all layers and fine-tune with lower learning rate
    unfreeze_backbone(model)
    opt_ft = torch.optim.AdamW(
        model.parameters(), lr=float(rc["finetune_lr"]), weight_decay=float(rc["weight_decay"])
    )
    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ft, T_max=int(rc["finetune_epochs"]), eta_min=1e-6
    )
    offset = len(hist_head)
    hist_ft, best_val_loss_2, best_epoch_2 = fit_phase(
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
        phase_name=f"resnet18_{loss_mode}_ft_s{seed}",
        num_classes=len(class_names),
        epoch_offset=offset,
        initial_best_val_loss=best_val_loss,
    )

    full_hist = hist_head + hist_ft
    save_history_csv(
        full_hist, project_root / "results" / f"resnet18_{loss_mode}_seed{seed}_log.csv"
    )
    final_best_epoch = best_epoch_2 if best_epoch_2 != -1 else best_epoch
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    res = {
        "best_epoch": final_best_epoch,
        "best_val_loss": min(best_val_loss, best_val_loss_2),
        "best_val_metrics": payload["val_metrics"],
        "trainable_params": count_trainable_parameters(model),
    }
    del loaders, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path, full_hist, res


def evaluate_checkpoint_on_test(
    model_type: str,
    ckpt_path: Path,
    cfg: Dict,
    project_root: Path,
    device: torch.device,
) -> Dict:
    """Evaluate a saved checkpoint once on the held-out TEST split."""
    loaders, class_names, _ = create_stage2_dataloaders(
        splits_csv=project_root / "results" / "splits.csv",
        root_dir=project_root,
        image_size=int(cfg["data"]["image_size"]),
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        seed=42,
        include_test=True,
    )
    if model_type == "scratch_cnn":
        model = ScratchCNN(
            num_classes=len(class_names), dropout=float(cfg["scratch_cnn"]["dropout"])
        ).to(device)
    elif model_type == "resnet18":
        model = build_resnet18_transfer(
            num_classes=len(class_names), pretrained=False, dropout=float(cfg["resnet18"]["dropout"])
        ).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    res = evaluate_on_loader(
        model=model,
        loader=loaders["test"],
        device=device,
        class_names=class_names,
        criterion=nn.CrossEntropyLoss(),
    )
    return res


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((project_root / "configs" / "stage2.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2 running on device={device}", flush=True)

    seeds: List[int] = [int(s) for s in cfg["seeds"]]
    primary_seed = seeds[0]

    # Step A: Compare plain CE vs class-balanced CE on ResNet18 using VALIDATION only (seed 42)
    print("\n--- Step A: Loss comparison on ResNet18 (seed=42, VAL only) ---", flush=True)
    ckpt_plain, hist_plain, val_plain = train_resnet18_run(
        seed=primary_seed, loss_mode="plain_ce", cfg=cfg, project_root=project_root, device=device
    )
    ckpt_cb, hist_cb, val_cb = train_resnet18_run(
        seed=primary_seed,
        loss_mode="class_balanced_ce",
        cfg=cfg,
        project_root=project_root,
        device=device,
    )

    plain_f1 = val_plain["best_val_metrics"]["val_macro_f1"]
    cb_f1 = val_cb["best_val_metrics"]["val_macro_f1"]
    chosen_loss = "class_balanced_ce" if cb_f1 > plain_f1 else "plain_ce"
    print(
        f"\nValidation loss comparison (seed={primary_seed}): "
        f"plain_ce val_macro_f1={plain_f1:.6f} (val_loss={val_plain['best_val_loss']:.6f}) vs "
        f"class_balanced_ce val_macro_f1={cb_f1:.6f} (val_loss={val_cb['best_val_loss']:.6f}) -> "
        f"CHOSEN={chosen_loss}",
        flush=True,
    )

    # Step B: Train 3 seeds for both final configurations (ScratchCNN and winning ResNet18)
    print("\n--- Step B: 3-seed runs for ScratchCNN and winning ResNet18 ---", flush=True)
    scratch_ckpts: Dict[int, Path] = {}
    scratch_hists: Dict[int, List[Dict]] = {}
    scratch_vals: Dict[int, Dict] = {}

    resnet_ckpts: Dict[int, Path] = {}
    resnet_hists: Dict[int, List[Dict]] = {}
    resnet_vals: Dict[int, Dict] = {}

    if chosen_loss == "plain_ce":
        resnet_ckpts[primary_seed] = ckpt_plain
        resnet_hists[primary_seed] = hist_plain
        resnet_vals[primary_seed] = val_plain
    else:
        resnet_ckpts[primary_seed] = ckpt_cb
        resnet_hists[primary_seed] = hist_cb
        resnet_vals[primary_seed] = val_cb

    for s in seeds:
        ck_sc, h_sc, v_sc = train_scratch_cnn_run(s, cfg, project_root, device)
        scratch_ckpts[s] = ck_sc
        scratch_hists[s] = h_sc
        scratch_vals[s] = v_sc

        if s not in resnet_ckpts:
            ck_rn, h_rn, v_rn = train_resnet18_run(s, chosen_loss, cfg, project_root, device)
            resnet_ckpts[s] = ck_rn
            resnet_hists[s] = h_rn
            resnet_vals[s] = v_rn

    # Save training curve figure (seed 42 comparison)
    plot_training_curves(
        {
            "ScratchCNN (seed 42)": scratch_hists[primary_seed],
            f"ResNet18 {chosen_loss} (seed 42)": resnet_hists[primary_seed],
        },
        project_root / "figures" / "training_curves.png",
    )

    # Step C: Final one-time TEST evaluation across all 3 seeds for each final configuration
    print("\n--- Step C: Final one-time TEST evaluation (3 seeds) ---", flush=True)
    scratch_test_runs = [
        evaluate_checkpoint_on_test("scratch_cnn", scratch_ckpts[s], cfg, project_root, device)
        for s in seeds
    ]
    resnet_test_runs = [
        evaluate_checkpoint_on_test("resnet18", resnet_ckpts[s], cfg, project_root, device)
        for s in seeds
    ]

    scratch_agg = aggregate_seed_metrics(scratch_test_runs)
    resnet_agg = aggregate_seed_metrics(resnet_test_runs)

    # Read class names & test df for confusion matrix, top-10 confused pairs, and Grad-CAM
    splits_df = pd.read_csv(project_root / "results" / "splits.csv")
    class_names = (
        splits_df[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")["class_name"]
        .tolist()
    )
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    # Sum confusion matrices across the 3 seeds (and also save primary seed's matrix)
    rn_seed0_test = resnet_test_runs[0]
    sc_seed0_test = scratch_test_runs[0]
    save_confusion_matrix_figure(
        rn_seed0_test["confusion_matrix"],
        class_names,
        project_root / "figures" / "confusion_matrix_resnet18.png",
        title=f"ResNet18 ({chosen_loss}, seed={primary_seed}) Test Confusion Matrix",
    )
    save_confusion_matrix_figure(
        sc_seed0_test["confusion_matrix"],
        class_names,
        project_root / "figures" / "confusion_matrix_scratch_cnn.png",
        title=f"ScratchCNN (seed={primary_seed}) Test Confusion Matrix",
    )

    rn_top10_confused = top_confused_pairs(rn_seed0_test["confusion_matrix"], class_names, top_k=10)
    sc_top10_confused = top_confused_pairs(sc_seed0_test["confusion_matrix"], class_names, top_k=10)

    # Save per-class test metrics CSV for winning ResNet18 (seed 42)
    per_class_rows = [
        {"class_name": cls_name, **rn_seed0_test["per_class"][cls_name]}
        for cls_name in class_names
    ]
    pd.DataFrame(per_class_rows).to_csv(
        project_root / "results" / "test_per_class_resnet18.csv", index=False
    )

    # Step D: Grad-CAM on winning ResNet18 (8 correct + 8 wrong test predictions)
    rn_model = build_resnet18_transfer(
        num_classes=len(class_names), pretrained=False, dropout=float(cfg["resnet18"]["dropout"])
    ).to(device)
    rn_payload = torch.load(resnet_ckpts[primary_seed], map_location=device, weights_only=False)
    rn_model.load_state_dict(rn_payload["model_state_dict"])

    y_true = rn_seed0_test["y_true"]
    y_pred = rn_seed0_test["y_pred"]
    confs = rn_seed0_test["confidences"]

    correct_samples = [
        (str(test_df.iloc[i]["filepath"]), y_true[i], y_pred[i], confs[i])
        for i in range(len(y_true))
        if y_true[i] == y_pred[i]
    ]
    wrong_samples = [
        (str(test_df.iloc[i]["filepath"]), y_true[i], y_pred[i], confs[i])
        for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ]
    # Pick 8 diverse correct (one per class across sorted order) and up to 8 wrong (highest confidence mistakes)
    seen_cls = set()
    diverse_correct = []
    for item in correct_samples:
        if item[1] not in seen_cls:
            diverse_correct.append(item)
            seen_cls.add(item[1])
        if len(diverse_correct) == 8:
            break
    if len(diverse_correct) < 8:
        diverse_correct = correct_samples[:8]

    wrong_sorted = sorted(wrong_samples, key=lambda x: x[3], reverse=True)[:8]
    gradcam_samples = diverse_correct + wrong_sorted

    gradcam_meta = save_gradcam_grid(
        model=rn_model,
        target_layer=rn_model.layer4[-1],
        samples=gradcam_samples,
        root_dir=project_root,
        transform=build_stage2_transforms(int(cfg["data"]["image_size"]), is_train=False),
        class_names=class_names,
        device=device,
        out_path=project_root / "figures" / "gradcam_8correct_8wrong.png",
    )

    acc_diff = resnet_agg["accuracy_mean"] - scratch_agg["accuracy_mean"]
    f1_diff = resnet_agg["macro_f1_mean"] - scratch_agg["macro_f1_mean"]

    summary = {
        "device": str(device),
        "seeds": seeds,
        "loss_comparison_val_seed42": {
            "plain_ce": val_plain["best_val_metrics"],
            "class_balanced_ce": val_cb["best_val_metrics"],
            "chosen_loss": chosen_loss,
        },
        "scratch_cnn_test_3seed": scratch_agg,
        "resnet18_test_3seed": resnet_agg,
        "winner_comparison": {
            "winner": "resnet18" if acc_diff > 0 else "scratch_cnn",
            "accuracy_diff_resnet_minus_scratch": acc_diff,
            "macro_f1_diff_resnet_minus_scratch": f1_diff,
        },
        "resnet18_seed42_top10_confused_pairs": rn_top10_confused,
        "scratch_cnn_seed42_top10_confused_pairs": sc_top10_confused,
        "gradcam_samples": gradcam_meta,
    }
    (project_root / "results" / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== STAGE 2 FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

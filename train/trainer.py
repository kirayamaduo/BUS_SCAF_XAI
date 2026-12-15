"""End-to-end AMP training & evaluation runner for SCAFMultiTaskUNet (E1-E6)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from eval.metrics import compute_classification_metrics, compute_segmentation_metrics
from models.scaf_unet import ABLATION_PRESETS, build_model
from train.losses import MultiTaskCompositeLoss


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_inverse_freq_alpha(labels: List[int]) -> Tuple[float, float]:
    n0 = sum(1 for y in labels if y == 0)
    n1 = sum(1 for y in labels if y == 1)
    total = max(n0 + n1, 1)
    return (n1 / total, n0 / total)


def train_and_evaluate(
    experiment: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_labels: List[int],
    epochs: int = 12,
    lr: float = 3e-4,
    pretrained: bool = False,
    seed: int = 42,
    save_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Train one ablation configuration with CUDA AMP and track all metrics per epoch."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ABLATION_PRESETS[experiment]
    model = build_model(experiment, pretrained=pretrained).to(device)

    alpha = compute_inverse_freq_alpha(train_labels)
    criterion = MultiTaskCompositeLoss(
        task_mode=cfg.task_mode, eta=0.5, lambda_seg=0.5, lambda_cls=0.5, class_alpha=alpha
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, float]] = []
    best_score = -1.0
    best_state = None
    best_metrics: Dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        for x, m, y in train_loader:
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss_d = criterion(out, masks=m, labels=y)
                loss = loss_d["loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        pred_masks_all, gt_masks_all = [], []
        pred_probs_all, gt_labels_all = [], []

        with torch.no_grad():
            for x, m, y in val_loader:
                x = x.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x)
                    loss_d = criterion(out, masks=m, labels=y)
                val_loss += float(loss_d["loss"].item())
                val_batches += 1
                if "seg_prob" in out:
                    pred_masks_all.append(out["seg_prob"][:, 0].float().cpu().numpy())
                    gt_masks_all.append(m[:, 0].float().cpu().numpy())
                if "cls_prob" in out:
                    pred_probs_all.append(out["cls_prob"].float().cpu().numpy())
                    gt_labels_all.append(y.cpu().numpy())

        ep_rec: Dict[str, float] = {
            "epoch": epoch,
            "train_loss": tr_loss / max(n_batches, 1),
            "val_loss": val_loss / max(val_batches, 1),
        }
        if pred_masks_all:
            seg_m = compute_segmentation_metrics(
                np.concatenate(pred_masks_all, axis=0),
                np.concatenate(gt_masks_all, axis=0),
                include_hd95=False,
            )
            ep_rec.update(seg_m)
        if pred_probs_all:
            cls_m = compute_classification_metrics(
                np.concatenate(pred_probs_all, axis=0), np.concatenate(gt_labels_all, axis=0)
            )
            ep_rec.update(cls_m)

        # Selection score: mean(Dice, ROC-AUC) for joint models
        if cfg.task_mode == "joint":
            score = 0.5 * (ep_rec.get("dice", 0.0) + np.nan_to_num(ep_rec.get("roc_auc", 0.0)))
        elif cfg.task_mode == "seg":
            score = ep_rec.get("dice", 0.0)
        else:
            score = float(np.nan_to_num(ep_rec.get("roc_auc", 0.0)))

        ep_rec["selection_score"] = float(score)
        if cfg.use_scaf:
            for k, v in model.get_scaf_rhos().items():
                ep_rec[f"rho_{k}"] = v
        history.append(ep_rec)
        print(f"  [{experiment}] ep {epoch:02d}/{epochs} | loss={ep_rec['train_loss']:.3f}/{ep_rec['val_loss']:.3f} | dice={ep_rec.get('dice',0):.3f} | auc={ep_rec.get('roc_auc',0):.3f}", flush=True)

        if score > best_score:
            best_score = score
            best_metrics = dict(ep_rec)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, save_dir / f"{experiment}_best.pt")
            with open(save_dir / f"{experiment}_history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    return {
        "experiment": experiment,
        "model": model,
        "history": history,
        "best_metrics": best_metrics,
        "scaf_rhos": model.get_scaf_rhos(),
    }

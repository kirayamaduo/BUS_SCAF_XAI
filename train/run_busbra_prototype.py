"""Real BUS-BRA Fold-1 prototype training (E3 Baseline vs E6 Full SCAF+MaskPool)
+ Zero-shot external validation on BUSI (n=628)
+ Real Dual-Level Grad-CAM, EPG, CAM-IoU, and 20-step Deletion/Insertion AUC.

Preloads resized 256x256 scans into RAM once to eliminate Windows disk I/O overhead.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from eval.metrics import compute_classification_metrics, compute_segmentation_metrics
from train.trainer import set_seed, train_and_evaluate
from xai.gradcam import (
    DualLevelGradCAM,
    compute_deletion_insertion_auc,
    compute_epg_and_cam_iou,
)


class CachedBUSDataset(Dataset):
    """RAM-cached 256x256 ultrasound image & binary mask dataset with synchronized augmentation."""

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        labels: List[int],
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.augment = augment
        self.labels = np.array(labels, dtype=np.int64)
        n = len(image_paths)
        self.imgs = np.empty((n, image_size, image_size), dtype=np.uint8)
        self.masks = np.empty((n, image_size, image_size), dtype=np.uint8)
        for i, (ip, mp) in enumerate(zip(image_paths, mask_paths)):
            im = Image.open(ip).convert("L").resize((image_size, image_size), Image.BILINEAR)
            mk = Image.open(mp).convert("L").resize((image_size, image_size), Image.NEAREST)
            self.imgs[i] = np.asarray(im, dtype=np.uint8)
            self.masks[i] = (np.asarray(mk, dtype=np.uint8) > 0).astype(np.uint8)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.imgs[idx].astype(np.float32) / 255.0
        msk = self.masks[idx].astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()
                msk = np.flip(msk, axis=1).copy()
            if np.random.rand() < 0.4:
                gain = np.random.uniform(0.88, 1.12)
                bias = np.random.uniform(-0.06, 0.06)
                img = np.clip(img * gain + bias, 0.0, 1.0)
            if np.random.rand() < 0.3:
                # Random 90-deg-free small shift via roll within +/-8 px
                dy = np.random.randint(-8, 9)
                dx = np.random.randint(-8, 9)
                img = np.roll(img, shift=(dy, dx), axis=(0, 1))
                msk = np.roll(msk, shift=(dy, dx), axis=(0, 1))

        # 3-channel standardized tensor for ResNet-34
        rgb = np.stack([img, img, img], axis=0)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        rgb = (rgb - mean) / std
        return (
            torch.from_numpy(rgb),
            torch.from_numpy(msk).unsqueeze(0),
            torch.tensor(int(self.labels[idx]), dtype=torch.long),
        )


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    pred_masks, gt_masks, pred_probs, gt_labels = [], [], [], []
    use_amp = device.type == "cuda"
    for x, m, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(x)
        pred_masks.append(out["seg_prob"][:, 0].float().cpu().numpy())
        gt_masks.append(m[:, 0].numpy())
        pred_probs.append(out["cls_prob"].float().cpu().numpy())
        gt_labels.append(y.numpy())

    res = {}
    res.update(compute_segmentation_metrics(np.concatenate(pred_masks), np.concatenate(gt_masks)))
    res.update(compute_classification_metrics(np.concatenate(pred_probs), np.concatenate(gt_labels)))
    return res


def eval_xai_subset(
    model: torch.nn.Module,
    dataset: CachedBUSDataset,
    device: torch.device,
    indices: List[int],
    steps: int = 20,
) -> Dict[str, object]:
    cam_engine = DualLevelGradCAM(model)
    epg_cls, iou_cls, epg_seg, iou_seg = [], [], [], []
    del_cls, ins_cls, del_seg, ins_seg = [], [], [], []
    samples = []

    for idx in indices:
        x, m, y = dataset[idx]
        xi = x.unsqueeze(0).to(device)
        mi = m[0].numpy()
        yi = int(y.item())

        c_cls, meta_cls = cam_engine.compute(xi, task="cls")
        c_seg, meta_seg = cam_engine.compute(xi, task="seg")
        lc = compute_epg_and_cam_iou(c_cls, mi)
        ls = compute_epg_and_cam_iou(c_seg, mi)
        fc = compute_deletion_insertion_auc(model, xi, c_cls, task="cls", steps=steps)
        fs = compute_deletion_insertion_auc(model, xi, c_seg, task="seg", steps=steps)

        epg_cls.append(lc["epg"])
        iou_cls.append(lc["cam_iou"])
        epg_seg.append(ls["epg"])
        iou_seg.append(ls["cam_iou"])
        del_cls.append(fc["deletion_auc"])
        ins_cls.append(fc["insertion_auc"])
        del_seg.append(fs["deletion_auc"])
        ins_seg.append(fs["insertion_auc"])

        with torch.no_grad():
            pred_p = model(xi)["seg_prob"][0, 0].cpu().numpy()

        samples.append(
            {
                "idx": idx,
                "label": yi,
                "cls_prob": meta_cls["cls_prob"],
                "img_norm": x.numpy(),
                "gt_mask": mi,
                "pred_mask": pred_p,
                "cam_cls": c_cls,
                "cam_seg": c_seg,
                "loc_cls": lc,
                "loc_seg": ls,
                "faith_cls": fc,
                "faith_seg": fs,
            }
        )

    return {
        "metrics": {
            "n_samples": len(indices),
            "epg_cls": round(float(np.mean(epg_cls)), 4),
            "cam_iou_cls": round(float(np.mean(iou_cls)), 4),
            "epg_seg": round(float(np.mean(epg_seg)), 4),
            "cam_iou_seg": round(float(np.mean(iou_seg)), 4),
            "del_auc_cls": round(float(np.mean(del_cls)), 4),
            "ins_auc_cls": round(float(np.mean(ins_cls)), 4),
            "del_auc_seg": round(float(np.mean(del_seg)), 4),
            "ins_auc_seg": round(float(np.mean(ins_seg)), 4),
        },
        "samples": samples,
    }


def main() -> None:
    t0 = time.perf_counter()
    set_seed(42)
    root = Path(__file__).resolve().parents[1]
    splits_dir = root / "data" / "splits"
    out_dir = root / "outputs" / "prototype_fold1"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_bra = pd.read_csv(splits_dir / "busbra_audited_5fold.csv")
    df_busi = pd.read_csv(splits_dir / "busi_audited_external.csv")

    tr_df = df_bra[df_bra["audit_fold"] != 1].reset_index(drop=True)
    va_df = df_bra[df_bra["audit_fold"] == 1].reset_index(drop=True)
    print(f"Preloading BUS-BRA (Train={len(tr_df)}, Val={len(va_df)}) & BUSI (Ext={len(df_busi)}) into RAM...")
    t_load = time.perf_counter()
    tr_ds = CachedBUSDataset(tr_df["image_path"].tolist(), tr_df["mask_path"].tolist(), tr_df["label_bin"].tolist(), image_size=256, augment=True)
    va_ds = CachedBUSDataset(va_df["image_path"].tolist(), va_df["mask_path"].tolist(), va_df["label_bin"].tolist(), image_size=256, augment=False)
    busi_ds = CachedBUSDataset(df_busi["image_path"].tolist(), df_busi["mask_path"].tolist(), df_busi["label_bin"].tolist(), image_size=256, augment=False)
    print(f"Preloaded all 2,503 scans in {time.perf_counter()-t_load:.1f}s.")

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    busi_loader = DataLoader(busi_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    # Check if ResNet-34 pretrained weights exist locally (avoid slow network stalls)
    cache_pth = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet34-b627a593.pth"
    use_pretrained = cache_pth.exists() and cache_pth.stat().st_size > 80_000_000
    print(f"ResNet-34 ImageNet init: {use_pretrained}")

    epochs = 15
    lr = 1e-3 if not use_pretrained else 3e-4

    print(f"\n--- Training E3 (Joint Baseline: standard skips + GAP) for {epochs} epochs on {device} ---")
    t_e3 = time.perf_counter()
    res_e3 = train_and_evaluate(
        "E3", tr_loader, va_loader, tr_df["label_bin"].tolist(),
        epochs=epochs, lr=lr, pretrained=use_pretrained, seed=42, save_dir=out_dir
    )
    e3_full_val = evaluate_loader(res_e3["model"].to(device), va_loader, device)
    res_e3["best_metrics"].update(e3_full_val)
    print(f"E3 done in {time.perf_counter()-t_e3:.1f}s | Val Dice={res_e3['best_metrics']['dice']:.4f}, HD95={res_e3['best_metrics']['hd95']:.1f}px, ROC-AUC={res_e3['best_metrics']['roc_auc']:.4f}, F1={res_e3['best_metrics']['f1']:.4f}")

    print(f"\n--- Training E6 (Full Proposed: Parallel SCAF + Mask-Guided Pooling) for {epochs} epochs on {device} ---")
    t_e6 = time.perf_counter()
    res_e6 = train_and_evaluate(
        "E6", tr_loader, va_loader, tr_df["label_bin"].tolist(),
        epochs=epochs, lr=lr, pretrained=use_pretrained, seed=42, save_dir=out_dir
    )
    e6_full_val = evaluate_loader(res_e6["model"].to(device), va_loader, device)
    res_e6["best_metrics"].update(e6_full_val)
    print(f"E6 done in {time.perf_counter()-t_e6:.1f}s | Val Dice={res_e6['best_metrics']['dice']:.4f}, HD95={res_e6['best_metrics']['hd95']:.1f}px, ROC-AUC={res_e6['best_metrics']['roc_auc']:.4f}, F1={res_e6['best_metrics']['f1']:.4f}")
    print(f"E6 learned SCAF rho_l: {res_e6['scaf_rhos']}")

    # Zero-shot external validation on BUSI (n=628)
    print("\n--- Zero-shot External Validation on BUSI (n=628) ---")
    e3_busi = evaluate_loader(res_e3["model"].to(device), busi_loader, device)
    e6_busi = evaluate_loader(res_e6["model"].to(device), busi_loader, device)
    print(f"E3 External BUSI -> Dice={e3_busi['dice']:.4f}, IoU={e3_busi['iou']:.4f}, HD95={e3_busi['hd95']:.1f}px, ROC-AUC={e3_busi['roc_auc']:.4f}, Acc={e3_busi['accuracy']:.4f}")
    print(f"E6 External BUSI -> Dice={e6_busi['dice']:.4f}, IoU={e6_busi['iou']:.4f}, HD95={e6_busi['hd95']:.1f}px, ROC-AUC={e6_busi['roc_auc']:.4f}, Acc={e6_busi['accuracy']:.4f}")

    # Dual-level Grad-CAM + quantitative XAI on balanced subset (10 malignant + 10 benign)
    ben_idx = va_df.index[va_df["label_bin"] == 0].tolist()[:10]
    mal_idx = va_df.index[va_df["label_bin"] == 1].tolist()[:10]
    xai_idx = mal_idx + ben_idx
    print(f"\n--- Running Dual-Level Grad-CAM & Perturbation Faithfulness (n={len(xai_idx)} BUS-BRA val scans) ---")
    xai_e3 = eval_xai_subset(res_e3["model"].to(device), va_ds, device, xai_idx, steps=20)
    xai_e6 = eval_xai_subset(res_e6["model"].to(device), va_ds, device, xai_idx, steps=20)
    print("E3 XAI:", xai_e3["metrics"])
    print("E6 XAI:", xai_e6["metrics"])

    summary = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pretrained_resnet34": use_pretrained,
        "fold": 1,
        "epochs": epochs,
        "train_scans": len(tr_df),
        "val_scans": len(va_df),
        "external_busi_scans": len(df_busi),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "E3_busbra_val": res_e3["best_metrics"],
        "E6_busbra_val": res_e6["best_metrics"],
        "E6_scaf_rhos": res_e6["scaf_rhos"],
        "E3_busi_external": e3_busi,
        "E6_busi_external": e6_busi,
        "E3_xai_subset20": xai_e3["metrics"],
        "E6_xai_subset20": xai_e6["metrics"],
    }
    with open(out_dir / "prototype_fold1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Figure 1: Convergence + Internal vs External bar comparison
    ep = [r["epoch"] for r in res_e6["history"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), dpi=220)

    axes[0].plot(ep, [r["dice"] for r in res_e3["history"]], "-o", ms=3.5, color="#3B82F6", label="E3 Baseline (GAP)")
    axes[0].plot(ep, [r["dice"] for r in res_e6["history"]], "-s", ms=3.5, color="#1E3A8A", label="E6 Full (SCAF+MaskPool)")
    axes[0].set_title("BUS-BRA Fold-1 Val Dice", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice Score")
    axes[0].set_ylim(0.15, 0.95)
    axes[0].grid(alpha=0.35, linestyle="--")
    axes[0].legend(fontsize=8)

    axes[1].plot(ep, [r["roc_auc"] for r in res_e3["history"]], "-o", ms=3.5, color="#3B82F6", label="E3 Baseline (GAP)")
    axes[1].plot(ep, [r["roc_auc"] for r in res_e6["history"]], "-s", ms=3.5, color="#1E3A8A", label="E6 Full (SCAF+MaskPool)")
    axes[1].set_title("BUS-BRA Fold-1 Val ROC-AUC", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.45, 0.98)
    axes[1].grid(alpha=0.35, linestyle="--")
    axes[1].legend(fontsize=8)

    cats = ["BUS-BRA\nDice", "BUS-BRA\nROC-AUC", "BUSI Ext\nDice", "BUSI Ext\nROC-AUC"]
    e3_vals = [res_e3["best_metrics"]["dice"], res_e3["best_metrics"]["roc_auc"], e3_busi["dice"], e3_busi["roc_auc"]]
    e6_vals = [res_e6["best_metrics"]["dice"], res_e6["best_metrics"]["roc_auc"], e6_busi["dice"], e6_busi["roc_auc"]]
    x_pos = np.arange(len(cats))
    w = 0.34
    b1 = axes[2].bar(x_pos - w / 2, e3_vals, w, color="#60A5FA", edgecolor="#1E3A8A", linewidth=0.6, label="E3 Baseline")
    b2 = axes[2].bar(x_pos + w / 2, e6_vals, w, color="#1E3A8A", edgecolor="#0F172A", linewidth=0.6, label="E6 Proposed")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(cats, fontsize=8.5)
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_ylabel("Score", fontsize=9.5, fontweight="bold")
    axes[2].set_title("Internal (Fold 1) vs External (BUSI)", fontsize=10.5, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.35, linestyle="--")
    axes[2].legend(fontsize=8)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig_busbra_prototype_results.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Qualitative Dual-Level Grad-CAM on 2 real BUS-BRA patients
    mal_samps = [s for s in xai_e6["samples"] if s["label"] == 1]
    ben_samps = [s for s in xai_e6["samples"] if s["label"] == 0]

    def seg_dice(s):
        p = s["pred_mask"] >= 0.5
        g = s["gt_mask"] >= 0.5
        return (2.0 * np.sum(p & g)) / max(np.sum(p) + np.sum(g), 1.0)

    mal_best = max(mal_samps, key=lambda s: seg_dice(s) + s["cls_prob"] + s["loc_seg"]["epg"])
    ben_best = max(ben_samps, key=lambda s: seg_dice(s) + (1.0 - s["cls_prob"]) + s["loc_seg"]["epg"])

    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]

    def norm01(a: np.ndarray) -> np.ndarray:
        mx = float(np.max(a))
        return a / mx if mx > 1e-8 else a

    fig, axes = plt.subplots(2, 5, figsize=(13.6, 5.2), dpi=220)
    for row, (tag, s) in enumerate([("Malignant Case", mal_best), ("Benign Case", ben_best)]):
        gray = np.clip((s["img_norm"] * std + mean)[0], 0, 1)
        gt = s["gt_mask"]
        pm = s["pred_mask"]
        p_bin = pm >= 0.5
        dice_s = seg_dice(s)

        axes[row, 0].imshow(gray, cmap="gray")
        axes[row, 0].contour(gt, levels=[0.5], colors="#22C55E", linewidths=1.5)
        axes[row, 0].set_title(f"{tag}\nUS Scan + GT Mask", fontsize=9, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gray, cmap="gray")
        axes[row, 1].imshow(pm, cmap="Blues", alpha=0.5)
        axes[row, 1].contour(p_bin, levels=[0.5], colors="#FACC15", linewidths=1.3)
        axes[row, 1].set_title(f"E6 Pred (Dice={dice_s:.2f})\np(Mal)={s['cls_prob']:.2f}", fontsize=9, fontweight="bold")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(gray, cmap="gray")
        axes[row, 2].imshow(norm01(s["cam_seg"]), cmap="jet", alpha=0.5)
        axes[row, 2].set_title(f"Decoder CAM (D2)\nEPG={s['loc_seg']['epg']:.2f}", fontsize=9, fontweight="bold")
        axes[row, 2].axis("off")

        axes[row, 3].imshow(gray, cmap="gray")
        axes[row, 3].imshow(norm01(s["cam_cls"]), cmap="jet", alpha=0.5)
        axes[row, 3].set_title(f"Bottleneck CAM (Fb)\nEPG={s['loc_cls']['epg']:.2f}", fontsize=9, fontweight="bold")
        axes[row, 3].axis("off")

        fc = s["faith_cls"]
        axes[row, 4].plot(fc["fractions"], fc["del_curve"], "-o", ms=2.8, color="#DC2626", label=f"Del={fc['deletion_auc']:.2f}")
        axes[row, 4].plot(fc["fractions"], fc["ins_curve"], "-s", ms=2.8, color="#16A34A", label=f"Ins={fc['insertion_auc']:.2f}")
        axes[row, 4].set_title("Cls Faithfulness (K=20)", fontsize=9, fontweight="bold")
        axes[row, 4].set_xlabel("Perturbed Frac", fontsize=8)
        axes[row, 4].set_ylabel("Target Prob", fontsize=8)
        axes[row, 4].set_ylim(-0.03, 1.05)
        axes[row, 4].grid(alpha=0.35, linestyle="--")
        axes[row, 4].legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_busbra_xai_qualitative.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nALL DONE in {summary['elapsed_sec']}s! Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()

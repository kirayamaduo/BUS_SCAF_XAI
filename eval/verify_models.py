"""Verify E1-E6 architectures, GPU latency/VRAM, autograd mask-to-decoder gradient flow, and Grad-CAM."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.scaf_unet import ABLATION_PRESETS, build_model
from train.losses import MultiTaskCompositeLoss
from xai.gradcam import DualLevelGradCAM, compute_deletion_insertion_auc, compute_epg_and_cam_iou


def benchmark_all_ablations(out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running E1-E6 verification on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    x = torch.randn(4, 3, 256, 256, device=device)
    masks = (torch.rand(4, 1, 256, 256, device=device) > 0.7).float()
    labels = torch.tensor([0, 1, 0, 1], device=device)

    results = {}
    for exp_id in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        model = build_model(exp_id, pretrained=False).to(device)
        cfg = ABLATION_PRESETS[exp_id]
        criterion = MultiTaskCompositeLoss(task_mode=cfg.task_mode).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        scaf_params = sum(p.numel() for p in model.scaf_blocks.parameters())

        # Warmup + forward/backward check
        model.train()
        out = model(x, return_features=True)
        loss_dict = criterion(out, masks=masks, labels=labels)
        loss_dict["loss"].backward()

        # Verify end-to-end gradient flow from classification Focal loss ONLY into seg decoder
        cls_to_seg_grad_norm = 0.0
        if cfg.task_mode == "joint":
            model.zero_grad(set_to_none=True)
            out2 = model(x)
            l_cls_only = criterion.focal(out2["cls_logits"], labels)
            l_cls_only.backward()
            grad_sq = 0.0
            for p in model.final_up.parameters():
                if p.grad is not None:
                    grad_sq += float(p.grad.detach().pow(2).sum().item())
            cls_to_seg_grad_norm = float(np.sqrt(grad_sq))

        # Measure inference latency (batch=1, 256x256)
        model.eval()
        x1 = torch.randn(1, 3, 256, 256, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        with torch.no_grad():
            for _ in range(5):
                _ = model(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_runs = 30
            for _ in range(n_runs):
                _ = model(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
            peak_mem_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device.type == "cuda"
                else 0.0
            )

        # Dual-level Grad-CAM verification for E6
        xai_check = {}
        if exp_id == "E6":
            cam_engine = DualLevelGradCAM(model)
            cam_cls, meta_cls = cam_engine.compute(x1, task="cls")
            cam_seg, meta_seg = cam_engine.compute(x1, task="seg")
            gt_dummy = np.zeros((256, 256), dtype=np.float32)
            gt_dummy[80:176, 80:176] = 1.0
            xai_check = {
                "cam_cls_shape": list(cam_cls.shape),
                "cam_seg_shape": list(cam_seg.shape),
                "epg_cls_unit": compute_epg_and_cam_iou(cam_cls, gt_dummy)["epg"],
                "del_ins_cls_unit": {
                    k: v
                    for k, v in compute_deletion_insertion_auc(
                        model, x1, cam_cls, task="cls", steps=10
                    ).items()
                    if k in ("deletion_auc", "insertion_auc")
                },
            }

        results[exp_id] = {
            "task_mode": cfg.task_mode,
            "use_scaf": cfg.use_scaf,
            "use_mask_pooling": cfg.use_mask_pooling,
            "total_params": total_params,
            "total_params_m": round(total_params / 1e6, 3),
            "scaf_params": scaf_params,
            "latency_ms": round(latency_ms, 2),
            "peak_vram_mb": round(peak_mem_mb, 1),
            "cls_to_seg_grad_norm": round(cls_to_seg_grad_norm, 6),
            "xai_check": xai_check,
        }
        print(
            f"  {exp_id}: params={total_params/1e6:.3f}M (SCAF={scaf_params:,}) | "
            f"latency={latency_ms:.2f} ms | cls->seg grad={cls_to_seg_grad_norm:.6f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ablation_verification.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot E1-E6 parameter & latency comparison + autograd proof
    exps = list(results.keys())
    params_m = [results[e]["total_params_m"] for e in exps]
    lats = [results[e]["latency_ms"] for e in exps]
    grads = [results[e]["cls_to_seg_grad_norm"] for e in exps]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)
    colors = ["#64748B", "#64748B", "#2563EB", "#0EA5E9", "#059669", "#1E3A8A"]

    ax = axes[0]
    bars = ax.bar(exps, params_m, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    ax.set_ylabel("Parameters (Millions)", fontsize=10, fontweight="bold")
    ax.set_title("Model Footprint Across E1–E6 (ResNet-34)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylim(0, max(params_m) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, params_m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}M", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2 = axes[1]
    bars2 = ax2.bar(exps, lats, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_ylabel("Inference Latency (ms / 256×256 scan)", fontsize=10, fontweight="bold")
    gpu_tag = "RTX 4050 GPU" if device.type == "cuda" else "CPU"
    ax2.set_title(f"Single-Scan Inference Latency ({gpu_tag})", fontsize=11, fontweight="bold", pad=8)
    ax2.set_ylim(0, max(lats) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars2, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(lats) * 0.025, f"{v:.1f}ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "fig_ablation_benchmark.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved verification results & chart to {out_dir}")
    return results


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "verification"
    benchmark_all_ablations(out_dir)

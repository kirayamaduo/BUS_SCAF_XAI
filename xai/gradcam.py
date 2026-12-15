"""Dual-level Grad-CAM and quantitative XAI evaluation (Equations 3-21 to 3-26).

- Classification Grad-CAM: predicted-class logit at shared pre-gating bottleneck F_b
- Segmentation Grad-CAM: mean foreground logit over predicted region R_i at penultimate decoder D_2
- Localisation metrics: Energy-based Pointing Game (EPG) and CAM-IoU (tau_CAM = 0.5)
- Faithfulness metrics: Gaussian-blur Deletion AUC and Insertion AUC (K = 20 steps)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


class DualLevelGradCAM:
    """Computes classification (bottleneck) and segmentation (decoder) Grad-CAM maps."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def compute(
        self, x: torch.Tensor, task: str = "cls", seg_threshold: float = 0.5
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Compute Grad-CAM for a single image tensor x of shape [1, 3, H, W]."""
        assert x.shape[0] == 1, "Pass one image [1, 3, H, W] at a time."
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x_req = x.clone().detach().requires_grad_(True)
        out = self.model(x_req, return_features=True)

        if task == "cls":
            feat = out["bottleneck"]
            feat.retain_grad()
            logits = out["cls_logits"]
            pred_cls = int(logits.argmax(dim=1).item())
            score = logits[0, pred_cls]
            meta = {
                "pred_cls": pred_cls,
                "cls_prob": float(out["cls_prob"].item()),
            }
        elif task == "seg":
            feat = out["dec_penultimate"]
            feat.retain_grad()
            seg_logits = out["seg_logits"][0, 0]
            seg_prob = out["seg_prob"][0, 0]
            region = seg_prob >= seg_threshold
            if not torch.any(region):
                flat_idx = int(seg_prob.argmax().item())
                score = seg_logits.view(-1)[flat_idx]
            else:
                score = seg_logits[region].mean()
            meta = {"pred_fg_pixels": int(region.sum().item())}
        else:
            raise ValueError(f"Unsupported task: {task}")

        score.backward()
        grads = feat.grad  # [1, C, h, w]
        weights = grads.mean(dim=(2, 3), keepdim=True)  # Eq. 3-22 beta_{ik}
        cam = F.relu((weights * feat).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(
            cam, size=x.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        cam_np = cam_up.detach().cpu().numpy()
        return cam_np, meta


def compute_epg_and_cam_iou(
    cam: np.ndarray, gt_mask: np.ndarray, tau_cam: float = 0.5
) -> Dict[str, float]:
    """Energy-based Pointing Game (EPG) and CAM-IoU (Eqs. 3-23 to 3-24)."""
    g = gt_mask >= 0.5
    total_energy = float(np.sum(cam))
    cam_max = float(np.max(cam))
    lesion_area_frac = float(np.mean(g))

    if total_energy <= 1e-12 or cam_max <= 1e-12:
        return {
            "epg": 0.0,
            "cam_iou": 0.0,
            "lesion_area_frac": lesion_area_frac,
            "all_zero_cam": 1.0,
        }

    epg = float(np.sum(cam[g]) / total_energy)
    b_mask = (cam > 0.0) & (cam >= tau_cam * cam_max)
    inter = float(np.sum(b_mask & g))
    union = float(np.sum(b_mask | g))
    cam_iou = inter / max(union, 1.0)
    return {
        "epg": epg,
        "cam_iou": cam_iou,
        "lesion_area_frac": lesion_area_frac,
        "all_zero_cam": 0.0,
    }


@torch.no_grad()
def compute_deletion_insertion_auc(
    model: torch.nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    task: str = "cls",
    steps: int = 20,
    blur_sigma: float = 5.0,
    seg_threshold: float = 0.5,
) -> Dict[str, float]:
    """Gaussian-blur Deletion & Insertion AUC curves (Eqs. 3-25 to 3-26)."""
    model.eval()
    device = x.device
    x_np = x[0].detach().cpu().numpy()  # [3, H, W]
    x_blur_np = np.stack([gaussian_filter(ch, sigma=blur_sigma) for ch in x_np], axis=0)
    x_blur = torch.from_numpy(x_blur_np).unsqueeze(0).to(device=device, dtype=x.dtype)

    # Fix original predicted class or predicted foreground region R_i
    orig_out = model(x)
    pred_cls = int(orig_out["cls_logits"].argmax(dim=1).item()) if "cls_logits" in orig_out else 1
    if "seg_prob" in orig_out:
        orig_seg_prob = orig_out["seg_prob"][0, 0]
        region = orig_seg_prob >= seg_threshold
        if not torch.any(region):
            idx = int(orig_seg_prob.argmax().item())
            region = torch.zeros_like(orig_seg_prob, dtype=torch.bool)
            region.view(-1)[idx] = True
    else:
        region = None

    h, w = cam.shape
    n_pix = h * w
    # Stable descending sort with fixed raster tie-breaking
    order = np.argsort(-cam.reshape(-1), kind="mergesort")

    fractions = []
    del_scores = []
    ins_scores = []

    for j in range(steps + 1):
        k = int(round(j * n_pix / steps))
        mask_flat = np.zeros(n_pix, dtype=np.float32)
        if k > 0:
            mask_flat[order[:k]] = 1.0
        t_mask = torch.from_numpy(mask_flat.reshape(1, 1, h, w)).to(device=device, dtype=x.dtype)

        x_del = (1.0 - t_mask) * x + t_mask * x_blur
        x_ins = t_mask * x + (1.0 - t_mask) * x_blur

        out_del = model(x_del)
        out_ins = model(x_ins)

        if task == "cls":
            f_del = float(F.softmax(out_del["cls_logits"], dim=1)[0, pred_cls].item())
            f_ins = float(F.softmax(out_ins["cls_logits"], dim=1)[0, pred_cls].item())
        else:
            f_del = float(out_del["seg_prob"][0, 0][region].mean().item())
            f_ins = float(out_ins["seg_prob"][0, 0][region].mean().item())

        fractions.append(k / n_pix)
        del_scores.append(f_del)
        ins_scores.append(f_ins)

    # Trapezoidal integration (Eq. 3-26)
    _trapz = getattr(np, "trapezoid", np.trapz)
    del_auc = float(_trapz(del_scores, fractions))
    ins_auc = float(_trapz(ins_scores, fractions))
    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "fractions": fractions,
        "del_curve": del_scores,
        "ins_curve": ins_scores,
    }


@torch.inference_mode()
def paired_faithfulness(model, x, cams, seed, micro_batch, repeats=3,
                        steps=20, blur_sigma=5.0, classification_only=False):
    """Both heads, same random rankings across tasks/models. Single original scan."""
    model.eval()
    assert x.shape[0] == 1 and micro_batch >= 1
    original = model(x)
    target = int(original["cls_prob"].item() >= .5)
    prob = original["seg_prob"][0, 0]
    region = prob >= .5
    if not region.any():
        region.view(-1)[prob.argmax()] = True
    blur = gaussian_filter(x[0].cpu().numpy(), sigma=(0, blur_sigma, blur_sigma))
    blurred = torch.from_numpy(blur).to(x)[None]
    h, w = region.shape
    n = h * w
    rng = np.random.default_rng(seed)
    names = tuple(cams) if classification_only else ("cls", "seg")
    orders = {k: np.argsort(-cams[k].ravel(), kind="stable") for k in names}
    orders.update({f"random_{j}": rng.permutation(n) for j in range(repeats)})
    ranks = np.empty((len(orders), n), dtype=np.int32)
    for i, order in enumerate(orders.values()):
        ranks[i, order] = np.arange(n)
    ranks = torch.from_numpy(ranks.reshape(-1, 1, h, w)).to(x.device)
    cuts = np.rint(np.linspace(0, n, steps + 1)).astype(np.int32)
    # Only intermediate steps vary by ranking. Share identical endpoints.
    points = [(-1, 0, False), (-1, n, False)]
    points.extend((i, k, ins) for i in range(len(orders))
                  for ins in (False, True) for k in cuts[1:-1])
    meta = torch.tensor(points, device=x.device, dtype=torch.int32)
    scores = []
    for b in meta.split(micro_batch):
        selected = ranks[b[:, 0].long()] < b[:, 1, None, None, None]
        replace = selected.logical_xor(b[:, 2, None, None, None].bool())
        out = model(torch.where(replace, blurred, x))
        cls = F.softmax(out["cls_logits"], dim=1)[:, target]
        seg = (out["seg_prob"][:, 0] * region).sum((1, 2)) / region.sum()
        scores.append(torch.stack((cls, seg), dim=1))
    values = torch.cat(scores).cpu().numpy().astype(float)
    middle = values[2:].reshape(len(orders), 2, steps - 1, 2)
    fractions = cuts / n
    results = {}
    for i, name in enumerate(orders):
        for col, task in enumerate(("cls", "seg")):
            if classification_only and task != "cls":
                continue
            if not classification_only and name != task and not name.startswith("random_"):
                continue
            label = "gradcam" if name == task else name
            series = {}
            for j, action in enumerate(("del", "ins")):
                y = np.r_[values[j, col], middle[i, j, :, col], values[1-j, col]]
                series[action + "_curve"] = y.tolist()
                series[action + "_auc"] = float(np.dot(np.diff(fractions), (y[1:]+y[:-1])*.5))
            results.setdefault(task, {})[label] = series
    return fractions.tolist(), results

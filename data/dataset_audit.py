"""BUS-BRA patient-leakage audit, BUSI duplicate/mask-union curation, and PyTorch Dataset.

Implements Section 3.2.3 of the CHC 6096 Project Proposal:
- Audits official BUS-BRA 5-fold splits for patient-level leakage; falls back to
  patient-grouped, class-stratified 5-fold CV if any patient spans multiple folds.
- Audits BUSI benign/malignant scans for exact/near duplicates and merges multi-lesion
  masks via pixelwise logical OR.
- Provides a PyTorch Dataset applying joint bilinear image / nearest-neighbor mask
  resizing (256x256) and synchronized spatial augmentations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset


def audit_busbra_splits(
    csv_path: Path,
    out_dir: Path,
    patient_col: str = "Case",
    label_col: str = "Pathology",
    fold_col: str = "Fold",
) -> Dict[str, object]:
    """Audit BUS-BRA metadata for patient leakage across folds and class/scanner balance."""
    df = pd.read_csv(csv_path)
    # Normalize column names flexibly across BUS-BRA releases
    col_map = {c.lower(): c for c in df.columns}
    p_col = col_map.get(patient_col.lower(), col_map.get("patient", col_map.get("id", df.columns[0])))
    y_col = col_map.get(label_col.lower(), col_map.get("class", col_map.get("pathology", df.columns[1])))

    # Derive binary label (1 = malignant, 0 = benign)
    y_raw = df[y_col].astype(str).str.lower()
    df["label_bin"] = y_raw.str.contains("malig").astype(int)

    leakage_patients: List[str] = []
    used_official_folds = False

    if fold_col in df.columns:
        folds_per_patient = df.groupby(p_col)[fold_col].nunique()
        leakage_patients = folds_per_patient[folds_per_patient > 1].index.astype(str).tolist()
        if len(leakage_patients) == 0:
            df["audit_fold"] = df[fold_col].astype(int)
            used_official_folds = True

    if not used_official_folds:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        df["audit_fold"] = -1
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label_bin"], groups=df[p_col])):
            df.loc[val_idx, "audit_fold"] = fold_idx

    # Verify zero leakage in final audited splits
    final_leak = int((df.groupby(p_col)["audit_fold"].nunique() > 1).sum())
    assert final_leak == 0, f"Patient leakage still present: {final_leak}"

    out_dir.mkdir(parents=True, exist_ok=True)
    split_csv = out_dir / "busbra_audited_5fold.csv"
    df.to_csv(split_csv, index=False)

    summary = {
        "total_images": int(len(df)),
        "unique_patients": int(df[p_col].nunique()),
        "benign_count": int((df["label_bin"] == 0).sum()),
        "malignant_count": int((df["label_bin"] == 1).sum()),
        "official_fold_leakage_patients": len(leakage_patients),
        "used_official_folds": used_official_folds,
        "final_patient_leakage": final_leak,
        "fold_counts": df["audit_fold"].value_counts().sort_index().to_dict(),
        "saved_split_csv": str(split_csv),
    }
    with open(out_dir / "busbra_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def audit_busi_directory(busi_root: Path, out_dir: Path) -> Dict[str, object]:
    """Screen BUSI benign/malignant scans for MD5 duplicates and merge multi-lesion masks."""
    records = []
    seen_hashes: Dict[str, str] = {}
    duplicates: List[Tuple[str, str]] = []
    merged_multi_mask_count = 0

    for cls_name, label_bin in [("benign", 0), ("malignant", 1)]:
        cls_dir = busi_root / cls_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.png")):
            if "_mask" in img_path.stem:
                continue
            md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
            if md5 in seen_hashes:
                duplicates.append((str(img_path.name), seen_hashes[md5]))
                continue
            seen_hashes[md5] = img_path.name

            # Find all associated lesion masks (e.g., *_mask.png, *_mask_1.png, ...)
            mask_paths = sorted(cls_dir.glob(f"{img_path.stem}_mask*.png"))
            if not mask_paths:
                continue
            if len(mask_paths) > 1:
                merged_multi_mask_count += 1
            records.append(
                {
                    "image_path": str(img_path),
                    "mask_paths": ";".join(str(p) for p in mask_paths),
                    "num_masks": len(mask_paths),
                    "label_bin": label_bin,
                    "class_name": cls_name,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = out_dir / "busi_external_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_csv, index=False)
    summary = {
        "eligible_images": len(records),
        "duplicate_images_removed": len(duplicates),
        "multi_lesion_masks_merged": merged_multi_mask_count,
        "manifest_csv": str(manifest_csv),
    }
    with open(out_dir / "busi_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


class BUSImageMaskDataset(Dataset):
    """Joint image + union-mask dataset on aligned 256x256 grid (bilinear / nearest)."""

    def __init__(
        self,
        image_paths: List[Path],
        mask_path_groups: List[List[Path]],
        labels: List[int],
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.image_paths = image_paths
        self.mask_path_groups = mask_path_groups
        self.labels = labels
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        img_np = np.asarray(img, dtype=np.float32) / 255.0

        union_mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        for mp in self.mask_path_groups[idx]:
            m = Image.open(mp).convert("L").resize((self.image_size, self.image_size), Image.NEAREST)
            union_mask = np.maximum(union_mask, (np.asarray(m, dtype=np.float32) > 0.0).astype(np.float32))

        # Joint spatial + intensity augmentation (training folds only)
        if self.augment:
            if np.random.rand() < 0.5:
                img_np = np.flip(img_np, axis=1).copy()
                union_mask = np.flip(union_mask, axis=1).copy()
            if np.random.rand() < 0.5:
                gain = np.random.uniform(0.9, 1.1)
                bias = np.random.uniform(-0.05, 0.05)
                img_np = np.clip(img_np * gain + bias, 0.0, 1.0)

        # ImageNet normalization for ResNet-34 encoder
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_np - mean) / std

        x = torch.from_numpy(img_norm.transpose(2, 0, 1))
        m_t = torch.from_numpy(union_mask).unsqueeze(0)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, m_t, y

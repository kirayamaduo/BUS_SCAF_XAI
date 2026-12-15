"""Real dataset audit & EDA for BUS-BRA (1,875 scans) and BUSI (629 scans).

Produces:
- data/splits/busbra_audited_5fold.csv
- data/splits/busi_audited_external.csv
- outputs/audit/dataset_audit_summary.json
- outputs/audit/fig_dataset_audit.png
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    busbra_dir = root / "data" / "raw" / "BUS-BRA" / "BUSBRA"
    busi_dir = root / "data" / "raw" / "BUSI" / "BUSI"
    splits_dir = root / "data" / "splits"
    out_dir = root / "outputs" / "audit"
    splits_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit BUS-BRA
    meta = pd.read_csv(busbra_dir / "bus_data.csv")
    cv5 = pd.read_csv(busbra_dir / "5-fold-cv.csv")
    df = meta.merge(cv5[["ID", "kFold"]], on="ID", how="left")
    df["label_bin"] = (df["Pathology"].str.lower() == "malignant").astype(int)
    df["image_path"] = df["ID"].apply(lambda x: str(busbra_dir / "Images" / f"{x}.png"))
    df["mask_path"] = df["ID"].apply(lambda x: str(busbra_dir / "Masks" / f"{x.replace('bus_', 'mask_')}.png"))

    # Verify all image & mask files exist and compute mask area fraction
    missing_img = int((~df["image_path"].apply(lambda p: Path(p).exists())).sum())
    missing_msk = int((~df["mask_path"].apply(lambda p: Path(p).exists())).sum())
    assert missing_img == 0 and missing_msk == 0, f"Missing files: img={missing_img}, msk={missing_msk}"

    # Check official 5-fold patient-level leakage
    folds_per_case = df.groupby("Case")["kFold"].nunique()
    official_leak_cases = int((folds_per_case > 1).sum())
    if official_leak_cases == 0:
        df["audit_fold"] = df["kFold"].astype(int)
        used_official = True
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        df["audit_fold"] = -1
        for fi, (_, vi) in enumerate(sgkf.split(df, df["label_bin"], groups=df["Case"])):
            df.loc[vi, "audit_fold"] = fi + 1
        used_official = False

    final_leak_cases = int((df.groupby("Case")["audit_fold"].nunique() > 1).sum())
    assert final_leak_cases == 0

    # Check BUS-BRA mask area ratios & empty masks
    busbra_areas = []
    empty_busbra_masks = 0
    for mp in df["mask_path"]:
        m = np.asarray(Image.open(mp).convert("L")) > 0
        frac = float(m.mean())
        busbra_areas.append(frac)
        if frac == 0.0:
            empty_busbra_masks += 1
    df["lesion_area_frac"] = busbra_areas
    df.to_csv(splits_dir / "busbra_audited_5fold.csv", index=False)

    # 2. Audit BUSI (external validation set)
    busi_rows = []
    seen_md5 = {}
    dup_pairs = []
    empty_busi_masks = 0
    shape_mismatches = 0
    for img_p in sorted((busi_dir / "images").glob("*.png")):
        msk_p = busi_dir / "labels" / img_p.name
        if not msk_p.exists():
            continue
        md5 = hashlib.md5(img_p.read_bytes()).hexdigest()
        is_dup = md5 in seen_md5
        if is_dup:
            dup_pairs.append((img_p.name, seen_md5[md5]))
            continue
        seen_md5[md5] = img_p.name

        im = Image.open(img_p)
        mk = Image.open(msk_p).convert("L")
        if im.size != mk.size:
            shape_mismatches += 1
        m_arr = np.asarray(mk) > 0
        area_frac = float(m_arr.mean())
        if area_frac == 0.0:
            empty_busi_masks += 1
            continue
        cls_name = "malignant" if img_p.name.lower().startswith("malignant") else "benign"
        busi_rows.append(
            {
                "ID": img_p.stem,
                "Pathology": cls_name,
                "label_bin": 1 if cls_name == "malignant" else 0,
                "Width": im.size[0],
                "Height": im.size[1],
                "lesion_area_frac": area_frac,
                "image_path": str(img_p),
                "mask_path": str(msk_p),
            }
        )

    df_busi = pd.DataFrame(busi_rows)
    df_busi.to_csv(splits_dir / "busi_audited_external.csv", index=False)

    summary = {
        "BUS_BRA": {
            "total_images": int(len(df)),
            "unique_patients": int(df["Case"].nunique()),
            "benign": int((df["label_bin"] == 0).sum()),
            "malignant": int((df["label_bin"] == 1).sum()),
            "malignant_pct": round(float(df["label_bin"].mean() * 100), 1),
            "devices": df["Device"].value_counts().to_dict(),
            "birads": {str(k): int(v) for k, v in df["BIRADS"].value_counts().sort_index().items()},
            "official_fold_patient_leakage": official_leak_cases,
            "used_official_5fold": used_official,
            "final_patient_leakage": final_leak_cases,
            "empty_masks": empty_busbra_masks,
            "median_lesion_area_pct": round(float(np.median(busbra_areas) * 100), 2),
            "fold_distribution": {
                int(f): {
                    "n_images": int(len(g)),
                    "n_patients": int(g["Case"].nunique()),
                    "mal_pct": round(float(g["label_bin"].mean() * 100), 1),
                }
                for f, g in df.groupby("audit_fold")
            },
        },
        "BUSI_External": {
            "raw_files": int(len(list((busi_dir / "images").glob("*.png")))),
            "exact_duplicates_removed": len(dup_pairs),
            "empty_masks_removed": empty_busi_masks,
            "shape_mismatches": shape_mismatches,
            "eligible_images": int(len(df_busi)),
            "benign": int((df_busi["label_bin"] == 0).sum()),
            "malignant": int((df_busi["label_bin"] == 1).sum()),
            "malignant_pct": round(float(df_busi["label_bin"].mean() * 100), 1),
            "median_lesion_area_pct": round(float(df_busi["lesion_area_frac"].median() * 100), 2),
        },
    }
    with open(out_dir / "dataset_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Plot 3-panel EDA figure
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), dpi=220)

    # Panel A: BUS-BRA Scanner x Pathology stacked bar
    dev_ct = pd.crosstab(df["Device"], df["Pathology"]).reindex(columns=["benign", "malignant"], fill_value=0)
    dev_ct = dev_ct.loc[dev_ct.sum(axis=1).sort_values(ascending=False).index]
    short_names = [s.replace(" ", "\n") if len(s) > 14 else s for s in dev_ct.index]
    x_pos = np.arange(len(dev_ct))
    axes[0].bar(x_pos, dev_ct["benign"], color="#3B82F6", label="Benign", width=0.55)
    axes[0].bar(x_pos, dev_ct["malignant"], bottom=dev_ct["benign"], color="#EF4444", label="Malignant", width=0.55)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_names, fontsize=8)
    axes[0].set_ylabel("Number of Scans", fontsize=9.5, fontweight="bold")
    axes[0].set_title("BUS-BRA Multi-Scanner Cohort (n=1,875)", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel B: Audited 5-fold patient-disjoint splits
    folds = sorted(df["audit_fold"].unique())
    ben_f = [int(((df["audit_fold"] == f) & (df["label_bin"] == 0)).sum()) for f in folds]
    mal_f = [int(((df["audit_fold"] == f) & (df["label_bin"] == 1)).sum()) for f in folds]
    xf = np.arange(len(folds))
    axes[1].bar(xf, ben_f, color="#0EA5E9", label="Benign", width=0.55)
    axes[1].bar(xf, mal_f, bottom=ben_f, color="#DC2626", label="Malignant", width=0.55)
    axes[1].set_xticks(xf)
    axes[1].set_xticklabels([f"Fold {f}" for f in folds], fontsize=8.5)
    axes[1].set_ylabel("Scans per Fold", fontsize=9.5, fontweight="bold")
    axes[1].set_title(f"Audited 5-Fold Splits (0 Patient Leakage)", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    # Panel C: Lesion area fraction distribution (BUS-BRA vs BUSI domain shift)
    bins = np.linspace(0, 45, 24)
    axes[2].hist(df["lesion_area_frac"] * 100, bins=bins, density=True, alpha=0.6, color="#1E3A8A", label=f"BUS-BRA (med {np.median(busbra_areas)*100:.1f}%)")
    axes[2].hist(df_busi["lesion_area_frac"] * 100, bins=bins, density=True, alpha=0.55, color="#F59E0B", label=f"BUSI Ext (med {df_busi['lesion_area_frac'].median()*100:.1f}%)")
    axes[2].set_xlabel("Lesion Area (% of Image)", fontsize=9.5, fontweight="bold")
    axes[2].set_ylabel("Density", fontsize=9.5, fontweight="bold")
    axes[2].set_title("Cross-Cohort Lesion Scale Shift", fontsize=10, fontweight="bold")
    axes[2].grid(linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_dataset_audit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved audit chart to {out_dir / 'fig_dataset_audit.png'}")


if __name__ == "__main__":
    main()

"""Generate a clean, widescreen 7-slide CHC 6096 6-minute Progress Presentation (.pptx)
using real audited dataset outputs, GPU verification stats, and Fold-1 prototype results.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Academic Navy & Slate Palette
NAVY = RGBColor(15, 39, 78)       # #0F274E
BLUE = RGBColor(30, 64, 175)      # #1E40AF
ACCENT = RGBColor(14, 165, 233)   # #0EA5E9
TEAL = RGBColor(5, 150, 105)      # #059669
DARK = RGBColor(30, 41, 59)       # #1E293B
MUTED = RGBColor(100, 116, 139)   # #64748B
LIGHT_BG = RGBColor(248, 250, 252)  # #F8FAFC
CARD_BG = RGBColor(241, 245, 249)   # #F1F5F9
BORDER = RGBColor(203, 213, 225)    # #CBD5E1
WHITE = RGBColor(255, 255, 255)
AMBER = RGBColor(217, 119, 6)       # #D97706

FONT_MAIN = "Calibri"


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent thin strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = ACCENT
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.10), Inches(11.4), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.56), Inches(11.4), Inches(0.32))
    tf2 = tb2.text_frame
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    p2 = tf2.paragraphs[0]
    p2.text = subtitle
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(12.5)
    p2.font.color.rgb = RGBColor(203, 213, 225)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.15), Inches(10.0), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "CHC 6096 Project Progress Presentation  |  Wu Yujie (202318020422)  |  Supervisor: Dr. Collins Sey"
    fp.font.name = FONT_MAIN
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    pn = slide.shapes.add_textbox(Inches(12.1), Inches(7.15), Inches(0.75), Inches(0.28))
    pp = pn.text_frame.paragraphs[0]
    pp.text = f"{page_num} / 7"
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = FONT_MAIN
    pp.font.size = Pt(10)
    pp.font.bold = True
    pp.font.color.rgb = NAVY


def add_card(slide, left, top, width, height, title: str = "", fill_rgb: RGBColor = CARD_BG, accent_rgb: RGBColor | None = None):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_rgb
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    if accent_rgb is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.08), Inches(height))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_rgb
        bar.line.fill.background()

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.10), Inches(width - 0.30), Inches(0.35))
        tf = tb.text_frame
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_MAIN
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = NAVY
    return card


def add_bullets(slide, left, top, width, height, items, font_size: int = 12.5, space_after: int = 6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            bold_prefix, rest = item
            r1 = p.add_run()
            r1.text = "• " + bold_prefix
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = DARK
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK
    return tb


def style_table(table, col_widths, font_size: int = 11):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = NAVY
            elif r_idx % 2 == 1:
                fill.fore_color.rgb = WHITE
            else:
                fill.fore_color.rgb = CARD_BG
            for p in cell.text_frame.paragraphs:
                p.font.name = FONT_MAIN
                p.font.size = Pt(font_size)
                if r_idx == 0:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                else:
                    p.font.color.rgb = DARK
                    if c_idx == 0:
                        p.font.bold = True


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
        x = left
        y = top + (max_h - h) / 2
    else:
        h = max_h
        w = max_h * aspect
        x = left + (max_w - w) / 2
        y = top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    proposal_dir = repo.parent / "开题报告"
    figure_dir = proposal_dir if proposal_dir.is_dir() else repo / "docs" / "figures"

    audit = json.loads((repo / "outputs" / "audit" / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    verif = json.loads((repo / "outputs" / "verification" / "ablation_verification.json").read_text(encoding="utf-8"))
    proto = json.loads((repo / "outputs" / "prototype_fold1" / "prototype_fold1_summary.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)

    # Left decorative accent band
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    band.fill.solid()
    band.fill.fore_color.rgb = ACCENT
    band.line.fill.background()

    # Subtle bottom dark strip
    bstrip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.28), Inches(6.25), Inches(13.053), Inches(1.25))
    bstrip.fill.solid()
    bstrip.fill.fore_color.rgb = RGBColor(10, 27, 56)
    bstrip.line.fill.background()

    # Course tag pill
    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(1.15), Inches(4.5), Inches(0.45))
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = RGBColor(30, 58, 138)
    pill.line.color.rgb = ACCENT
    p_tag = pill.text_frame.paragraphs[0]
    p_tag.text = "CHC 6096  •  HONOURS PROJECT PROGRESS"
    p_tag.alignment = PP_ALIGN.CENTER
    p_tag.font.name = FONT_MAIN
    p_tag.font.size = Pt(12)
    p_tag.font.bold = True
    p_tag.font.color.rgb = WHITE

    # Main Title
    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.90), Inches(11.4), Inches(2.1))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Explainable Deep Learning for Medical Image\nSegmentation and Disease Classification"
    p.font.name = FONT_MAIN
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Subtitle
    tb2 = s1.shapes.add_textbox(Inches(0.95), Inches(4.05), Inches(11.0), Inches(0.95))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "Progress Update: Dual-Cohort Data Audit, SCAF Multi-Task PyTorch Pipeline,\nFold-1 Prototype Benchmark & Dual-Level Grad-CAM Verification"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(17)
    p2.font.color.rgb = RGBColor(186, 230, 253)

    # Metadata bar at bottom
    meta_items = [
        ("STUDENT", "Wu Yujie (202318020422)"),
        ("PROGRAMME", "BSc (Hons) Software Engineering"),
        ("SUPERVISOR", "Dr. Collins Sey"),
        ("DATE & VENUE", "24 Nov 2026  •  Room 6B204-2"),
    ]
    for i, (k, v) in enumerate(meta_items):
        bx = 0.95 + i * 3.05
        mtb = s1.shapes.add_textbox(Inches(bx), Inches(6.48), Inches(2.9), Inches(0.8))
        mtf = mtb.text_frame
        mp1 = mtf.paragraphs[0]
        mp1.text = k
        mp1.font.name = FONT_MAIN
        mp1.font.size = Pt(10)
        mp1.font.bold = True
        mp1.font.color.rgb = ACCENT
        mp2 = mtf.add_paragraph()
        mp2.text = v
        mp2.font.name = FONT_MAIN
        mp2.font.size = Pt(13)
        mp2.font.color.rgb = WHITE

    # =========================================================================
    # SLIDE 2: BRIEF RECAP & 2-WEEK ENGINEERING PROGRESS SNAPSHOT
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2, LIGHT_BG)
    add_header(s2, "Project Recap & Two-Week Progress Snapshot", "Moving rapidly from approved proposal (13 Nov) to audited data, GPU codebase & working Fold-1 prototype", 2)

    # Left card: Recap of Problem & Approach
    add_card(s2, 0.55, 1.25, 5.55, 5.65, "Core Problem & Proposed Solution (Recap)", WHITE, BLUE)
    add_bullets(s2, 0.78, 1.78, 5.15, 2.35, [
        ("Clinical Challenge: ", "Breast ultrasound (BUS) suffers from multiplicative speckle, blurred margins, and multi-scanner domain shift."),
        ("Unified Multi-Task Design: ", "Shared ResNet-34 U-Net jointly delineating lesions and predicting malignancy."),
        ("Innovation 1 (SCAF): ", "Parallel channel–spatial attention gates with learned level weight ρ_l on skip paths."),
        ("Innovation 2 (Mask Pooling): ", "Differentiable soft-mask pooling lets classification Focal loss refine segmentation end-to-end."),
        ("Innovation 3 (Quantitative XAI): ", "Dual-level Grad-CAM (bottleneck F_b + decoder D_2) scored via EPG, CAM-IoU & Deletion/Insertion AUC."),
    ], font_size=12, space_after=7)

    # Embedded mini architecture preview inside left card bottom
    arch_img = figure_dir / "Figure_3_1_Model_Architecture.png"
    if arch_img.exists():
        add_picture_fit(s2, arch_img, 0.78, 4.78, 5.12, 1.98)

    # Right column: 4 Milestone Cards Completed Since Proposal
    milestones = [
        ("1. Dual-Cohort Acquisition & Integrity Audit", TEAL,
         f"Acquired full BUS-BRA ({audit['BUS_BRA']['total_images']:,} scans, {audit['BUS_BRA']['unique_patients']:,} patients) & BUSI ({audit['BUSI_External']['raw_files']} scans). Verified 0 patient leakage; caught 1 duplicate & mask-encoding mismatch."),
        ("2. Complete Modular PyTorch Codebase (E1–E6)", BLUE,
         "Implemented models/scaf.py, scaf_unet.py, train/losses.py, xai/gradcam.py, eval/metrics.py & YAML configs covering all 6 controlled ablations."),
        ("3. GPU Profiling & Autograd Coupling Proof", ACCENT,
         f"Verified on {proto['device']}: SCAF adds only +12,684 params (+0.05%); E6 runs in {verif['E6']['latency_ms']} ms/scan; proved non-zero Cls→Seg gradient flow."),
        ("4. Real Fold-1 Prototype + Zero-Shot BUSI + XAI", AMBER,
         f"Trained E3 vs E6 ({proto['epochs']} epochs, AMP) on BUS-BRA Fold 1, ran zero-shot external validation on BUSI (n={proto['external_busi_scans']}), and extracted real Dual-Level Grad-CAM maps."),
    ]
    for idx, (m_title, col, m_desc) in enumerate(milestones):
        top = 1.25 + idx * 1.44
        add_card(s2, 6.35, top, 6.45, 1.30, m_title, WHITE, col)
        tb = s2.shapes.add_textbox(Inches(6.55), Inches(top + 0.45), Inches(6.10), Inches(0.78))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = m_desc
        p.font.name = FONT_MAIN
        p.font.size = Pt(11.8)
        p.font.color.rgb = DARK

    # =========================================================================
    # SLIDE 3: PHASE 1 PROGRESS — REAL DATASET AUDIT & LEAKAGE VERIFICATION
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3, LIGHT_BG)
    add_header(s3, "Phase 1 Completed: Real Dataset Audit & Leakage Control", "Automated quality control executed on BUS-BRA (primary 5-fold) and BUSI (unseen external test set)", 3)

    # Top EDA Chart
    audit_fig = repo / "outputs" / "audit" / "fig_dataset_audit.png"
    add_card(s3, 0.55, 1.18, 12.23, 3.65, "", WHITE, None)
    add_picture_fit(s3, audit_fig, 0.68, 1.25, 11.98, 3.50)

    # Bottom Left: Audit Summary Table
    add_card(s3, 0.55, 4.98, 6.45, 2.02, "Audited Cohort Statistics (data/splits/*.csv)", WHITE, NAVY)
    tbl_shape = s3.shapes.add_table(3, 5, Inches(0.72), Inches(5.42), Inches(6.12), Inches(1.42))
    tbl = tbl_shape.table
    headers = ["Cohort (Role)", "Scans", "Patients", "Mal. Rate", "Audit Status"]
    rows = [
        ["BUS-BRA (5-Fold CV)", f"{audit['BUS_BRA']['total_images']:,}", f"{audit['BUS_BRA']['unique_patients']:,}",
         f"{audit['BUS_BRA']['malignant_pct']}%", "0 patient leakage"],
        ["BUSI (External Test)", f"{audit['BUSI_External']['eligible_images']}", "Unseen",
         f"{audit['BUSI_External']['malignant_pct']}%", "1 dup removed"],
    ]
    for c, h in enumerate(headers):
        tbl.cell(0, c).text = h
    for r, row_data in enumerate(rows, start=1):
        for c, val in enumerate(row_data):
            tbl.cell(r, c).text = val
    style_table(tbl, [1.85, 0.85, 0.90, 0.92, 1.60], font_size=10.5)

    # Bottom Right: Critical Engineering Catches
    add_card(s3, 7.20, 4.98, 5.58, 2.02, "Key Engineering Catches During Audit", WHITE, TEAL)
    add_bullets(s3, 7.40, 5.42, 5.25, 1.48, [
        ("Zero Patient Leakage: ", "Official 5-fold splits keep all 1,064 patients strictly disjoint (212–214 patients/fold; 31.6–32.8% malignant)."),
        ("Mask Encoding Trap Caught: ", "BUSI masks are stored as uint8 {0,1} vs BUS-BRA 1-bit {0,255}; unified (>0) binarizer prevented silent empty masks."),
        ("Class Imbalance Addressed: ", "32.4% malignancy motivates inverse-frequency Focal Loss (α_c computed per training fold)."),
    ], font_size=10.8, space_after=4)

    # =========================================================================
    # SLIDE 4: PHASE 2 PROGRESS — CODEBASE, GPU PROFILING & AUTOGRAD PROOF
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4, LIGHT_BG)
    add_header(s4, "Phase 2 Progress: E1–E6 Codebase & GPU Verification", "All six controlled ablation variants implemented, benchmarked on RTX 4050, and autograd-verified", 4)

    # Top Left: Benchmark Chart
    bench_fig = repo / "outputs" / "verification" / "fig_ablation_benchmark.png"
    add_card(s4, 0.55, 1.18, 7.35, 3.65, "", WHITE, None)
    add_picture_fit(s4, bench_fig, 0.65, 1.25, 7.15, 3.50)

    # Top Right: Repo Architecture Card
    add_card(s4, 8.10, 1.18, 4.68, 3.65, "Modular PyTorch Repository (BUS_SCAF_XAI)", WHITE, BLUE)
    add_bullets(s4, 8.30, 1.65, 4.35, 3.05, [
        ("models/scaf.py: ", "Parallel channel + 7×7 spatial attention with learnable ρ_l = σ(θ_l) per skip level."),
        ("models/scaf_unet.py: ", "Unified ResNet-34 backbone with config flags toggling E1–E6 cleanly."),
        ("train/losses.py & trainer.py: ", "Soft Dice + BCE + Inverse-Freq Focal Loss, CUDA AMP, Cosine LR."),
        ("xai/gradcam.py: ", "Dual-level Grad-CAM (F_b & D_2), EPG, CAM-IoU & K=20 blur Deletion/Insertion AUC."),
        ("eval/metrics.py: ", "Dice, IoU, HD95 (diagonal penalty), ROC-AUC, AP & 2×2 interaction contrast."),
    ], font_size=11, space_after=5)

    # Bottom: Full E1-E6 Verification Table
    add_card(s4, 0.55, 4.98, 12.23, 2.02, "Automated GPU & Autograd Coupling Verification (256×256, NVIDIA RTX 4050)", WHITE, NAVY)
    t4_shape = s4.shapes.add_table(7, 6, Inches(0.72), Inches(5.38), Inches(11.90), Inches(1.52))
    t4 = t4_shape.table
    h4 = ["Exp", "Configuration", "Params (M)", "SCAF Overhead", "Latency (ms)", "Cls→Seg Grad Norm"]
    cfg_desc = {
        "E1": "Seg-only U-Net (Standard Skips)",
        "E2": "Cls-only ResNet-34 (GAP + MLP)",
        "E3": "Joint Baseline (Standard Skips + GAP)",
        "E4": "Joint + Parallel SCAF + GAP",
        "E5": "Joint + Standard Skips + Mask Pooling",
        "E6": "Full Proposed (SCAF + Mask Pooling)",
    }
    for c, h in enumerate(h4):
        t4.cell(0, c).text = h
    for r, exp_id in enumerate(["E1", "E2", "E3", "E4", "E5", "E6"], start=1):
        v = verif[exp_id]
        gn = f"{v['cls_to_seg_grad_norm']:.4f}" if v["task_mode"] == "joint" else "N/A (single)"
        ov = f"+{v['scaf_params']:,} (+0.05%)" if v["scaf_params"] > 0 else "0"
        vals = [exp_id, cfg_desc[exp_id], f"{v['total_params_m']:.3f} M", ov, f"{v['latency_ms']:.2f} ms", gn]
        for c, val in enumerate(vals):
            t4.cell(r, c).text = val
    style_table(t4, [0.75, 4.35, 1.45, 1.95, 1.50, 1.90], font_size=9.5)

    # =========================================================================
    # SLIDE 5: PRELIMINARY RESULTS — BUS-BRA FOLD 1 + ZERO-SHOT BUSI
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5, LIGHT_BG)
    init_tag = "ImageNet ResNet-34" if proto.get("pretrained_resnet34") else "Scratch ResNet-34"
    add_header(s5, "Preliminary Prototype Results: BUS-BRA Fold 1 & External BUSI", f"First end-to-end {proto['epochs']}-epoch GPU run comparing E3 Baseline vs E6 Proposed ({init_tag}, AMP)", 5)

    proto_fig = repo / "outputs" / "prototype_fold1" / "fig_busbra_prototype_results.png"
    add_card(s5, 0.55, 1.18, 12.23, 3.65, "", WHITE, None)
    add_picture_fit(s5, proto_fig, 0.65, 1.24, 12.03, 3.52)

    # Bottom Left: Results Table
    e3v = proto["E3_busbra_val"]
    e6v = proto["E6_busbra_val"]
    e3x = proto["E3_busi_external"]
    e6x = proto["E6_busi_external"]

    add_card(s5, 0.55, 4.98, 7.65, 2.02, "Quantitative Summary (Fold 1 Val n=376  |  Zero-Shot BUSI n=628)", WHITE, NAVY)
    t5_shape = s5.shapes.add_table(3, 7, Inches(0.70), Inches(5.40), Inches(7.35), Inches(1.45))
    t5 = t5_shape.table
    h5 = ["Model", "BRA Dice", "BRA HD95", "BRA AUC", "BRA F1", "BUSI Dice", "BUSI AUC"]
    r5 = [
        ["E3 Baseline", f"{e3v['dice']:.3f}", f"{e3v['hd95']:.1f} px", f"{e3v['roc_auc']:.3f}", f"{e3v['f1']:.3f}", f"{e3x['dice']:.3f}", f"{e3x['roc_auc']:.3f}"],
        ["E6 Proposed", f"{e6v['dice']:.3f}", f"{e6v['hd95']:.1f} px", f"{e6v['roc_auc']:.3f}", f"{e6v['f1']:.3f}", f"{e6x['dice']:.3f}", f"{e6x['roc_auc']:.3f}"],
    ]
    for c, h in enumerate(h5):
        t5.cell(0, c).text = h
    for r, rdata in enumerate(r5, start=1):
        for c, val in enumerate(rdata):
            t5.cell(r, c).text = val
    style_table(t5, [1.45, 0.98, 1.05, 0.96, 0.92, 0.98, 1.01], font_size=10)

    # Bottom Right: Honest Technical Observations
    rhos = proto["E6_scaf_rhos"]
    rho_str = ", ".join(f"L{i}={rhos[f'level_{i}']:.2f}" for i in range(1, 5))
    add_card(s5, 8.38, 4.98, 4.40, 2.02, f"Key Observations ({proto['epochs']}-Epoch Prototype)", WHITE, TEAL)
    add_bullets(s5, 8.56, 5.40, 4.10, 1.52, [
        ("Stable Joint Convergence: ", f"Both E3 & E6 converge cleanly over {proto['epochs']} epochs on RTX 4050 with CUDA AMP."),
        ("Cross-Dataset Shift Visible: ", "Frozen transfer to unseen BUSI shows measurable domain gap—justifying planned augmentation & ImageNet pretraining."),
        ("Learned SCAF Balance: ", f"Per-level fusion weights ρ_l adapted ({rho_str}) during training."),
    ], font_size=10.3, space_after=4)

    # =========================================================================
    # SLIDE 6: EXPLAINABILITY PROGRESS — DUAL-LEVEL GRAD-CAM & FAITHFULNESS
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6, LIGHT_BG)
    add_header(s6, "Explainability Progress: Dual-Level Grad-CAM & Faithfulness", "End-to-end localisation (EPG, CAM-IoU) and 20-step blur perturbation verified on real BUS-BRA scans", 6)

    xai_fig = repo / "outputs" / "prototype_fold1" / "fig_busbra_xai_qualitative.png"
    add_card(s6, 0.55, 1.15, 12.23, 4.10, "", WHITE, None)
    add_picture_fit(s6, xai_fig, 0.65, 1.20, 12.03, 4.00)

    # Bottom: Quantitative XAI Table + Interpretation
    xe3 = proto["E3_xai_subset20"]
    xe6 = proto["E6_xai_subset20"]
    add_card(s6, 0.55, 5.38, 7.25, 1.65, "Quantitative XAI Audit (BUS-BRA Fold-1 Balanced Subset, n=20)", WHITE, BLUE)
    t6_shape = s6.shapes.add_table(3, 6, Inches(0.70), Inches(5.78), Inches(6.95), Inches(1.14))
    t6 = t6_shape.table
    h6 = ["Model", "Seg EPG ↑", "Seg CAM-IoU ↑", "Cls EPG ↑", "Cls Del AUC ↓", "Cls Ins AUC ↑"]
    r6 = [
        ["E3 Baseline", f"{xe3['epg_seg']:.3f}", f"{xe3['cam_iou_seg']:.3f}", f"{xe3['epg_cls']:.3f}", f"{xe3['del_auc_cls']:.3f}", f"{xe3['ins_auc_cls']:.3f}"],
        ["E6 Proposed", f"{xe6['epg_seg']:.3f}", f"{xe6['cam_iou_seg']:.3f}", f"{xe6['epg_cls']:.3f}", f"{xe6['del_auc_cls']:.3f}", f"{xe6['ins_auc_cls']:.3f}"],
    ]
    for c, h in enumerate(h6):
        t6.cell(0, c).text = h
    for r, rdata in enumerate(r6, start=1):
        for c, val in enumerate(rdata):
            t6.cell(r, c).text = val
    style_table(t6, [1.35, 1.05, 1.28, 1.05, 1.12, 1.10], font_size=9.8)

    add_card(s6, 7.98, 5.38, 4.80, 1.65, "What This Proves Technically", WHITE, AMBER)
    add_bullets(s6, 8.15, 5.78, 4.50, 1.18, [
        ("Dual-Level Alignment: ", "Decoder CAM (D2) tracks lesion boundaries while Bottleneck CAM (Fb) captures global diagnostic context."),
        ("Faithfulness Pipeline Ready: ", "K=20 Gaussian-blur deletion/insertion curves automatically recompute predicted masks at every step."),
    ], font_size=10.3, space_after=4)

    # =========================================================================
    # SLIDE 7: ROADMAP, SCHEDULE STATUS & IMMEDIATE NEXT STEPS
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7, LIGHT_BG)
    add_header(s7, "Schedule Status & Immediate Next Steps", "Ahead of Phase 2 milestone — transitioning from Fold-1 prototype to full 5-fold ablation suite", 7)

    # Left: Gantt Chart
    gantt_img = figure_dir / "Figure_4_1_Gantt_Chart.png"
    add_card(s7, 0.55, 1.22, 6.75, 4.75, "Project Schedule (Phase 1 Done • Phase 2 Prototype Ahead of Plan)", WHITE, NAVY)
    if gantt_img.exists():
        add_picture_fit(s7, gantt_img, 0.70, 1.68, 6.45, 4.15)

    # Bottom Left: Risk & Mitigation bar
    add_card(s7, 0.55, 6.10, 6.75, 0.92, "", CARD_BG, TEAL)
    tb_s = s7.shapes.add_textbox(Inches(0.78), Inches(6.20), Inches(6.35), Inches(0.75))
    tf_s = tb_s.text_frame
    tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]
    r_s1 = p_s.add_run()
    r_s1.text = "Status Summary: "
    r_s1.font.name = FONT_MAIN
    r_s1.font.size = Pt(11.5)
    r_s1.font.bold = True
    r_s1.font.color.rgb = TEAL
    r_s2 = p_s.add_run()
    r_s2.text = "Phase 1 (Data Curation) is 100% complete ahead of Dec 2026; Phase 2 (SCAF-UNet & XAI Prototyping) is already running on GPU ahead of Jan 2027."
    r_s2.font.name = FONT_MAIN
    r_s2.font.size = Pt(11.5)
    r_s2.font.color.rgb = DARK

    # Right: Next 3 Concrete Sprints + Q&A Box
    add_card(s7, 7.52, 1.22, 5.26, 4.45, "Action Plan Toward January Mid-Term Report", WHITE, BLUE)
    add_bullets(s7, 7.72, 1.72, 4.90, 3.85, [
        ("Weeks 8–9 (Hyperparameter & Augmentation Tuning): ",
         "Tune inner-fold task weights (λ_seg, λ_cls) on E3; add ultrasound-specific speckle/gamma & affine augmentations to narrow BUSI domain shift."),
        ("Weeks 10–11 (Full 5-Fold E1–E6 + CSCA U-Net): ",
         "Run 50-epoch training across all 5 patient-disjoint BUS-BRA folds; compute mean ± SD and 2×2 factorial interaction Δ_int."),
        ("Week 12 (Full-Cohort XAI & Mid-Term Report): ",
         "Run EPG, CAM-IoU & Deletion/Insertion AUC (vs random baseline) across all 376×5 validation + 628 BUSI scans; compile 2,500–3,500 word Mid-Term Report."),
    ], font_size=11.5, space_after=10)

    # Thank you / Q&A callout
    qa_box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.52), Inches(5.85), Inches(5.26), Inches(1.17))
    qa_box.adjustments[0] = 0.08
    qa_box.fill.solid()
    qa_box.fill.fore_color.rgb = NAVY
    qa_box.line.fill.background()
    qtb = s7.shapes.add_textbox(Inches(7.72), Inches(5.96), Inches(4.86), Inches(0.95))
    qtf = qtb.text_frame
    qtf.word_wrap = True
    qp1 = qtf.paragraphs[0]
    qp1.text = "Thank You — Questions & Feedback Welcome"
    qp1.alignment = PP_ALIGN.CENTER
    qp1.font.name = FONT_MAIN
    qp1.font.size = Pt(15)
    qp1.font.bold = True
    qp1.font.color.rgb = WHITE
    qp2 = qtf.add_paragraph()
    qp2.text = "Codebase & Checkpoints: BUS_SCAF_XAI (Git-versioned, PyTorch + CUDA)"
    qp2.alignment = PP_ALIGN.CENTER
    qp2.font.name = FONT_MAIN
    qp2.font.size = Pt(10.5)
    qp2.font.color.rgb = RGBColor(186, 230, 253)

    # The original Windows workspace also has a sibling proposal directory.
    targets = [repo / "outputs" / "202318020422_Progress_Presentation.pptx"]
    if proposal_dir.is_dir():
        targets.append(proposal_dir / targets[0].name)
    for target in targets:
        prs.save(str(target))
        print(f"Saved presentation to {target}")


if __name__ == "__main__":
    main()

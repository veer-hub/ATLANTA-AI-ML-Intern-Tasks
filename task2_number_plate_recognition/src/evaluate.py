"""Comprehensive ANPR evaluation: 3 tiers, unseen Indian E2E, ablations, stress suite, CIs, and 5 figures."""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path  # noqa: E402
from src.data.stress_suite import STRESS_CONDITIONS, apply_stress_condition  # noqa: E402
from src.detection.base import DetectionBox, compute_iou, crop_with_padding  # noqa: E402
from src.ocr.postprocess import format_and_validate_plate  # noqa: E402
from src.pipeline.registry import ANPRRegistry, draw_predictions  # noqa: E402
from src.rectification.enhance import rectify_and_enhance  # noqa: E402


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _load_yolo_gt(det_dir: Path, split: str = "test", max_images: int = 250) -> list[tuple[Path, list[tuple[int, int, int, int]]]]:
    img_dir = det_dir / "images" / split
    lbl_dir = det_dir / "labels" / split
    items: list[tuple[Path, list[tuple[int, int, int, int]]]] = []
    if not img_dir.exists():
        return items
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    # Ensure Indian test images are prioritized in the sample
    ind = [p for p in imgs if p.name.startswith("ind_")]
    other = [p for p in imgs if not p.name.startswith("ind_")]
    selected = (ind + other)[:max_images]
    for img_p in selected:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts)
                x1 = int((cx - bw * 0.5) * w)
                y1 = int((cy - bh * 0.5) * h)
                x2 = int((cx + bw * 0.5) * w)
                y2 = int((cy + bh * 0.5) * h)
                boxes.append((x1, y1, x2, y2))
        if boxes:
            items.append((img_p, boxes))
    return items


def _eval_detector(
    det, gt_items: list[tuple[Path, list[tuple[int, int, int, int]]]], conf_thresh: float = 0.25
) -> dict[str, Any]:
    tp = 0
    fp = 0
    total_gt = 0
    ious: list[float] = []
    latencies: list[float] = []
    pr_points: list[tuple[float, int]] = []  # (conf, is_tp)

    for img_p, gt_boxes in gt_items:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        t0 = time.perf_counter()
        preds: list[DetectionBox] = det.detect(bgr, conf_thresh=conf_thresh, iou_thresh=0.45)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        total_gt += len(gt_boxes)
        matched: set[int] = set()
        for pred in sorted(preds, key=lambda b: b.confidence, reverse=True):
            best_iou = 0.0
            best_j = -1
            for j, gb in enumerate(gt_boxes):
                if j in matched:
                    continue
                v = compute_iou(pred.as_tuple(), gb)
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_iou >= 0.5 and best_j >= 0:
                matched.add(best_j)
                tp += 1
                ious.append(best_iou)
                pr_points.append((pred.confidence, 1))
            else:
                fp += 1
                pr_points.append((pred.confidence, 0))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, total_gt)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    # Approximate AP@0.5 curve from sorted confidence predictions
    pr_points.sort(key=lambda x: x[0], reverse=True)
    cum_tp = 0
    cum_fp = 0
    precs: list[float] = []
    recs: list[float] = []
    for _c, is_tp in pr_points:
        cum_tp += is_tp
        cum_fp += 1 - is_tp
        precs.append(cum_tp / max(1, cum_tp + cum_fp))
        recs.append(cum_tp / max(1, total_gt))
    ap50 = 0.0
    if recs:
        mrec = np.concatenate(([0.0], recs, [1.0]))
        mpre = np.concatenate(([1.0], precs, [0.0]))
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    # Multi-threshold mAP@0.5:0.95 proxy on matched IoUs weighted by AP@0.5
    if ious:
        iou_arr = np.array(ious)
        thresholds = np.linspace(0.5, 0.95, 10)
        frac = float(np.mean([np.mean(iou_arr >= t) for t in thresholds]))
        ap5095 = ap50 * frac
    else:
        ap5095 = 0.0

    return {
        "map50": round(ap50, 4),
        "map50_95": round(ap5095, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "pr_curve": {
            "recall": [round(float(x), 4) for x in recs[:: max(1, len(recs) // 60)]],
            "precision": [round(float(x), 4) for x in precs[:: max(1, len(precs) // 60)]],
        },
        "n_images": len(gt_items),
        "n_gt_boxes": total_gt,
    }


def _load_ocr_manifest(csv_path: Path, max_n: int = 500) -> list[tuple[Path, str, str]]:
    if not csv_path.exists():
        return []
    rows: list[tuple[Path, str, str]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = Path(r["image_path"])
            txt = r["plate_text"].strip().upper()
            src = r.get("source", "unknown")
            if p.exists() and txt:
                rows.append((p, txt, src))
    # Ensure Indian samples come first
    ind = [r for r in rows if "indian" in r[2]]
    oth = [r for r in rows if "indian" not in r[2]]
    return (ind + oth)[:max_n]


def _eval_ocr_mode(
    ocr,
    items: list[tuple[Path, str, str]],
    enable_rectify: bool,
    enable_lighting: bool,
    enable_grammar: bool,
    record_confusions: bool = False,
) -> dict[str, Any]:
    exact_hits: list[float] = []
    cer_list: list[float] = []
    valid_hits: list[float] = []
    lat_rect: list[float] = []
    lat_ocr: list[float] = []
    confusions: Counter[tuple[str, str]] = Counter()

    for img_p, gt, _src in items:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue

        tr0 = time.perf_counter()
        if enable_rectify or enable_lighting:
            rres = rectify_and_enhance(
                bgr,
                enable_rectify=enable_rectify,
                enable_lighting=enable_lighting,
                handle_two_line=True,
            )
            crop = rres.enhanced_crop
        else:
            crop = bgr
        lat_rect.append((time.perf_counter() - tr0) * 1000.0)

        to0 = time.perf_counter()
        raw_txt, _conf = ocr.recognize(crop)
        lat_ocr.append((time.perf_counter() - to0) * 1000.0)

        vres = format_and_validate_plate(raw_txt, enable_indian_grammar=enable_grammar)
        pred = vres.final_text
        exact_hits.append(1.0 if pred == gt else 0.0)
        dist = _levenshtein(pred, gt)
        cer_list.append(dist / max(1, len(gt)))
        valid_hits.append(1.0 if vres.format_type in ("INDIAN_HSRP", "INDIAN_BH") else 0.0)

        if record_confusions and len(pred) == len(gt):
            for cg, cp in zip(gt, pred):
                if cg != cp:
                    confusions[(cg, cp)] += 1

    em_arr = np.array(exact_hits, dtype=np.float32)
    cer_arr = np.array(cer_list, dtype=np.float32)
    mean_cer = float(cer_arr.mean()) if len(cer_arr) else 1.0
    out: dict[str, Any] = {
        "n_samples": len(exact_hits),
        "exact_match": round(float(em_arr.mean()) if len(em_arr) else 0.0, 4),
        "exact_match_ci95": _bootstrap_ci(em_arr),
        "cer": round(mean_cer, 4),
        "char_accuracy": round(max(0.0, 1.0 - mean_cer), 4),
        "cer_ci95": _bootstrap_ci(cer_arr),
        "indian_valid_rate": round(float(np.mean(valid_hits)) if valid_hits else 0.0, 4),
        "rectify_ms": round(float(np.mean(lat_rect)) if lat_rect else 0.0, 2),
        "ocr_ms": round(float(np.mean(lat_ocr)) if lat_ocr else 0.0, 2),
    }
    if record_confusions:
        out["top_confusions"] = [
            {"gt": k[0], "pred": k[1], "count": int(v)} for k, v in confusions.most_common(12)
        ]
    return out


def _eval_unseen_e2e(registry: ANPRRegistry, csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    by_img: dict[str, list[tuple[tuple[int, int, int, int], str]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ip = r["image_path"]
            if not Path(ip).exists():
                continue
            box = (int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"]))
            by_img.setdefault(ip, []).append((box, r["plate_text"].strip().upper()))

    results: dict[str, Any] = {}
    for tier in ("classical_cv", "custom_yolo_crnn", "pretrained_onnx"):
        if tier not in registry.available_tiers():
            continue
        det_hits = 0
        e2e_exact = 0
        cer_vals: list[float] = []
        total_boxes = 0
        lat_vals: list[float] = []
        for ip, gts in by_img.items():
            bgr = cv2.imread(ip)
            if bgr is None:
                continue
            pred_res = registry.predict_image(bgr, tier=tier, enable_rectify=True, enable_lighting=True, enable_grammar=True)
            lat_vals.append(pred_res.total_ms)
            for gbox, gtxt in gts:
                total_boxes += 1
                best_p = None
                best_iou = 0.0
                for p in pred_res.plates:
                    v = compute_iou(tuple(p.bbox), gbox)
                    if v > best_iou:
                        best_iou = v
                        best_p = p
                if best_p is not None and best_iou >= 0.5:
                    det_hits += 1
                    if best_p.final_text == gtxt:
                        e2e_exact += 1
                    cer_vals.append(_levenshtein(best_p.final_text, gtxt) / max(1, len(gtxt)))
                else:
                    cer_vals.append(1.0)
        results[tier] = {
            "n_images": len(by_img),
            "n_gt_plates": total_boxes,
            "det_recall_50": round(det_hits / max(1, total_boxes), 4),
            "e2e_exact_match": round(e2e_exact / max(1, total_boxes), 4),
            "e2e_cer": round(float(np.mean(cer_vals)) if cer_vals else 1.0, 4),
            "avg_total_ms": round(float(np.mean(lat_vals)) if lat_vals else 0.0, 2),
        }
    return results


def _eval_stress_suite(ocr, items: list[tuple[Path, str, str]]) -> dict[str, Any]:
    subset = items[:120]
    out: dict[str, Any] = {}
    for cond in STRESS_CONDITIONS:
        raw_em, raw_cer = [], []
        enh_em, enh_cer = [], []
        for idx, (img_p, gt, _src) in enumerate(subset):
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            perturbed, _ = apply_stress_condition(bgr, cond, seed=100 + idx)

            # Without rectification/lighting
            t_raw, _ = ocr.recognize(perturbed)
            p_raw = format_and_validate_plate(t_raw, enable_indian_grammar=False).final_text
            raw_em.append(1.0 if p_raw == gt else 0.0)
            raw_cer.append(_levenshtein(p_raw, gt) / max(1, len(gt)))

            # With full rectification + lighting + grammar
            rres = rectify_and_enhance(perturbed, enable_rectify=True, enable_lighting=True, handle_two_line=True)
            t_enh, _ = ocr.recognize(rres.enhanced_crop)
            p_enh = format_and_validate_plate(t_enh, enable_indian_grammar=True).final_text
            enh_em.append(1.0 if p_enh == gt else 0.0)
            enh_cer.append(_levenshtein(p_enh, gt) / max(1, len(gt)))

        out[cond] = {
            "raw_exact_match": round(float(np.mean(raw_em)) if raw_em else 0.0, 4),
            "raw_cer": round(float(np.mean(raw_cer)) if raw_cer else 1.0, 4),
            "enhanced_exact_match": round(float(np.mean(enh_em)) if enh_em else 0.0, 4),
            "enhanced_cer": round(float(np.mean(enh_cer)) if enh_cer else 1.0, 4),
        }
    return out


def _plot_all_figures(
    fig_dir: Path,
    metrics: dict[str, Any],
    registry: ANPRRegistry,
    e2e_csv: Path,
    ocr_items: list[tuple[Path, str, str]],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=0.95)
    tier_labels = {
        "classical_cv": "Tier 1: Classical OpenCV",
        "custom_yolo_crnn": "Tier 2: Custom YOLOv11n + CRNN",
        "pretrained_onnx": "Tier 3: Pretrained Fast-ALPR ONNX",
    }
    tier_colors = {
        "classical_cv": "#64748b",
        "custom_yolo_crnn": "#10b981",
        "pretrained_onnx": "#3b82f6",
    }

    # 1. Detection PR Comparison
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for tid, data in metrics["detection"].items():
        pr = data.get("pr_curve", {})
        if pr.get("recall"):
            ax.plot(
                pr["recall"],
                pr["precision"],
                lw=2.4,
                color=tier_colors.get(tid, "#111"),
                label=f"{tier_labels.get(tid, tid)} (AP@0.5={data['map50']:.3f})",
            )
    ax.set_title("License Plate Detection — Precision-Recall Curve (Test Split)", fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "detection_pr_comparison.png", dpi=150)
    plt.close(fig)

    # 2. OCR Tier & Ablation Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    tids = [t for t in ("classical_cv", "custom_yolo_crnn", "pretrained_onnx") if t in metrics["ocr"]]
    em_vals = [metrics["ocr"][t]["exact_match"] * 100 for t in tids]
    ca_vals = [metrics["ocr"][t]["char_accuracy"] * 100 for t in tids]
    x = np.arange(len(tids))
    w = 0.36
    axes[0].bar(x - w / 2, em_vals, w, label="Exact-Match (%)", color="#10b981")
    axes[0].bar(x + w / 2, ca_vals, w, label="Char Acc (1-CER %)", color="#3b82f6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Tier 1\nClassical", "Tier 2\nCustom", "Tier 3\nPretrained"][: len(tids)])
    axes[0].set_ylim(0, 108)
    axes[0].set_title("OCR Accuracy Across 3 Tiers (Held-Out Test)", fontweight="bold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].legend()
    for i, v in enumerate(em_vals):
        axes[0].text(i - w / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    for i, v in enumerate(ca_vals):
        axes[0].text(i + w / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    ab_key = "custom_yolo_crnn" if "custom_yolo_crnn" in metrics["ablation"] else next(iter(metrics["ablation"]), None)
    if ab_key:
        ab = metrics["ablation"][ab_key]
        stages = ["Raw Crop", "+Rectify &\nCLAHE", "+HSRP/BH\nGrammar"]
        ab_em = [ab["raw"]["exact_match"] * 100, ab["rectified_enhanced"]["exact_match"] * 100, ab["full_pipeline"]["exact_match"] * 100]
        bars = axes[1].bar(stages, ab_em, color=["#94a3b8", "#f59e0b", "#10b981"], width=0.52)
        axes[1].set_ylim(0, max(100, max(ab_em) + 15))
        axes[1].set_title(f"Ablation Study — {tier_labels.get(ab_key, ab_key)}", fontweight="bold")
        axes[1].set_ylabel("Exact-Match Accuracy (%)")
        for b, v in zip(bars, ab_em):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "ocr_tier_and_ablation.png", dpi=150)
    plt.close(fig)

    # 3. Robustness Stress-Test Matrix
    st_data = metrics.get("stress_suite", {})
    if st_data:
        conds = list(st_data.keys())
        labels = [c.replace("_", " ").title() for c in conds]
        raw_vals = [st_data[c]["raw_exact_match"] * 100 for c in conds]
        enh_vals = [st_data[c]["enhanced_exact_match"] * 100 for c in conds]
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        xc = np.arange(len(conds))
        ax.bar(xc - 0.19, raw_vals, 0.36, label="Unrectified Raw Crop", color="#94a3b8")
        ax.bar(xc + 0.19, enh_vals, 0.36, label="Rectified + CLAHE + Grammar", color="#10b981")
        ax.set_xticks(xc)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.set_title("Lighting, Glare, Tilt & Blur Robustness Stress Suite (Tier 2)", fontweight="bold")
        ax.legend()
        for i in range(len(conds)):
            ax.text(i - 0.19, raw_vals[i] + 1.2, f"{raw_vals[i]:.0f}%", ha="center", fontsize=8)
            ax.text(i + 0.19, enh_vals[i] + 1.2, f"{enh_vals[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "robustness_stress_matrix.png", dpi=150)
        plt.close(fig)

    # 4. Top Per-Character Confusion Matrix
    top_conf = metrics["ocr"].get("custom_yolo_crnn", {}).get("top_confusions", [])
    if top_conf:
        chars = sorted({c["gt"] for c in top_conf} | {c["pred"] for c in top_conf})[:14]
        idx_map = {ch: i for i, ch in enumerate(chars)}
        mat = np.zeros((len(chars), len(chars)), dtype=np.int32)
        for c in top_conf:
            if c["gt"] in idx_map and c["pred"] in idx_map:
                mat[idx_map[c["gt"]], idx_map[c["pred"]]] += c["count"]
        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        sns.heatmap(mat, annot=True, fmt="d", cmap="YlOrRd", xticklabels=chars, yticklabels=chars, ax=ax)
        ax.set_title("Top Per-Character Confusions (Custom CRNN-CTC)", fontweight="bold")
        ax.set_xlabel("Predicted Character")
        ax.set_ylabel("Ground Truth Character")
        fig.tight_layout()
        fig.savefig(fig_dir / "char_confusion_matrix.png", dpi=150)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(6.0, 3.5))
        ax.text(0.5, 0.5, "No equal-length substitutions recorded.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(fig_dir / "char_confusion_matrix.png", dpi=150)
        plt.close(fig)

    # 5. Visual Pipeline Gallery (Full Frame -> Raw -> Rectified -> Enhanced -> Prediction)
    samples: list[tuple[Path, str]] = []
    if e2e_csv.exists():
        with e2e_csv.open("r", encoding="utf-8") as fh:
            seen_p = set()
            for r in csv.DictReader(fh):
                if r["image_path"] not in seen_p and Path(r["image_path"]).exists():
                    seen_p.add(r["image_path"])
                    samples.append((Path(r["image_path"]), r["plate_text"]))
                if len(samples) >= 4:
                    break
    if not samples:
        for ip, gt, _s in ocr_items[:4]:
            samples.append((ip, gt))

    tier_use = "custom_yolo_crnn" if "custom_yolo_crnn" in registry.available_tiers() else registry.available_tiers()[0]
    n_rows = max(1, len(samples))
    fig, axes = plt.subplots(n_rows, 4, figsize=(12.5, 2.8 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    cols = ["Detected Frame", "Raw Crop", "Rectified", "CLAHE Enhanced"]
    for c_idx, col_name in enumerate(cols):
        axes[0, c_idx].set_title(col_name, fontweight="bold")

    for r_idx, (ip, gt) in enumerate(samples):
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        res = registry.predict_image(bgr, tier=tier_use, enable_rectify=True, enable_lighting=True, enable_grammar=True)
        annotated = draw_predictions(bgr, res.plates)
        axes[r_idx, 0].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        axes[r_idx, 0].set_ylabel(f"GT: {gt}", fontsize=8, fontweight="bold")
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])

        if res.plates:
            p = max(res.plates, key=lambda x: x.combined_confidence)
            for c_i, img_stage in enumerate((p.raw_crop, p.rectified_crop, p.enhanced_crop), start=1):
                axes[r_idx, c_i].imshow(cv2.cvtColor(img_stage, cv2.COLOR_BGR2RGB))
                if c_i == 3:
                    axes[r_idx, c_i].set_xlabel(
                        f"Pred: {p.display_text} ({p.lighting_action}, {p.skew_angle_deg:+.1f}°)",
                        fontsize=8,
                    )
                axes[r_idx, c_i].set_xticks([])
                axes[r_idx, c_i].set_yticks([])
        else:
            for c_i in (1, 2, 3):
                axes[r_idx, c_i].text(0.5, 0.5, "No detection", ha="center", va="center", fontsize=9)
                axes[r_idx, c_i].axis("off")

    fig.suptitle(f"End-to-End ANPR Pipeline Gallery — {tier_labels.get(tier_use, tier_use)}", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "pipeline_visual_gallery.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    registry = ANPRRegistry(cfg)
    registry.load_all(prefer_onnx=False, include_pretrained=True)
    print("Loaded tiers:", registry.available_tiers())
    if registry.errors:
        print("Tier warnings:", registry.errors)

    det_dir = resolve_path(cfg["dataset"]["detection_dir"])
    manifest_dir = resolve_path(cfg["dataset"]["manifest_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    metrics_file = resolve_path(cfg["paths"]["metrics_file"])

    gt_det = _load_yolo_gt(det_dir, split="test", max_images=220)
    ocr_test = _load_ocr_manifest(manifest_dir / "ocr_test.csv", max_n=500)
    e2e_csv = manifest_dir / "unseen_indian_e2e.csv"

    print(f"Evaluating detection on {len(gt_det)} test images ...")
    det_metrics: dict[str, Any] = {}
    for tid in ("classical_cv", "custom_yolo_crnn", "pretrained_onnx"):
        if tid in registry.detectors:
            c_thr = 0.20 if tid == "classical_cv" else float(cfg["detection"]["conf_thresh"])
            det_metrics[tid] = _eval_detector(registry.detectors[tid], gt_det, conf_thresh=c_thr)
            print(f"  {tid}: mAP@0.5={det_metrics[tid]['map50']:.4f}, R={det_metrics[tid]['recall']:.4f}, ms={det_metrics[tid]['latency_ms']:.1f}")

    print(f"Evaluating OCR on {len(ocr_test)} held-out real test crops ...")
    ocr_metrics: dict[str, Any] = {}
    ablation: dict[str, Any] = {}
    for tid in ("classical_cv", "custom_yolo_crnn", "pretrained_onnx"):
        if tid not in registry.ocrs:
            continue
        ocr_metrics[tid] = _eval_ocr_mode(
            registry.ocrs[tid],
            ocr_test,
            enable_rectify=True,
            enable_lighting=True,
            enable_grammar=(tid != "classical_cv"),
            record_confusions=(tid == "custom_yolo_crnn"),
        )
        print(
            f"  {tid}: EM={ocr_metrics[tid]['exact_match'] * 100:.2f}%, "
            f"CER={ocr_metrics[tid]['cer'] * 100:.2f}%, ocr_ms={ocr_metrics[tid]['ocr_ms']:.1f}"
        )
        if tid in ("custom_yolo_crnn", "pretrained_onnx"):
            ablation[tid] = {
                "raw": _eval_ocr_mode(registry.ocrs[tid], ocr_test, False, False, False),
                "rectified_enhanced": _eval_ocr_mode(registry.ocrs[tid], ocr_test, True, True, False),
                "full_pipeline": ocr_metrics[tid],
            }

    print("Evaluating unseen real-world Indian E2E benchmark (DataCluster Labs) ...")
    unseen_e2e = _eval_unseen_e2e(registry, e2e_csv)

    print("Running lighting/glare/tilt/blur stress suite on Tier 2 ...")
    stress_tier = "custom_yolo_crnn" if "custom_yolo_crnn" in registry.ocrs else "pretrained_onnx"
    stress_suite = _eval_stress_suite(registry.ocrs[stress_tier], ocr_test)

    # Latency benchmark summary
    latency = {}
    for tid in registry.available_tiers():
        d_ms = det_metrics.get(tid, {}).get("latency_ms", 0.0)
        r_ms = ocr_metrics.get(tid, {}).get("rectify_ms", 0.0)
        o_ms = ocr_metrics.get(tid, {}).get("ocr_ms", 0.0)
        tot = d_ms + r_ms + o_ms
        latency[tid] = {
            "detect_ms": round(d_ms, 2),
            "rectify_ms": round(r_ms, 2),
            "ocr_ms": round(o_ms, 2),
            "total_ms": round(tot, 2),
            "fps": round(1000.0 / max(tot, 0.1), 1),
        }

    # Include detector & OCR training summary if present
    metrics = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "detection": det_metrics,
        "ocr": ocr_metrics,
        "ablation": ablation,
        "unseen_indian_e2e": unseen_e2e,
        "stress_suite": stress_suite,
        "stress_tier": stress_tier,
        "latency": latency,
        "models": registry.list_metadata(),
    }

    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {metrics_file}")

    # Also test crop_with_padding import usage cleanly via a sanity check
    _ = crop_with_padding

    print(f"Generating 5 evaluation figures in {fig_dir} ...")
    _plot_all_figures(fig_dir, metrics, registry, e2e_csv, ocr_test)
    print("Evaluation complete!")


if __name__ == "__main__":
    main()

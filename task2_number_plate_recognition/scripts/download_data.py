"""Download, deduplicate, split, and verify all public ANPR datasets with zero leakage.

Verified public & ungated Hugging Face datasets:
1. keremberke/license-plate-object-detection (6,176 train / 1,765 val / 882 test full-vehicle scenes)
2. zenitsu09/indian-number-plate (1,709 real Indian tight plate crops, 965 unique plate texts, grouped zero-leakage)
3. Dataclusterlabspvtltd/indian-number-plates-dataset (strictly unseen real HD Indian road E2E benchmark)
+ 4,000 deterministic synthetic Indian HSRP / BH-Series / 2-line crops (strictly OCR train-only).
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path  # noqa: E402
from src.data.splits import (  # noqa: E402
    assert_zero_leakage,
    is_valid_plate_label,
    normalize_plate_label,
    sha256_bytes,
)
from src.data.synthetic_plates import generate_synthetic_ocr_dataset  # noqa: E402


def _save_yolo_label(
    path: Path, boxes_xyxy: list[tuple[float, float, float, float]], w: int, h: int
) -> None:
    lines: list[str] = []
    for x1, y1, x2, y2 in boxes_xyxy:
        x1 = max(0.0, min(float(w - 1), float(x1)))
        y1 = max(0.0, min(float(h - 1), float(y1)))
        x2 = max(x1 + 1.0, min(float(w), float(x2)))
        y2 = max(y1 + 1.0, min(float(h), float(y2)))
        cx = ((x1 + x2) * 0.5) / max(w, 1)
        cy = ((y1 + y2) * 0.5) / max(h, 1)
        bw = (x2 - x1) / max(w, 1)
        bh = (y2 - y1) / max(h, 1)
        if bw > 0.005 and bh > 0.005:
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _pil_from_hf_cell(cell) -> Image.Image:
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path") and Path(cell["path"]).exists():
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise ValueError(f"Unsupported HF image cell type: {type(cell)}")


def _extract_keremberke(raw_dir: Path, det_dir: Path, repo_id: str) -> dict[str, set[str]]:
    print(f"[1/4] Downloading {repo_id} ...")
    hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_map = {"train": "train", "valid": "val", "test": "test"}

    for hf_split, out_split in split_map.items():
        zip_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=f"data/{hf_split}.zip",
            local_dir=str(raw_dir / "keremberke"),
        )
        extract_dir = raw_dir / "keremberke" / f"extracted_{hf_split}"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        out_img_dir = det_dir / "images" / out_split
        out_lbl_dir = det_dir / "labels" / out_split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        coco_files = list(extract_dir.rglob("_annotations.coco.json"))
        if coco_files:
            coco = json.loads(coco_files[0].read_text(encoding="utf-8"))
            img_root = coco_files[0].parent
            by_img: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
            for ann in coco.get("annotations", []):
                bx, by, bw, bh = ann["bbox"]
                by_img[int(ann["image_id"])].append((bx, by, bx + bw, by + bh))
            kept = 0
            for meta in coco.get("images", []):
                src = img_root / meta["file_name"]
                if not src.exists():
                    continue
                h_hex = sha256_bytes(src.read_bytes())
                if h_hex in hashes["train"] or h_hex in hashes["val"] or h_hex in hashes["test"]:
                    continue
                hashes[out_split].add(h_hex)
                stem = f"kb_{out_split}_{kept:05d}"
                shutil.copy2(src, out_img_dir / f"{stem}{src.suffix.lower() or '.jpg'}")
                _save_yolo_label(
                    out_lbl_dir / f"{stem}.txt",
                    by_img.get(int(meta["id"]), []),
                    int(meta["width"]),
                    int(meta["height"]),
                )
                kept += 1
            print(f"  keremberke {out_split}: {kept} images (COCO)")
    return hashes


def _process_zenitsu_ocr(
    raw_dir: Path,
    crops_dir: Path,
    repo_id: str,
    seen_hashes: dict[str, set[str]],
    seed: int,
) -> dict[str, list[dict]]:
    """zenitsu09 contains tightly cropped real Indian plates; group strictly by plate_text."""
    print(f"[2/4] Downloading real Indian OCR crops {repo_id} ...")
    pq_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="data/train-00000-of-00001.parquet",
        local_dir=str(raw_dir / "zenitsu09"),
    )
    records = pq.read_table(pq_path).to_pylist()
    rng = random.Random(seed)

    by_plate: dict[str, list[dict]] = defaultdict(list)
    local_seen: set[str] = set()
    global_seen = set().union(*seen_hashes.values())

    for row in records:
        label = normalize_plate_label(row.get("plate_text", ""))
        if not is_valid_plate_label(label):
            continue
        try:
            pil = _pil_from_hf_cell(row["image"])
        except Exception:
            continue
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=93)
        jb = buf.getvalue()
        h_hex = sha256_bytes(jb)
        if h_hex in local_seen or h_hex in global_seen:
            continue
        local_seen.add(h_hex)
        by_plate[label].append({"jpg_bytes": jb, "sha256": h_hex, "plate_text": label})

    unique_plates = sorted(by_plate.keys())
    rng.shuffle(unique_plates)
    n = len(unique_plates)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)
    split_map = (
        [(p, "train") for p in unique_plates[:n_train]]
        + [(p, "val") for p in unique_plates[n_train : n_train + n_val]]
        + [(p, "test") for p in unique_plates[n_train + n_val :]]
    )

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for plate_text, sp in split_map:
        for item in by_plate[plate_text]:
            seen_hashes[sp].add(item["sha256"])
            out_p = crops_dir / f"zen_{sp}_{item['sha256'][:12]}.jpg"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(item["jpg_bytes"])
            out[sp].append(
                {
                    "image_path": str(out_p),
                    "plate_text": item["plate_text"],
                    "source": "zenitsu09_indian",
                    "state": item["plate_text"][:2],
                    "sha256": item["sha256"],
                }
            )
    print(
        f"  zenitsu09 unique plates={n} -> train={len(out['train'])}, "
        f"val={len(out['val'])}, test={len(out['test'])}"
    )
    return out


def _process_datacluster_unseen(
    raw_dir: Path, manifest_dir: Path, repo_id: str, train_val_hashes: set[str]
) -> tuple[list[str], list[str]]:
    print(f"[3/4] Downloading unseen real Indian benchmark {repo_id} ...")
    local_dir = raw_dir / "datacluster_unseen"
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir))

    xml_files = sorted(local_dir.rglob("*.xml"))
    img_by_stem = {
        p.stem: p for p in local_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    rows: list[list] = []
    extra_hashes: list[str] = []
    sample_imgs: list[str] = []
    for xml_path in xml_files:
        img_path = img_by_stem.get(xml_path.stem)
        if img_path is None:
            continue
        h_hex = sha256_bytes(img_path.read_bytes())
        if h_hex in train_val_hashes:
            continue
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = int(round(float(bb.findtext("xmin", "0"))))
            ymin = int(round(float(bb.findtext("ymin", "0"))))
            xmax = int(round(float(bb.findtext("xmax", "0"))))
            ymax = int(round(float(bb.findtext("ymax", "0"))))
            plate_txt = ""
            attrs = obj.find("attributes")
            if attrs is not None:
                for attr in attrs.findall("attribute"):
                    if attr.findtext("name", "").lower() in {"number_plate_text", "text", "plate_text"}:
                        plate_txt = attr.findtext("value", "")
                        break
            if not plate_txt:
                plate_txt = obj.findtext("plate_text", "") or ""
            norm_txt = normalize_plate_label(plate_txt)
            if not is_valid_plate_label(norm_txt):
                continue
            rows.append([str(img_path), xmin, ymin, xmax, ymax, norm_txt, h_hex])
            extra_hashes.append(h_hex)
            if len(sample_imgs) < 10 and str(img_path) not in sample_imgs:
                sample_imgs.append(str(img_path))

    out_csv = manifest_dir / "unseen_indian_e2e.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_path", "xmin", "ymin", "xmax", "ymax", "plate_text", "sha256"])
        w.writerows(rows)
    print(f"  datacluster unseen Indian E2E: {len(rows)} labeled boxes across {len(set(extra_hashes))} images")
    return extra_hashes, sample_imgs


def _build_demo_samples(samples_dir: Path, datacluster_imgs: list[str], det_dir: Path) -> None:
    samples_dir.mkdir(parents=True, exist_ok=True)
    chosen: list[tuple[str, Path]] = [
        (f"indian_road_{i + 1}.jpg", Path(p)) for i, p in enumerate(datacluster_imgs[:3])
    ]
    kb_imgs = sorted((det_dir / "images" / "test").glob("kb_test_*.jpg"))
    for i, kp in enumerate(kb_imgs[:2]):
        chosen.append((f"multi_scene_{i + 1}.jpg", kp))

    saved_paths: list[Path] = []
    for name, src in chosen:
        if not src.exists():
            continue
        bgr = cv2.imread(str(src))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        if w > 1280:
            bgr = cv2.resize(bgr, (1280, int(h * 1280.0 / w)), interpolation=cv2.INTER_AREA)
        dst = samples_dir / name
        cv2.imwrite(str(dst), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved_paths.append(dst)

    if not saved_paths:
        return

    raw_mp4 = samples_dir / "_tmp_demo.mp4"
    final_mp4 = samples_dir / "demo_traffic_clip.mp4"
    vw, vh, fps = 960, 540, 15
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
    for idx, sp in enumerate(saved_paths[:3]):
        img = cv2.imread(str(sp))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = max(vw / iw, vh / ih) * 1.12
        big = cv2.resize(img, (int(iw * scale), int(ih * scale)))
        bh, bw = big.shape[:2]
        for f in range(40):
            t = f / 39.0
            ox = int((bw - vw) * (t if idx % 2 == 0 else (1.0 - t)))
            oy = int((bh - vh) * (0.35 + 0.3 * np.sin(t * np.pi)))
            frame = big[oy : oy + vh, ox : ox + vw].copy()
            if idx == 1:
                gain = 0.65 + 0.45 * np.sin(t * np.pi)
                frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            writer.write(frame)
    writer.release()

    ff = shutil.which("ffmpeg")
    if not ff:
        cand = Path(r"C:\Program Files\WinGet\Links\ffmpeg.exe")
        ff = str(cand) if cand.exists() else None
    if ff:
        subprocess.run(
            [
                ff, "-y", "-i", str(raw_mp4), "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-loglevel", "error", str(final_mp4),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_mp4), str(final_mp4))


def _write_ocr_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_path", "plate_text", "source", "state", "sha256"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    cfg = load_config()
    ds = cfg["dataset"]
    seed = int(cfg["project"]["seed"])

    raw_dir = resolve_path(ds["raw_dir"])
    det_dir = resolve_path(ds["detection_dir"])
    crops_dir = resolve_path(ds["ocr_crops_dir"])
    syn_dir = resolve_path(ds["synthetic_crops_dir"])
    manifest_dir = resolve_path(ds["manifest_dir"])
    samples_dir = resolve_path(ds["samples_dir"])

    for d in (raw_dir, det_dir, crops_dir, syn_dir, manifest_dir, samples_dir):
        d.mkdir(parents=True, exist_ok=True)

    seen_hashes = _extract_keremberke(raw_dir, det_dir, ds["keremberke_repo"])
    ocr_splits = _process_zenitsu_ocr(raw_dir, crops_dir, ds["zenitsu_repo"], seen_hashes, seed=seed)
    extra_hashes, dc_imgs = _process_datacluster_unseen(
        raw_dir, manifest_dir, ds["datacluster_repo"], seen_hashes["train"] | seen_hashes["val"]
    )

    for sp in ("train", "val", "test"):
        _write_ocr_csv(manifest_dir / f"ocr_{sp}.csv", ocr_splits[sp])

    syn_count = int(ds["synthetic_count"])
    print(f"[4/4] Generating {syn_count} synthetic Indian HSRP/BH/2-line OCR training crops ...")
    n_syn = generate_synthetic_ocr_dataset(
        syn_dir, manifest_dir / "ocr_train_synthetic.csv", count=syn_count, seed=seed
    )

    data_yaml = {
        "path": str(det_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["license_plate"],
    }
    (det_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    _build_demo_samples(samples_dir, dc_imgs, det_dir)

    stats = assert_zero_leakage(
        seen_hashes["train"], seen_hashes["val"], seen_hashes["test"], extra_test_hashes=extra_hashes
    )
    print("\n=== ZERO-LEAKAGE CHECK PASSED ===")
    print(json.dumps(stats, indent=2))
    print(
        f"Real Indian OCR splits -> train={len(ocr_splits['train'])}, val={len(ocr_splits['val'])}, "
        f"test={len(ocr_splits['test'])}, synthetic_train={n_syn}"
    )


if __name__ == "__main__":
    main()

"""Train Tier 2 custom PyTorch CRNN-CTC license plate recognizer + ONNX export."""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path  # noqa: E402
from src.ocr.crnn_ctc import (  # noqa: E402
    NUM_CLASSES,
    build_crnn_model,
    ctc_greedy_decode,
    encode_label,
    preprocess_crop_for_crnn,
)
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
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _load_manifest(csv_path: Path) -> list[tuple[str, str]]:
    if not csv_path.exists():
        return []
    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            img_p = r.get("image_path", "")
            txt = r.get("plate_text", "").strip().upper()
            if img_p and txt and Path(img_p).exists() and len(encode_label(txt)) >= 4:
                rows.append((img_p, txt))
    return rows


class PlateOCRDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, str]],
        img_height: int,
        img_width: int,
        augment: bool = False,
        apply_rectify: bool = True,
    ) -> None:
        self.samples = samples
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment
        self.apply_rectify = apply_rectify
        self.aug = (
            A.Compose(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.30, p=0.65),
                    A.OneOf(
                        [
                            A.MotionBlur(blur_limit=(3, 5), p=1.0),
                            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        ],
                        p=0.30,
                    ),
                    A.GaussNoise(std_range=(0.01, 0.04), p=0.35),
                    A.Affine(
                        scale=(0.90, 1.06),
                        translate_percent=(-0.03, 0.03),
                        rotate=(-8, 8),
                        border_mode=cv2.BORDER_REPLICATE,
                        p=0.55,
                    ),
                    A.Perspective(scale=(0.02, 0.06), p=0.35),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, text = self.samples[idx]
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)

        if self.apply_rectify:
            # Split 2-line plates & normalize lighting consistently with inference
            rres = rectify_and_enhance(
                bgr,
                enable_rectify=False,  # avoid slow Hough inside tight training loop
                enable_lighting=True,
                handle_two_line=True,
            )
            bgr = rres.enhanced_crop

        if self.aug is not None:
            try:
                bgr = self.aug(image=bgr)["image"]
            except Exception:
                pass

        tensor_np = preprocess_crop_for_crnn(bgr, self.img_height, self.img_width)
        target = encode_label(text)
        return torch.from_numpy(tensor_np), target, text


def _collate_fn(batch):
    imgs, targets, texts = zip(*batch)
    img_t = torch.stack(imgs, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.tensor([c for t in targets for c in t], dtype=torch.long)
    return img_t, flat_targets, target_lengths, list(texts)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    exact = 0
    total = 0
    edit_sum = 0
    char_sum = 0
    with torch.no_grad():
        for imgs, _targets, _t_lens, texts in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for i, gt in enumerate(texts):
                pred, _ = ctc_greedy_decode(probs[i])
                total += 1
                if pred == gt:
                    exact += 1
                edit_sum += _levenshtein(pred, gt)
                char_sum += max(1, len(gt))
    em = exact / max(1, total)
    cer = edit_sum / max(1, char_sum)
    return em, cer


def main() -> None:
    cfg = load_config()
    ocfg = cfg["ocr"]
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    manifest_dir = resolve_path(cfg["dataset"]["manifest_dir"])
    real_train = _load_manifest(manifest_dir / "ocr_train.csv")
    syn_train = _load_manifest(manifest_dir / "ocr_train_synthetic.csv")
    val_rows = _load_manifest(manifest_dir / "ocr_val.csv")

    if not real_train or not val_rows:
        raise FileNotFoundError("Missing OCR manifests. Run scripts/download_data.py first.")

    # Up-weight real Indian crops strongly relative to synthetic HSRP/BH/2-line plates
    train_samples = real_train * 4 + syn_train
    print(
        f"[CRNN-CTC] train_samples={len(train_samples)} "
        f"(real={len(real_train)}x4 + syn={len(syn_train)}) | val_real={len(val_rows)}"
    )

    img_h = int(ocfg["img_height"])
    img_w = int(ocfg["img_width"])
    hidden = int(ocfg["hidden_size"])
    epochs = int(ocfg["epochs"])
    batch_size = int(ocfg["batch_size"])
    lr = float(ocfg["lr"])
    wd = float(ocfg["weight_decay"])
    patience = int(ocfg["patience"])

    train_ds = PlateOCRDataset(train_samples, img_h, img_w, augment=True, apply_rectify=True)
    val_ds = PlateOCRDataset(val_rows, img_h, img_w, augment=False, apply_rectify=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_crnn_model(num_classes=NUM_CLASSES, hidden_size=hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[CRNN-CTC] device={device} | params={n_params / 1e6:.2f}M")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_cer = 1e9
    best_em = 0.0
    no_improve = 0
    history: list[dict] = []
    out_pt = resolve_path(cfg["paths"]["crnn_pt"])
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        steps = 0

        for imgs, flat_targets, target_lengths, _texts in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            flat_targets = flat_targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)  # (B, T, C)
                log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
                input_lengths = torch.full(
                    size=(imgs.size(0),), fill_value=logits.size(1), dtype=torch.long, device=device
                )
                loss = criterion(log_probs, flat_targets, input_lengths, target_lengths)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = loss_sum / max(1, steps)
        val_em, val_cer = _evaluate(model, val_loader, device)
        elapsed = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_exact_match": round(val_em, 4),
                "val_cer": round(val_cer, 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
                "sec": round(elapsed, 2),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_EM={val_em * 100:.2f}% | val_CER={val_cer * 100:.2f}% | {elapsed:.1f}s"
        )

        if val_cer < best_cer - 1e-4 or (abs(val_cer - best_cer) <= 1e-4 and val_em > best_em):
            best_cer = val_cer
            best_em = val_em
            no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "img_height": img_h,
                    "img_width": img_w,
                    "hidden_size": hidden,
                    "best_val_cer": best_cer,
                    "best_val_em": best_em,
                },
                str(out_pt),
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val_CER={best_cer * 100:.2f}%)")
                break

    print(f"Saved best CRNN checkpoint -> {out_pt} (val_EM={best_em * 100:.2f}%, val_CER={best_cer * 100:.2f}%)")

    # Export ONNX and verify numerical parity
    out_onnx = resolve_path(cfg["paths"]["crnn_onnx"])
    try:
        ckpt = torch.load(str(out_pt), map_location="cpu", weights_only=True)
        cpu_model = build_crnn_model(num_classes=NUM_CLASSES, hidden_size=hidden)
        cpu_model.load_state_dict(ckpt["model_state"])
        cpu_model.eval()
        dummy = torch.randn(1, 3, img_h, img_w)
        torch.onnx.export(
            cpu_model,
            dummy,
            str(out_onnx),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        pt_out = cpu_model(dummy).detach().numpy()
        ox_out = sess.run(None, {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ox_out)))
        print(f"Exported ONNX -> {out_onnx} ({out_onnx.stat().st_size / (1024 * 1024):.2f} MB) | max_diff={max_diff:.2e}")
    except Exception as exc:
        print(f"  [warn] CRNN ONNX export skipped: {exc}")

    hist_path = resolve_path(cfg["paths"]["history_file"])
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(
        json.dumps(
            {
                "ocr_history": history,
                "best_val_em": round(best_em, 4),
                "best_val_cer": round(best_cer, 4),
                "params": n_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

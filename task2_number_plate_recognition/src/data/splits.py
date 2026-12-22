"""Dataset split, hashing, and zero-leakage assertion utilities."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_plate_label(text: str) -> str:
    """Keep only uppercase ASCII alphanumeric characters."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(text or "")).upper()
    return cleaned


def is_valid_plate_label(text: str, min_len: int = 4, max_len: int = 12) -> bool:
    norm = normalize_plate_label(text)
    return min_len <= len(norm) <= max_len and bool(re.fullmatch(r"[A-Z0-9]+", norm))


def assert_zero_leakage(
    train_hashes: Iterable[str],
    val_hashes: Iterable[str],
    test_hashes: Iterable[str],
    extra_test_hashes: Iterable[str] | None = None,
) -> dict[str, int]:
    """Hard-assert zero SHA-256 hash overlap across dataset splits."""
    tr = set(train_hashes)
    va = set(val_hashes)
    te = set(test_hashes)

    tr_va = tr & va
    tr_te = tr & te
    va_te = va & te
    if tr_va:
        raise AssertionError(f"Data leakage: {len(tr_va)} hashes overlap between train and val")
    if tr_te:
        raise AssertionError(f"Data leakage: {len(tr_te)} hashes overlap between train and test")
    if va_te:
        raise AssertionError(f"Data leakage: {len(va_te)} hashes overlap between val and test")

    stats = {
        "train_unique": len(tr),
        "val_unique": len(va),
        "test_unique": len(te),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }

    if extra_test_hashes is not None:
        ex = set(extra_test_hashes)
        tr_ex = tr & ex
        va_ex = va & ex
        if tr_ex:
            raise AssertionError(
                f"Data leakage: {len(tr_ex)} hashes overlap between train and extra unseen test"
            )
        if va_ex:
            raise AssertionError(
                f"Data leakage: {len(va_ex)} hashes overlap between val and extra unseen test"
            )
        stats["extra_test_unique"] = len(ex)
        stats["train_extra_overlap"] = 0
        stats["val_extra_overlap"] = 0

    return stats

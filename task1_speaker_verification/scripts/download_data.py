"""Download LibriSpeech (optional) and build speaker-disjoint manifests/trials."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve_path

OPENSLR_URLS = {
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
}


class _TqdmHook:
    def __init__(self, desc: str) -> None:
        self.pbar: tqdm | None = None
        self.desc = desc

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.pbar is None:
            self.pbar = tqdm(
                total=total_size if total_size > 0 else None,
                unit="B",
                unit_scale=True,
                desc=self.desc,
            )
        downloaded = block_num * block_size
        if total_size > 0:
            self.pbar.update(min(block_size, max(0, total_size - (downloaded - block_size))))
        else:
            self.pbar.update(block_size)


def download_and_extract(subset: str, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / f"{subset}.tar.gz"
    target_dir = raw_dir / "LibriSpeech" / subset
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[skip] {subset} already extracted at {target_dir}")
        return
    if not archive.exists():
        url = OPENSLR_URLS[subset]
        print(f"[download] {url} -> {archive}")
        hook = _TqdmHook(f"Downloading {subset}")
        urllib.request.urlretrieve(url, str(archive), reporthook=hook)
        if hook.pbar:
            hook.pbar.close()
    print(f"[extract] {archive} -> {raw_dir}")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(path=raw_dir)


def scan_librispeech_split(
    split_dir: Path,
    max_clips_per_speaker: int | None = None,
) -> dict[str, list[tuple[Path, float]]]:
    """Return mapping speaker_id -> list[(flac_path, duration_sec)]."""
    speakers: dict[str, list[tuple[Path, float]]] = {}
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    spk_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    for spk_dir in tqdm(spk_dirs, desc=f"Scanning {split_dir.name}", unit="spk"):
        spk_id = spk_dir.name
        clips: list[tuple[Path, float]] = []
        for flac in sorted(spk_dir.rglob("*.flac")):
            try:
                # Quick size filter skips obviously truncated/empty files without extra reads
                if flac.stat().st_size < 10000:
                    continue
                info = sf.info(str(flac))
                dur = float(info.duration)
                if dur >= 1.5:
                    clips.append((flac, dur))
                    if max_clips_per_speaker is not None and len(clips) >= max_clips_per_speaker:
                        break
            except Exception:
                continue
        if len(clips) >= 4:
            speakers[spk_id] = clips
    return speakers


def generate_trials(
    speakers: dict[str, list[tuple[Path, float]]],
    num_trials: int,
    rng: random.Random,
    project_root: Path,
) -> list[dict[str, str | int]]:
    """Generate balanced positive (same-speaker) and negative (diff-speaker) pairs."""
    spk_ids = sorted(speakers.keys())
    if len(spk_ids) < 2:
        raise ValueError("Need at least 2 speakers to build verification trials.")

    n_pos = num_trials // 2
    n_neg = num_trials - n_pos
    trials: list[dict[str, str | int]] = []
    seen: set[tuple[str, str]] = set()

    def _rel(p: Path) -> str:
        try:
            return p.relative_to(project_root).as_posix()
        except ValueError:
            return str(p)

    # Positive pairs (same speaker, distinct utterances)
    attempts = 0
    while len(trials) < n_pos and attempts < n_pos * 20:
        attempts += 1
        spk = rng.choice(spk_ids)
        clips = speakers[spk]
        if len(clips) < 2:
            continue
        p1, p2 = rng.sample([c[0] for c in clips], 2)
        key = (str(p1), str(p2))
        rev = (str(p2), str(p1))
        if key in seen or rev in seen:
            continue
        seen.add(key)
        trials.append(
            {
                "enroll_path": _rel(p1),
                "test_path": _rel(p2),
                "label": 1,
                "enroll_speaker": spk,
                "test_speaker": spk,
            }
        )

    # Negative pairs (different speakers)
    attempts = 0
    while len(trials) < n_pos + n_neg and attempts < n_neg * 20:
        attempts += 1
        s1, s2 = rng.sample(spk_ids, 2)
        p1 = rng.choice(speakers[s1])[0]
        p2 = rng.choice(speakers[s2])[0]
        key = (str(p1), str(p2))
        rev = (str(p2), str(p1))
        if key in seen or rev in seen:
            continue
        seen.add(key)
        trials.append(
            {
                "enroll_path": _rel(p1),
                "test_path": _rel(p2),
                "label": 0,
                "enroll_speaker": s1,
                "test_speaker": s2,
            }
        )

    rng.shuffle(trials)
    return trials


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_manifests(cfg: dict) -> None:
    project_root = Path(__file__).resolve().parent.parent
    ds_cfg = cfg["dataset"]
    libri_dir = resolve_path(ds_cfg["librispeech_dir"])
    manifest_dir = resolve_path(ds_cfg["manifest_dir"])
    seed = int(ds_cfg["seed"])
    rng = random.Random(seed)

    max_clips = int(ds_cfg["max_clips_per_train_speaker"])
    print(f"[scan] Scanning {libri_dir / 'train-clean-100'} ...", flush=True)
    train100 = scan_librispeech_split(
        libri_dir / "train-clean-100",
        max_clips_per_speaker=max_clips + 5,
    )
    print(f"[scan] Found {len(train100)} valid speakers in train-clean-100", flush=True)

    print(f"[scan] Scanning {libri_dir / 'test-clean'} ...", flush=True)
    test_clean = scan_librispeech_split(libri_dir / "test-clean", max_clips_per_speaker=60)
    print(f"[scan] Found {len(test_clean)} valid speakers in test-clean", flush=True)

    # Deterministic speaker-disjoint split inside train-clean-100
    all_train_spks = sorted(train100.keys())
    rng.shuffle(all_train_spks)

    n_val = min(int(ds_cfg["val_speakers"]), max(10, len(all_train_spks) // 10))
    val_spks = sorted(all_train_spks[:n_val])
    train_spks = sorted(all_train_spks[n_val:])
    test_spks = sorted(test_clean.keys())

    # HARD LEAKAGE ASSERTIONS
    assert set(train_spks).isdisjoint(set(val_spks)), "Speaker leakage between train and val!"
    assert set(train_spks).isdisjoint(set(test_spks)), "Speaker leakage between train and test!"
    assert set(val_spks).isdisjoint(set(test_spks)), "Speaker leakage between val and test!"

    def _rel(p: Path) -> str:
        try:
            return p.relative_to(project_root).as_posix()
        except ValueError:
            return str(p)

    train_rows: list[dict] = []
    for idx, spk in enumerate(train_spks):
        clips = list(train100[spk])
        rng.shuffle(clips)
        for p, dur in clips[:max_clips]:
            train_rows.append(
                {
                    "speaker_id": spk,
                    "speaker_idx": idx,
                    "path": _rel(p),
                    "duration_sec": round(dur, 3),
                }
            )

    val_rows: list[dict] = []
    for idx, spk in enumerate(val_spks):
        for p, dur in train100[spk]:
            val_rows.append(
                {
                    "speaker_id": spk,
                    "speaker_idx": idx,
                    "path": _rel(p),
                    "duration_sec": round(dur, 3),
                }
            )

    val_speakers_dict = {s: train100[s] for s in val_spks}
    val_trials = generate_trials(
        val_speakers_dict, int(ds_cfg["val_trials"]), rng, project_root
    )
    test_trials = generate_trials(
        test_clean, int(ds_cfg["test_trials"]), rng, project_root
    )

    write_csv(
        manifest_dir / "train_manifest.csv",
        ["speaker_id", "speaker_idx", "path", "duration_sec"],
        train_rows,
    )
    write_csv(
        manifest_dir / "val_manifest.csv",
        ["speaker_id", "speaker_idx", "path", "duration_sec"],
        val_rows,
    )
    write_csv(
        manifest_dir / "val_trials.csv",
        ["enroll_path", "test_path", "label", "enroll_speaker", "test_speaker"],
        val_trials,
    )
    write_csv(
        manifest_dir / "test_trials.csv",
        ["enroll_path", "test_path", "label", "enroll_speaker", "test_speaker"],
        test_trials,
    )

    print(
        f"[done] train={len(train_spks)} spks ({len(train_rows)} clips) | "
        f"val={len(val_spks)} spks ({len(val_trials)} trials) | "
        f"test={len(test_spks)} spks ({len(test_trials)} trials)"
    )
    print("[verified] Zero speaker overlap across train / val / test splits.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LibriSpeech and build manifests.")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Skip downloading and build manifests from already extracted audio.",
    )
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])

    if not args.prepare_only:
        download_and_extract("test-clean", raw_dir)
        download_and_extract("train-clean-100", raw_dir)

    prepare_manifests(cfg)


if __name__ == "__main__":
    main()

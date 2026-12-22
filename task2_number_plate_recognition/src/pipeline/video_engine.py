"""Real-time video ANPR tracker with IoU association, confidence-weighted voting, and best-crop capture."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.detection.base import compute_iou
from src.ocr.postprocess import format_and_validate_plate
from src.pipeline.registry import PlatePrediction


def _laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class _TrackVote:
    final_text: str
    raw_text: str
    confidence: float
    is_valid: bool
    format_type: str
    state_code: str | None
    state_name: str | None
    lighting_action: str
    skew_angle_deg: float
    is_two_line: bool
    sharpness: float
    timestamp_sec: float


@dataclass
class SightingRecord:
    track_id: int
    first_seen_sec: float
    last_seen_sec: float
    frame_count: int
    consensus_plate: str
    display_plate: str
    raw_text: str
    format_type: str
    state_code: str | None
    state_name: str | None
    avg_confidence: float
    lighting_action: str
    skew_angle_deg: float
    is_two_line: bool
    best_crop_bgr: np.ndarray | None = field(default=None, repr=False)


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[int, int, int, int]
    first_seen_sec: float
    last_seen_sec: float
    missed_frames: int = 0
    votes: list[_TrackVote] = field(default_factory=list)
    best_crop_bgr: np.ndarray | None = None
    best_score: float = -1.0
    confirmed_emitted: bool = False


class VideoANPRTracker:
    """Associates per-frame detections into stable vehicle plate tracks with temporal voting."""

    def __init__(
        self,
        iou_thresh: float = 0.30,
        max_missed: int = 12,
        min_votes: int = 3,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.min_votes = min_votes
        self._next_id = 1
        self._active: list[_TrackState] = []
        self._finalized: list[SightingRecord] = []

    def _build_sighting(self, tr: _TrackState) -> SightingRecord | None:
        non_empty = [v for v in tr.votes if v.final_text]
        if not non_empty:
            return None

        # Confidence-weighted voting with bonus for format-valid Indian plates
        weighted_scores: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        confs: dict[str, list[float]] = defaultdict(list)
        meta_by_text: dict[str, _TrackVote] = {}

        for v in non_empty:
            bonus = 1.35 if v.format_type in ("INDIAN_HSRP", "INDIAN_BH") else (1.1 if v.is_valid else 0.75)
            weighted_scores[v.final_text] += max(0.05, v.confidence) * bonus
            counts[v.final_text] += 1
            confs[v.final_text].append(v.confidence)
            if v.final_text not in meta_by_text or v.confidence > meta_by_text[v.final_text].confidence:
                meta_by_text[v.final_text] = v

        winner_text = max(weighted_scores.items(), key=lambda kv: kv[1])[0]
        winner_meta = meta_by_text[winner_text]
        vres = format_and_validate_plate(winner_text, enable_indian_grammar=True)
        avg_conf = float(np.mean(confs[winner_text]))

        return SightingRecord(
            track_id=tr.track_id,
            first_seen_sec=round(tr.first_seen_sec, 2),
            last_seen_sec=round(tr.last_seen_sec, 2),
            frame_count=len(tr.votes),
            consensus_plate=vres.final_text,
            display_plate=vres.display_text,
            raw_text=winner_meta.raw_text,
            format_type=vres.format_type,
            state_code=vres.state_code,
            state_name=vres.state_name,
            avg_confidence=round(avg_conf, 4),
            lighting_action=winner_meta.lighting_action,
            skew_angle_deg=winner_meta.skew_angle_deg,
            is_two_line=winner_meta.is_two_line,
            best_crop_bgr=tr.best_crop_bgr.copy() if tr.best_crop_bgr is not None else None,
        )

    def update(
        self, detections: list[PlatePrediction], timestamp_sec: float
    ) -> list[SightingRecord]:
        """Update tracks with one frame's detections. Returns newly confirmed sightings."""
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy best-IoU matching
        pairs: list[tuple[float, int, int]] = []
        for t_idx, tr in enumerate(self._active):
            for d_idx, det in enumerate(detections):
                iou = compute_iou(tr.bbox, tuple(det.bbox))
                if iou >= self.iou_thresh:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(key=lambda p: p[0], reverse=True)

        for _iou, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            self._append_det(self._active[t_idx], detections[d_idx], timestamp_sec)

        # Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx in matched_dets:
                continue
            tr = _TrackState(
                track_id=self._next_id,
                bbox=tuple(det.bbox),
                first_seen_sec=timestamp_sec,
                last_seen_sec=timestamp_sec,
            )
            self._next_id += 1
            self._append_det(tr, det, timestamp_sec)
            self._active.append(tr)

        # Age unmatched tracks and retire expired ones
        newly_confirmed: list[SightingRecord] = []
        still_active: list[_TrackState] = []
        for t_idx, tr in enumerate(self._active):
            if t_idx not in matched_tracks and tr.last_seen_sec < timestamp_sec:
                tr.missed_frames += 1

            if tr.missed_frames > self.max_missed:
                if not tr.confirmed_emitted and len(tr.votes) >= self.min_votes:
                    rec = self._build_sighting(tr)
                    if rec is not None:
                        self._finalized.append(rec)
                        newly_confirmed.append(rec)
            else:
                still_active.append(tr)
                if not tr.confirmed_emitted and len(tr.votes) >= self.min_votes:
                    rec = self._build_sighting(tr)
                    if rec is not None:
                        tr.confirmed_emitted = True
                        self._finalized.append(rec)
                        newly_confirmed.append(rec)

        self._active = still_active
        return newly_confirmed

    def _append_det(self, tr: _TrackState, det: PlatePrediction, timestamp_sec: float) -> None:
        tr.bbox = tuple(det.bbox)
        tr.last_seen_sec = timestamp_sec
        tr.missed_frames = 0
        sharp = _laplacian_sharpness(det.enhanced_crop)
        tr.votes.append(
            _TrackVote(
                final_text=det.final_text,
                raw_text=det.raw_text,
                confidence=det.combined_confidence,
                is_valid=det.is_valid,
                format_type=det.format_type,
                state_code=det.state_code,
                state_name=det.state_name,
                lighting_action=det.lighting_action,
                skew_angle_deg=det.skew_angle_deg,
                is_two_line=det.is_two_line,
                sharpness=sharp,
                timestamp_sec=timestamp_sec,
            )
        )
        quality_score = det.combined_confidence * 100.0 + min(sharp, 600.0) * 0.05
        if quality_score > tr.best_score:
            tr.best_score = quality_score
            tr.best_crop_bgr = det.raw_crop.copy()

    def finalize(self) -> list[SightingRecord]:
        """Flush remaining active tracks with >= min_votes and return deduplicated sightings."""
        for tr in self._active:
            if not tr.confirmed_emitted and len(tr.votes) >= self.min_votes:
                rec = self._build_sighting(tr)
                if rec is not None:
                    self._finalized.append(rec)
            elif tr.confirmed_emitted:
                # Refresh finalized record with complete voting history
                rec = self._build_sighting(tr)
                if rec is not None:
                    for i, existing in enumerate(self._finalized):
                        if existing.track_id == tr.track_id:
                            self._finalized[i] = rec
                            break
        self._active = []
        return list(self._finalized)

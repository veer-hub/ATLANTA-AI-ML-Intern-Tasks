"""Unit tests for rectification, lighting normalization, CTC decode, and video tracker."""

from __future__ import annotations

import numpy as np

from src.data.stress_suite import STRESS_CONDITIONS, apply_stress_condition
from src.ocr.crnn_ctc import ALPHABET, NUM_CLASSES, ctc_greedy_decode
from src.pipeline.registry import PlatePrediction
from src.pipeline.video_engine import VideoANPRTracker
from src.rectification.enhance import rectify_and_enhance


def test_rectification_dark_and_glare_actions():
    dark = np.full((60, 200, 3), 28, dtype=np.uint8)
    dark[18:42, 40:160] = 55
    res_dark = rectify_and_enhance(dark, enable_rectify=False, enable_lighting=True)
    assert res_dark.lighting_action == "brightened"
    assert float(res_dark.enhanced_crop.mean()) > float(dark.mean())

    glare = np.full((60, 200, 3), 235, dtype=np.uint8)
    glare[18:42, 40:160] = 180
    res_glare = rectify_and_enhance(glare, enable_rectify=False, enable_lighting=True)
    assert res_glare.lighting_action == "glare_suppressed"
    assert float(res_glare.enhanced_crop.mean()) < float(glare.mean())


def test_two_line_plate_split():
    # Tall aspect ratio (< 1.9) with genuine bimodal 2-row ink gap triggers split & horizontal stitch
    img = np.full((100, 150, 3), 240, dtype=np.uint8)
    img[12:42, 20:130] = 20
    img[58:88, 20:130] = 20
    res = rectify_and_enhance(img, enable_rectify=False, enable_lighting=True, handle_two_line=True)
    assert res.is_two_line is True
    assert res.enhanced_crop.shape[0] == 48
    assert res.enhanced_crop.shape[1] > res.enhanced_crop.shape[0] * 2.5


def test_tilted_single_line_plate_not_split():
    # A wide single-line plate tilted by 15 degrees must NOT be falsely sliced as two-line
    plate = np.full((60, 260, 3), 240, dtype=np.uint8)
    plate[16:44, 24:236] = 20
    tilted, _ = apply_stress_condition(plate, "tilt_15", seed=1)
    res = rectify_and_enhance(tilted, enable_rectify=True, enable_lighting=True, handle_two_line=True)
    assert res.is_two_line is False


def test_stress_suite_all_conditions():
    img = np.full((120, 280, 3), 160, dtype=np.uint8)
    bbox = (40, 30, 240, 90)
    for cond in STRESS_CONDITIONS:
        out, nbox = apply_stress_condition(img, cond, seed=7, bbox=bbox)
        assert out.shape[2] == 3
        assert out.dtype == np.uint8
        assert nbox is not None and len(nbox) == 4


def test_ctc_greedy_decode():
    # Sequence: 'M', 'M', blank, 'H', '1', '2'
    t = 8
    probs = np.full((t, NUM_CLASSES), 1e-4, dtype=np.float32)
    idx_m = ALPHABET.index("M") + 1
    idx_h = ALPHABET.index("H") + 1
    idx_1 = ALPHABET.index("1") + 1
    idx_2 = ALPHABET.index("2") + 1
    seq = [idx_m, idx_m, 0, idx_h, idx_1, idx_1, 0, idx_2]
    for step, c in enumerate(seq):
        probs[step, c] = 0.96
    text, conf = ctc_greedy_decode(probs)
    assert text == "MH12"
    assert conf > 0.9


def _make_det(text: str, conf: float, bbox: list[int], fmt: str = "INDIAN_HSRP") -> PlatePrediction:
    crop = np.full((40, 120, 3), 200, dtype=np.uint8)
    return PlatePrediction(
        bbox=bbox,
        det_confidence=conf,
        raw_crop=crop,
        rectified_crop=crop,
        enhanced_crop=crop,
        skew_angle_deg=0.0,
        mean_luma=180.0,
        lighting_action="normal",
        is_two_line=False,
        raw_text=text,
        final_text=text,
        display_text=text,
        format_type=fmt,
        is_valid=True,
        state_code="MH" if fmt == "INDIAN_HSRP" else None,
        state_name="Maharashtra" if fmt == "INDIAN_HSRP" else None,
        corrected=False,
        ocr_confidence=conf,
        combined_confidence=conf,
    )


def test_video_tracker_consensus_voting():
    tracker = VideoANPRTracker(iou_thresh=0.3, max_missed=5, min_votes=3)
    # Two frames read MH12DE1434 (high conf), one frame flickers to MH12DE143A
    assert tracker.update([_make_det("MH12DE1434", 0.91, [100, 100, 260, 150])], 0.0) == []
    assert tracker.update([_make_det("MH12DE143A", 0.55, [104, 101, 264, 151], fmt="GENERIC")], 0.1) == []
    confirmed = tracker.update([_make_det("MH12DE1434", 0.93, [108, 102, 268, 152])], 0.2)
    assert len(confirmed) == 1
    assert confirmed[0].consensus_plate == "MH12DE1434"
    assert confirmed[0].format_type == "INDIAN_HSRP"
    final = tracker.finalize()
    assert len(final) == 1
    assert final[0].frame_count == 3

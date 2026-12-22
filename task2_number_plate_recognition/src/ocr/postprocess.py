"""Indian HSRP (single/two-line) & Bharat (BH) Series plate validator and confusion fixer."""

from __future__ import annotations

import re
from dataclasses import dataclass

INDIAN_STATE_CODES: dict[str, str] = {
    "AN": "Andaman & Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Dadra & Nagar Haveli and Daman & Diu",
    "DL": "Delhi",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu & Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

LEGACY_STATE_CODES: dict[str, str] = {
    "TS": "Telangana",
    "OR": "Odisha",
    "UA": "Uttarakhand",
    "DN": "Dadra & Nagar Haveli",
}

ALL_VALID_STATES: dict[str, str] = {**INDIAN_STATE_CODES, **LEGACY_STATE_CODES}

TO_DIGIT: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}

TO_LETTER: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

_HSRP_RE = re.compile(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{1,3})([0-9]{4})$")
_BH_RE = re.compile(r"^([0-9]{2})(BH)([0-9]{4})([A-Z]{2})$")


@dataclass(frozen=True)
class PlateValidationResult:
    raw_text: str
    final_text: str
    display_text: str
    format_type: str  # INDIAN_HSRP | INDIAN_BH | GENERIC
    is_valid: bool
    state_code: str | None
    state_name: str | None
    corrected: bool


def _coerce_digits(s: str) -> str:
    return "".join(TO_DIGIT.get(ch, ch) for ch in s)


def _coerce_letters(s: str) -> str:
    return "".join(TO_LETTER.get(ch, ch) for ch in s)


def _clean_alnum(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(text or "")).upper()


def _try_bh_series(cleaned: str) -> PlateValidationResult | None:
    if len(cleaned) != 10:
        return None
    mid = cleaned[2:4]
    if mid not in {"BH", "8H", "BM", "8M", "BN", "RH"}:
        return None
    yy = _coerce_digits(cleaned[0:2])
    serial = _coerce_digits(cleaned[4:8])
    suffix = _coerce_letters(cleaned[8:10])
    candidate = f"{yy}BH{serial}{suffix}"
    m = _BH_RE.fullmatch(candidate)
    if not m:
        return None
    year_num = int(m.group(1))
    # BH series launched in 2021; allow 20..39 window so random plates don't false-match
    if not (20 <= year_num <= 39):
        return None
    display = f"{m.group(1)} BH {m.group(3)} {m.group(4)}"
    return PlateValidationResult(
        raw_text=cleaned,
        final_text=candidate,
        display_text=display,
        format_type="INDIAN_BH",
        is_valid=True,
        state_code="BH",
        state_name="Bharat Series (All-India)",
        corrected=(candidate != cleaned),
    )


def _try_hsrp(cleaned: str) -> PlateValidationResult | None:
    # Support standard lengths 8..11 (e.g. DL1C1234, MH12DE1434, DL01CAA1234)
    if len(cleaned) < 8 or len(cleaned) > 11:
        return None

    state_cand = _coerce_letters(cleaned[:2])
    if state_cand not in ALL_VALID_STATES:
        return None

    tail = _coerce_digits(cleaned[-4:])
    if not tail.isdigit():
        return None

    middle = cleaned[2:-4]  # len 2..5: (rto: 1..2 digits) + (series: 1..3 letters)
    candidates: list[tuple[int, str, str, str, str]] = []

    for rto_len in (2, 1):
        if rto_len >= len(middle):
            continue
        ser_len = len(middle) - rto_len
        if not (1 <= ser_len <= 3):
            continue
        raw_rto = middle[:rto_len]
        raw_ser = middle[rto_len:]
        rto = _coerce_digits(raw_rto)
        ser = _coerce_letters(raw_ser)
        if not (rto.isdigit() and ser.isalpha()):
            continue
        # Penalize character substitutions so exact original pattern wins ties
        edits = sum(a != b for a, b in zip(state_cand + rto + ser + tail, cleaned))
        # In India, 2-digit RTO codes (01-99) are the standard; 1-digit RTO + 3-letter series starting with O/I is rare
        rto_bonus = 0 if rto_len == 2 else 3
        candidates.append((edits * 2 + rto_bonus, state_cand, rto, ser, tail))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    edits_score, st, rto, ser, num = candidates[0]
    # Guard against over-aggressive coercion (at most 3 char substitutions)
    if edits_score > 7:
        return None

    final_text = f"{st}{rto}{ser}{num}"
    if not _HSRP_RE.fullmatch(final_text):
        return None

    return PlateValidationResult(
        raw_text=cleaned,
        final_text=final_text,
        display_text=f"{st} {rto} {ser} {num}",
        format_type="INDIAN_HSRP",
        is_valid=True,
        state_code=st,
        state_name=ALL_VALID_STATES[st],
        corrected=(final_text != cleaned),
    )


def format_and_validate_plate(
    raw_text: str, enable_indian_grammar: bool = True
) -> PlateValidationResult:
    """Normalize, optionally apply Indian HSRP/BH confusion-aware correction, or fallback cleanly."""
    cleaned = _clean_alnum(raw_text)
    if not cleaned:
        return PlateValidationResult(
            raw_text="",
            final_text="",
            display_text="",
            format_type="GENERIC",
            is_valid=False,
            state_code=None,
            state_name=None,
            corrected=False,
        )

    # Strip leading "IND" blue-strip OCR artifact if present before a plausible plate string
    stripped = cleaned
    if stripped.startswith("IND") and len(stripped) >= 11:
        candidate_strip = stripped[3:]
        if _try_hsrp(candidate_strip) is not None or _try_bh_series(candidate_strip) is not None:
            stripped = candidate_strip

    if enable_indian_grammar:
        bh = _try_bh_series(stripped)
        if bh is not None:
            return PlateValidationResult(
                raw_text=cleaned,
                final_text=bh.final_text,
                display_text=bh.display_text,
                format_type=bh.format_type,
                is_valid=True,
                state_code=bh.state_code,
                state_name=bh.state_name,
                corrected=(bh.final_text != cleaned),
            )

        hsrp = _try_hsrp(stripped)
        if hsrp is not None:
            return PlateValidationResult(
                raw_text=cleaned,
                final_text=hsrp.final_text,
                display_text=hsrp.display_text,
                format_type=hsrp.format_type,
                is_valid=True,
                state_code=hsrp.state_code,
                state_name=hsrp.state_name,
                corrected=(hsrp.final_text != cleaned),
            )

    # Even without coercion, still tag strictly matching Indian plates for UI metadata
    m_bh = _BH_RE.fullmatch(stripped)
    if m_bh and 20 <= int(m_bh.group(1)) <= 39:
        return PlateValidationResult(
            raw_text=cleaned,
            final_text=stripped,
            display_text=f"{m_bh.group(1)} BH {m_bh.group(3)} {m_bh.group(4)}",
            format_type="INDIAN_BH",
            is_valid=True,
            state_code="BH",
            state_name="Bharat Series (All-India)",
            corrected=(stripped != cleaned),
        )
    m_hsrp = _HSRP_RE.fullmatch(stripped)
    if m_hsrp and m_hsrp.group(1) in ALL_VALID_STATES:
        st = m_hsrp.group(1)
        return PlateValidationResult(
            raw_text=cleaned,
            final_text=stripped,
            display_text=f"{st} {m_hsrp.group(2)} {m_hsrp.group(3)} {m_hsrp.group(4)}",
            format_type="INDIAN_HSRP",
            is_valid=True,
            state_code=st,
            state_name=ALL_VALID_STATES[st],
            corrected=(stripped != cleaned),
        )

    return PlateValidationResult(
        raw_text=cleaned,
        final_text=cleaned,
        display_text=cleaned,
        format_type="GENERIC",
        is_valid=(4 <= len(cleaned) <= 12),
        state_code=None,
        state_name=None,
        corrected=False,
    )

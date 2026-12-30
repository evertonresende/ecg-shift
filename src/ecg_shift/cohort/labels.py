"""Canonical cross-site label parsing, Ningbo AF masking, and clinical QA helpers.

Encodes the Phase 0 audit rules so cohort manifests and training pipelines
cannot silently fall into known cross-hospital label-policy traps:

1. PTB-XL rhythm SCP codes (SR, SBRAD, STACH, AFIB, AFLT) carry likelihood 0.0
   by convention ("not scored", not negative) and must be parsed by key
   presence rather than likelihood > 0.
2. SNOMED-CT bundle branch blocks follow PhysioNet/CinC Challenge 2021
   dx_mapping_scored equivalence pairs: {164909002 (LBBB), 733534002 (Complete
   LBBB)} -> LBBB and {59118001 (RBBB), 713427006 (Complete RBBB)} -> RBBB,
   while keeping IRBBB (713426002) and ILBBB (251120003) as separate audit
   columns. Note: in ecg-arrhythmia 1.0.0 Chapman-Shaoxing, upstream
   ConditionNames_SNOMED-CT.csv erroneously maps LAFB/LPFB onto 164909002
   (audited in Phase 2).
3. In PhysioNet ecg-arrhythmia 1.0.0, Ningbo records (JS10647..JS45551) have
   0 AF (164889003) labels and 7,615 AFL (164890007) labels. AF must be
   masked (label=None, mask=False) on Ningbo rather than treated as negative,
   with AF_or_AFL retained for sensitivity analysis.
"""

from __future__ import annotations

import ast
import math
import numbers
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from ecg_shift.constants import DESCRIPTIVE_CLASSES, PRIMARY_CLASSES

CohortSubset = Literal["ptbxl", "chapman_shaoxing", "ningbo", "g12ec"]

CHAPMAN_SHAOXING_MAX_JS_ID: int = 10646
NINGBO_MAX_JS_ID: int = 45551
_JS_RECORD_RE = re.compile(r"(?:^|/)JS(\d+)(?:\.[A-Za-z0-9]+)?$")
_TOP_CODED_AGE_STRINGS: frozenset[str] = frozenset({">89", ">=90", "90+"})
MAX_PLAUSIBLE_HUMAN_AGE: float = 120.0
PTBXL_TOP_CODED_AGE_SENTINEL: float = 300.0

# PTB-XL SCP codes mapped to canonical ecg-shift primary and descriptive classes.
PTBXL_PRIMARY_SCP_MAP: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "AF": ("AFIB",),
        "SB": ("SBRAD",),
        "STach": ("STACH",),
        "1AVB": ("1AVB",),
        "LBBB": ("CLBBB",),
        "RBBB": ("CRBBB",),
    }
)

PTBXL_DESCRIPTIVE_SCP_MAP: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "NSR": ("SR",),
        "AFL": ("AFLT",),
    }
)

PTBXL_RHYTHM_SCP_CODES: frozenset[str] = frozenset(
    {
        "SR",
        "AFIB",
        "STACH",
        "SARRH",
        "SBRAD",
        "PACE",
        "SVARR",
        "BIGU",
        "AFLT",
        "SVTAC",
        "PSVT",
        "TRIGU",
    }
)

# SNOMED-CT mappings following PhysioNet Challenge 2021 equivalence rules.
SNOMED_PRIMARY_MAP: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "AF": frozenset({"164889003"}),
        "SB": frozenset({"426177001"}),
        "STach": frozenset({"427084000"}),
        "1AVB": frozenset({"270492004"}),
        "LBBB": frozenset({"164909002", "733534002"}),
        "RBBB": frozenset({"59118001", "713427006"}),
    }
)

SNOMED_DESCRIPTIVE_MAP: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "NSR": frozenset({"426783006"}),
        "AFL": frozenset({"164890007"}),
    }
)

SNOMED_IRBBB_CODE: str = "713426002"
SNOMED_ILBBB_CODE: str = "251120003"

SNOMED_RHYTHM_CODES: frozenset[str] = frozenset(
    {
        "426783006",  # NSR
        "164889003",  # AF
        "164890007",  # AFL
        "426177001",  # SB
        "427084000",  # STach
        "427393009",  # SA
        "426761007",  # SVT
        "713422000",  # ATach
        "233896004",  # AVNRT
        "251166008",  # AVNRT alt
        "233897008",  # AVRT
        "195101003",  # SAAWR/WAP
        "17366009",  # SAAWR alt
        "10370003",  # Pacing rhythm
        "29320008",  # AVJR
        "106068003",  # ARH
        "426627000",  # Brady
        "426648003",  # JTach
        "426664006",  # AJR
        "81898007",  # VEsR
        "49260003",  # IR
        "61277005",  # AIVR
        "233892002",  # AAR
        "164895002",  # VTach
        "164896001",  # VF
        "111288001",  # VFL
        "67198005",  # PSVT
    }
)

MIMIC_RR_SENTINELS: frozenset[int] = frozenset({29999, 32767, 65535})
MIN_PLAUSIBLE_RR_MS: float = 200.0
MAX_PLAUSIBLE_RR_MS: float = 3000.0


@dataclass(frozen=True)
class ParsedECGLabels:
    """Immutable canonical binary targets, masks, and label-policy audit flags."""

    cohort_subset: CohortSubset
    primary: Mapping[str, int | None]
    primary_mask: Mapping[str, bool]
    descriptive: Mapping[str, int]
    af_or_afl: int
    irbbb: int
    ilbbb: int
    has_rhythm_label: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "primary", MappingProxyType(dict(self.primary)))
        object.__setattr__(
            self, "primary_mask", MappingProxyType(dict(self.primary_mask))
        )
        object.__setattr__(
            self, "descriptive", MappingProxyType(dict(self.descriptive))
        )


def _is_bool_scalar(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_missing_na(value: object) -> bool:
    return value is None or type(value).__name__ == "NAType"


def classify_ecg_arrhythmia_subset(
    record_name: str,
) -> Literal["chapman_shaoxing", "ningbo"]:
    """Classify an ecg-arrhythmia 1.0.0 record stem as Chapman-Shaoxing or Ningbo."""
    match = _JS_RECORD_RE.search(record_name.strip())
    if match is None:
        raise ValueError(
            f"Cannot classify ecg-arrhythmia subset from record name {record_name!r}; "
            "expected JS<digits> stem (e.g. JS00001 or WFDBRecords/12/120/JS11400)"
        )
    js_id = int(match.group(1))
    if js_id < 1:
        raise ValueError(f"Invalid JS record number in {record_name!r}")
    if js_id > NINGBO_MAX_JS_ID:
        warnings.warn(
            f"JS record ID {js_id} exceeds documented ecg-arrhythmia 1.0.0 "
            f"Ningbo upper bound ({NINGBO_MAX_JS_ID}); classifying as 'ningbo'.",
            UserWarning,
            stacklevel=2,
        )
    return "chapman_shaoxing" if js_id <= CHAPMAN_SHAOXING_MAX_JS_ID else "ningbo"


def _coerce_scp_codes(
    scp_codes: str | Mapping[str, float],
) -> dict[str, float]:
    if isinstance(scp_codes, str):
        try:
            parsed = ast.literal_eval(scp_codes)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Malformed scp_codes literal: {scp_codes!r}") from exc
        if not isinstance(parsed, dict):
            raise TypeError(
                f"Parsed scp_codes must be a dict, got {type(parsed).__name__}"
            )
        raw_map: Mapping[str, object] = parsed
    elif isinstance(scp_codes, Mapping):
        raw_map = scp_codes
    else:
        raise TypeError(
            f"scp_codes must be a dict or dict literal str, "
            f"got {type(scp_codes).__name__}"
        )

    out: dict[str, float] = {}
    for key, val in raw_map.items():
        if not isinstance(key, str):
            raise TypeError(f"SCP code key must be str, got {type(key).__name__}")
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("Empty SCP code key is not allowed")
        if cleaned_key in out:
            raise ValueError(
                f"Duplicate SCP code key after stripping whitespace: {cleaned_key!r}"
            )
        if _is_bool_scalar(val) or not isinstance(val, numbers.Real):
            raise TypeError(
                f"SCP likelihood for {cleaned_key!r} must be numeric, "
                f"got {type(val).__name__}"
            )
        fval = float(val)
        if not math.isfinite(fval) or not 0.0 <= fval <= 100.0:
            raise ValueError(
                f"SCP likelihood for {cleaned_key!r} must be in [0, 100], got {val!r}"
            )
        out[cleaned_key] = fval
    return out


def parse_ptbxl_labels(
    scp_codes: str | Mapping[str, float],
    *,
    min_diagnostic_likelihood: float = 0.0,
) -> ParsedECGLabels:
    """Parse PTB-XL scp_codes respecting the rhythm likelihood == 0.0 convention."""
    if _is_bool_scalar(min_diagnostic_likelihood) or not isinstance(
        min_diagnostic_likelihood, numbers.Real
    ):
        raise TypeError(
            "min_diagnostic_likelihood must be numeric, "
            f"got {type(min_diagnostic_likelihood).__name__}"
        )
    threshold = float(min_diagnostic_likelihood)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 100.0:
        raise ValueError(
            "min_diagnostic_likelihood must be in [0.0, 100.0], "
            f"got {min_diagnostic_likelihood}"
        )
    codes = _coerce_scp_codes(scp_codes)

    def has_code(code: str) -> bool:
        if code not in codes:
            return False
        if code in PTBXL_RHYTHM_SCP_CODES:
            # Rhythm statements in PTB-XL carry likelihood 0.0 when present.
            return True
        return codes[code] >= threshold

    primary: dict[str, int | None] = {}
    primary_mask: dict[str, bool] = {}
    for cls in PRIMARY_CLASSES:
        scp_list = PTBXL_PRIMARY_SCP_MAP[cls]
        primary[cls] = int(any(has_code(code) for code in scp_list))
        primary_mask[cls] = True

    descriptive: dict[str, int] = {
        cls: int(any(has_code(code) for code in PTBXL_DESCRIPTIVE_SCP_MAP[cls]))
        for cls in DESCRIPTIVE_CLASSES
    }
    af_or_afl = int(bool(primary["AF"]) or bool(descriptive["AFL"]))
    has_rhythm = any(code in PTBXL_RHYTHM_SCP_CODES for code in codes)

    return ParsedECGLabels(
        cohort_subset="ptbxl",
        primary=primary,
        primary_mask=primary_mask,
        descriptive=descriptive,
        af_or_afl=af_or_afl,
        irbbb=int(has_code("IRBBB")),
        ilbbb=int(has_code("ILBBB")),
        has_rhythm_label=has_rhythm,
    )


def _coerce_snomed_codes(dx_codes: str | Iterable[str | int]) -> set[str]:
    if isinstance(dx_codes, (bytes, bytearray, Mapping)):
        raise TypeError(
            "dx_codes must be a comma-separated str or iterable of SNOMED codes, "
            f"not {type(dx_codes).__name__}"
        )
    if isinstance(dx_codes, str):
        raw_items: list[str] = dx_codes.split(",")
    else:
        raw_items = []
        for item in dx_codes:
            if _is_bool_scalar(item) or isinstance(item, (bytes, bytearray)):
                raise TypeError(f"Invalid SNOMED-CT item type: {type(item).__name__}")
            raw_items.append(str(item))

    cleaned: set[str] = set()
    for item in raw_items:
        token = item.strip()
        if not token:
            continue
        if not (token.isascii() and token.isdigit()):
            raise ValueError(f"Invalid SNOMED-CT numeric code: {token!r}")
        cleaned.add(token)
    return cleaned


def parse_snomed_labels(
    dx_codes: str | Iterable[str | int],
    *,
    cohort_subset: Literal["chapman_shaoxing", "ningbo", "g12ec"],
) -> ParsedECGLabels:
    """Parse SNOMED-CT Dx codes with Challenge 2021 equivalence and Ningbo AF mask."""
    if cohort_subset not in ("chapman_shaoxing", "ningbo", "g12ec"):
        raise ValueError(
            "cohort_subset must be 'chapman_shaoxing', 'ningbo', or 'g12ec', "
            f"got {cohort_subset!r}"
        )
    codes = _coerce_snomed_codes(dx_codes)

    primary: dict[str, int | None] = {}
    primary_mask: dict[str, bool] = {}
    for cls in PRIMARY_CLASSES:
        if cohort_subset == "ningbo" and cls == "AF":
            # Ningbo coded AF/AFL exclusively as AFL (164890007) with 0 AF labels.
            primary[cls] = None
            primary_mask[cls] = False
        else:
            primary[cls] = int(bool(codes & SNOMED_PRIMARY_MAP[cls]))
            primary_mask[cls] = True

    descriptive: dict[str, int] = {
        cls: int(bool(codes & SNOMED_DESCRIPTIVE_MAP[cls]))
        for cls in DESCRIPTIVE_CLASSES
    }
    raw_af = bool(codes & SNOMED_PRIMARY_MAP["AF"])
    af_or_afl = int(raw_af or bool(descriptive["AFL"]))
    has_rhythm = bool(codes & SNOMED_RHYTHM_CODES)

    return ParsedECGLabels(
        cohort_subset=cohort_subset,
        primary=primary,
        primary_mask=primary_mask,
        descriptive=descriptive,
        af_or_afl=af_or_afl,
        irbbb=int(SNOMED_IRBBB_CODE in codes),
        ilbbb=int(SNOMED_ILBBB_CODE in codes),
        has_rhythm_label=has_rhythm,
    )


def sanitize_age(raw_age: str | float | None) -> tuple[float | None, bool]:
    """Sanitize clinical age, capping 90..120 and PTB-XL sentinel 300 as >=90.

    Returns ``(numeric_age_capped_at_90, is_ge_90_bucket)``. Invalid outliers
    such as 999 return ``(None, False)``.
    """
    if _is_missing_na(raw_age):
        return None, False
    if _is_bool_scalar(raw_age):
        raise TypeError("Age cannot be a boolean")
    if isinstance(raw_age, str):
        stripped = raw_age.strip()
        if not stripped or stripped.casefold() in {"nan", "unknown", "none"}:
            return None, False
        if stripped.replace(" ", "") in _TOP_CODED_AGE_STRINGS:
            return 90.0, True
        try:
            value = float(stripped)
        except ValueError:
            return None, False
    else:
        value = float(raw_age)

    if not math.isfinite(value) or value < 0.0:
        return None, False
    if (
        90.0 <= value <= MAX_PLAUSIBLE_HUMAN_AGE
        or value == PTBXL_TOP_CODED_AGE_SENTINEL
    ):
        return 90.0, True
    if value > MAX_PLAUSIBLE_HUMAN_AGE:
        return None, False
    return value, False


def sanitize_mimic_rr_interval(
    raw_rr_ms: str | float | None,
) -> float | None:
    """Return valid MIMIC-IV-ECG rr_interval in ms or None for sentinels/outliers."""
    if _is_missing_na(raw_rr_ms):
        return None
    if _is_bool_scalar(raw_rr_ms):
        raise TypeError("rr_interval cannot be a boolean")
    if isinstance(raw_rr_ms, str):
        stripped = raw_rr_ms.strip()
        if not stripped or stripped.casefold() in {"nan", "unknown", "none"}:
            return None
        try:
            value = float(stripped)
        except ValueError:
            return None
    else:
        value = float(raw_rr_ms)

    if not math.isfinite(value):
        return None
    if value.is_integer() and int(value) in MIMIC_RR_SENTINELS:
        return None
    if not MIN_PLAUSIBLE_RR_MS <= value <= MAX_PLAUSIBLE_RR_MS:
        return None
    return value


__all__ = [
    "CHAPMAN_SHAOXING_MAX_JS_ID",
    "MAX_PLAUSIBLE_HUMAN_AGE",
    "MAX_PLAUSIBLE_RR_MS",
    "MIMIC_RR_SENTINELS",
    "MIN_PLAUSIBLE_RR_MS",
    "PTBXL_DESCRIPTIVE_SCP_MAP",
    "PTBXL_PRIMARY_SCP_MAP",
    "PTBXL_RHYTHM_SCP_CODES",
    "PTBXL_TOP_CODED_AGE_SENTINEL",
    "SNOMED_DESCRIPTIVE_MAP",
    "SNOMED_ILBBB_CODE",
    "SNOMED_IRBBB_CODE",
    "SNOMED_PRIMARY_MAP",
    "SNOMED_RHYTHM_CODES",
    "CohortSubset",
    "ParsedECGLabels",
    "classify_ecg_arrhythmia_subset",
    "parse_ptbxl_labels",
    "parse_snomed_labels",
    "sanitize_age",
    "sanitize_mimic_rr_interval",
]

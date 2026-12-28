"""Unit and negative tests for cross-site label harmonization and clinical QA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecg_shift.cohort import (
    CHAPMAN_SHAOXING_MAX_JS_ID,
    SNOMED_PRIMARY_MAP,
    classify_ecg_arrhythmia_subset,
    parse_ptbxl_labels,
    parse_snomed_labels,
    sanitize_age,
    sanitize_mimic_rr_interval,
)
from ecg_shift.constants import PRIMARY_CLASSES


def test_parse_ptbxl_rhythm_zero_likelihood_and_diagnostic_threshold() -> None:
    """Rhythm SCP codes with likelihood 0.0 must stay positive even with diag >= 50."""
    # Real PTB-XL pattern: rhythm codes carry 0.0 while diagnostic codes carry 15..100.
    raw = "{'SR': 0.0, 'AFIB': 0.0, 'SBRAD': 0.0, '1AVB': 35.0, 'CRBBB': 100.0, 'IRBBB': 80.0}"
    parsed = parse_ptbxl_labels(raw, min_diagnostic_likelihood=50.0)

    assert parsed.cohort_subset == "ptbxl"
    assert all(parsed.primary_mask[c] is True for c in PRIMARY_CLASSES)
    assert parsed.primary["AF"] == 1
    assert parsed.primary["SB"] == 1
    assert parsed.primary["STach"] == 0
    assert parsed.primary["1AVB"] == 0  # filtered because 35.0 < 50.0
    assert parsed.primary["LBBB"] == 0
    assert parsed.primary["RBBB"] == 1
    assert parsed.descriptive == {"NSR": 1, "AFL": 0}
    assert parsed.af_or_afl == 1
    assert parsed.irbbb == 1
    assert parsed.ilbbb == 0
    assert parsed.has_rhythm_label is True

    # With default min_diagnostic_likelihood=0.0, 1AVB at 35.0 is included.
    parsed_all = parse_ptbxl_labels(raw, min_diagnostic_likelihood=0.0)
    assert parsed_all.primary["1AVB"] == 1

    # Record without any rhythm statement (3.53% of PTB-XL).
    no_rhythm = parse_ptbxl_labels({"CLBBB": 100.0, "ILBBB": 50.0})
    assert no_rhythm.has_rhythm_label is False
    assert no_rhythm.primary["LBBB"] == 1
    assert no_rhythm.ilbbb == 1


def test_parse_ptbxl_labels_rejects_malformed_inputs() -> None:
    """Reject malformed literals, invalid likelihoods, numpy bools, and collisions."""
    with pytest.raises(ValueError, match="Malformed"):
        parse_ptbxl_labels("{'SR': ")
    with pytest.raises(TypeError, match="dict"):
        parse_ptbxl_labels("['SR']")
    with pytest.raises(TypeError, match="numeric"):
        parse_ptbxl_labels({"SR": True})
    with pytest.raises(TypeError, match="numeric"):
        parse_ptbxl_labels({"SR": np.bool_(True)})
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        parse_ptbxl_labels({"AFIB": -10.0})
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        parse_ptbxl_labels({"AFIB": 150.0})
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        parse_ptbxl_labels({"AFIB": float("nan")})
    with pytest.raises(ValueError, match="Empty SCP"):
        parse_ptbxl_labels({"  ": 100.0})
    with pytest.raises(ValueError, match="Duplicate SCP"):
        parse_ptbxl_labels({"SR": 0.0, " SR ": 0.0})
    with pytest.raises(ValueError, match="min_diagnostic_likelihood"):
        parse_ptbxl_labels({"SR": 0.0}, min_diagnostic_likelihood=-1.0)
    with pytest.raises(ValueError, match="min_diagnostic_likelihood"):
        parse_ptbxl_labels({"SR": 0.0}, min_diagnostic_likelihood=101.0)
    with pytest.raises(TypeError, match="min_diagnostic_likelihood"):
        parse_ptbxl_labels({"SR": 0.0}, min_diagnostic_likelihood=True)

    # Numpy numeric scalars are valid inputs from pandas DataFrames.
    np_parsed = parse_ptbxl_labels({"CRBBB": np.float32(100.0), "SR": np.int64(0)})
    assert np_parsed.primary["RBBB"] == 1
    assert np_parsed.descriptive["NSR"] == 1


def test_classify_ecg_arrhythmia_subset_boundaries() -> None:
    """Verify exact JS00001..JS10646 vs JS10647..JS45551 boundary classification."""
    assert CHAPMAN_SHAOXING_MAX_JS_ID == 10646
    assert classify_ecg_arrhythmia_subset("JS00001") == "chapman_shaoxing"
    assert (
        classify_ecg_arrhythmia_subset("WFDBRecords/10/106/JS10646.hea")
        == "chapman_shaoxing"
    )
    assert classify_ecg_arrhythmia_subset("JS10647") == "ningbo"
    assert classify_ecg_arrhythmia_subset("WFDBRecords/46/461/JS45551") == "ningbo"

    with pytest.raises(ValueError, match="JS<digits>"):
        classify_ecg_arrhythmia_subset("E00001")
    with pytest.raises(ValueError, match="Invalid JS"):
        classify_ecg_arrhythmia_subset("JS00000")


def test_parse_snomed_ningbo_masks_af_and_preserves_sensitivity() -> None:
    """Ningbo AF must be masked (None / False), never silently coded as 0 negative."""
    # Typical Ningbo record: AFL (164890007) + CRBBB (713427006) + CLBBB (733534002).
    parsed = parse_snomed_labels(
        "164890007,713427006,733534002,270492004",
        cohort_subset="ningbo",
    )
    assert parsed.cohort_subset == "ningbo"
    assert parsed.primary["AF"] is None
    assert parsed.primary_mask["AF"] is False
    assert parsed.primary["RBBB"] == 1
    assert parsed.primary["LBBB"] == 1
    assert parsed.primary["1AVB"] == 1
    assert parsed.primary["SB"] == 0
    assert parsed.primary["STach"] == 0
    assert all(parsed.primary_mask[c] is True for c in PRIMARY_CLASSES if c != "AF")
    assert parsed.descriptive == {"NSR": 0, "AFL": 1}
    assert parsed.af_or_afl == 1
    assert parsed.has_rhythm_label is True


def test_parse_snomed_chapman_and_g12ec_equivalence_and_incomplete_blocks() -> None:
    """Verify Chapman-Shaoxing AF, G12EC incomplete blocks, and missing rhythm flag."""
    chap = parse_snomed_labels(
        "164889003,59118001,164934002", cohort_subset="chapman_shaoxing"
    )
    assert chap.primary["AF"] == 1
    assert chap.primary_mask["AF"] is True
    assert chap.primary["RBBB"] == 1
    assert chap.irbbb == 0
    assert chap.af_or_afl == 1
    assert chap.has_rhythm_label is True

    # G12EC record with IRBBB + ILBBB only and no rhythm label (48.9% of G12EC).
    g12 = parse_snomed_labels(["713426002", "251120003"], cohort_subset="g12ec")
    assert g12.primary["RBBB"] == 0  # IRBBB does not trigger primary RBBB
    assert g12.primary["LBBB"] == 0  # ILBBB does not trigger primary LBBB
    assert g12.irbbb == 1
    assert g12.ilbbb == 1
    assert g12.has_rhythm_label is False

    with pytest.raises(ValueError, match="SNOMED-CT"):
        parse_snomed_labels("164889003,AFIB", cohort_subset="g12ec")
    with pytest.raises(ValueError, match="SNOMED-CT"):
        parse_snomed_labels(["\u0661\u0662\u0663"], cohort_subset="g12ec")
    with pytest.raises(TypeError, match="dx_codes"):
        parse_snomed_labels(b"164889003", cohort_subset="g12ec")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dx_codes"):
        parse_snomed_labels({"164889003": 0}, cohort_subset="g12ec")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cohort_subset"):
        parse_snomed_labels("164889003", cohort_subset="ptbxl")  # type: ignore[arg-type]

    # Parsed labels and module constants must be immutable against in-place writes.
    with pytest.raises(TypeError):
        g12.primary["AF"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        g12.primary_mask["AF"] = False  # type: ignore[index]
    with pytest.raises(TypeError):
        SNOMED_PRIMARY_MAP["AF"] = frozenset()  # type: ignore[index]


def test_sanitize_age_and_mimic_rr_sentinels() -> None:
    """Handle PTB-XL age 300 top-coding, outliers, pd.NA, np.bool_, and RR sentinels."""
    assert sanitize_age(64) == (64.0, False)
    assert sanitize_age("89") == (89.0, False)
    assert sanitize_age(90) == (90.0, True)
    assert sanitize_age(120) == (90.0, True)
    assert sanitize_age(300) == (90.0, True)
    assert sanitize_age("300") == (90.0, True)
    assert sanitize_age(">89") == (90.0, True)
    assert sanitize_age("90+") == (90.0, True)
    assert sanitize_age(999) == (None, False)
    assert sanitize_age(150) == (None, False)
    assert sanitize_age("NaN") == (None, False)
    assert sanitize_age(pd.NA) == (None, False)
    assert sanitize_age(None) == (None, False)
    assert sanitize_age(-1) == (None, False)
    with pytest.raises(TypeError, match="boolean"):
        sanitize_age(True)
    with pytest.raises(TypeError, match="boolean"):
        sanitize_age(np.bool_(True))

    assert sanitize_mimic_rr_interval(659) == 659.0
    assert sanitize_mimic_rr_interval("1020") == 1020.0
    for sentinel in (29999, 32767, 65535, "29999"):
        assert sanitize_mimic_rr_interval(sentinel) is None
    for outlier in (0, 100, 4500, float("nan"), "Unknown", pd.NA, None):
        assert sanitize_mimic_rr_interval(outlier) is None
    with pytest.raises(TypeError, match="boolean"):
        sanitize_mimic_rr_interval(False)
    with pytest.raises(TypeError, match="boolean"):
        sanitize_mimic_rr_interval(np.bool_(False))

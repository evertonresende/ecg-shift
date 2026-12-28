"""Unit and negative tests for cohort manifest builders, MIMIC selection, and Table 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ecg_shift.cohort import (
    MANIFEST_COLUMNS,
    build_ptbxl_manifest,
    build_snomed_manifest_from_headers,
    build_table1_by_site,
    normalize_sex,
    parse_wfdb_hea_manifest_row,
    select_mimic_5000_subjects,
)


def test_normalize_sex() -> None:
    """Normalize integer and text sex codings across all ECG sites."""
    assert normalize_sex(0) == "Male"
    assert normalize_sex(1) == "Female"
    assert normalize_sex("Male") == "Male"
    assert normalize_sex("female") == "Female"
    assert normalize_sex("M") == "Male"
    assert normalize_sex("F") == "Female"
    assert normalize_sex(None) == "Unknown"
    assert normalize_sex(float("nan")) == "Unknown"
    assert normalize_sex(pd.NA) == "Unknown"
    assert normalize_sex("Other") == "Unknown"


def test_build_ptbxl_manifest_and_errors(tmp_path: Path) -> None:
    """Build PTB-XL manifest with rhythm zero-likelihood and age 300 top-coding."""
    csv_path = tmp_path / "ptbxl_database.csv"
    df_in = pd.DataFrame(
        [
            {
                "ecg_id": 1,
                "patient_id": 100.0,
                "age": 300.0,
                "sex": 0,
                "scp_codes": "{'AFIB': 0.0, 'CRBBB': 100.0, 'IRBBB': 50.0}",
                "strat_fold": 1,
                "filename_hr": "records500/00000/00001_hr",
            },
            {
                "ecg_id": 2,
                "patient_id": 101.0,
                "age": 62.0,
                "sex": 1,
                "scp_codes": "{'SR': 0.0, 'SBRAD': 0.0}",
                "strat_fold": 9,
                "filename_hr": "records500/00000/00002_hr",
            },
            {
                "ecg_id": 3,
                "patient_id": 102.0,
                "age": 48.0,
                "sex": 0,
                "scp_codes": "{'1AVB': 100.0, 'CLBBB': 100.0}",
                "strat_fold": 10,
                "filename_hr": "records500/00000/00003_hr",
            },
        ]
    )
    df_in.to_csv(csv_path, index=False)

    manifest = build_ptbxl_manifest(csv_path)
    assert list(manifest.columns[:-1]) == list(MANIFEST_COLUMNS)
    assert list(manifest["split"]) == ["train", "val", "test"]
    assert list(manifest["age_years"]) == [90.0, 62.0, 48.0]
    assert list(manifest["age_ge_90"]) == [1, 0, 0]
    assert list(manifest["sex"]) == ["Male", "Female", "Male"]
    assert list(manifest["AF"]) == [1, 0, 0]
    assert list(manifest["SB"]) == [0, 1, 0]
    assert list(manifest["RBBB"]) == [1, 0, 0]
    assert list(manifest["LBBB"]) == [0, 0, 1]
    assert list(manifest["has_rhythm_label"]) == [1, 1, 0]

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"ecg_id": 1}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        build_ptbxl_manifest(bad_csv)
    with pytest.raises(FileNotFoundError):
        build_ptbxl_manifest(tmp_path / "missing.csv")


def test_parse_wfdb_hea_manifest_chapman_ningbo_g12ec() -> None:
    """Verify auto-split Chapman vs Ningbo AF mask and G12EC locked test parsing."""
    chap_hea = (
        "JS00001 12 500 5000\n"
        "JS00001.mat 16+24 1000/mV 16 0 0 0 0 I\n"
        "#Age: 85\n"
        "#Sex: Male\n"
        "#Dx: 164889003,59118001"
    )
    ningbo_hea = (
        "JS11400 12 500 5000\n"
        "JS11400.mat 16+24 1000/mV 16 0 0 0 0 I\n"
        "#Age: 72\n"
        "#Sex: Female\n"
        "#Dx: 164890007,713427006"
    )
    g12_hea = (
        "E00001 12 500 5000\n"
        "E00001.mat 16x1+24 1000.0(0)/mV 16 0 0 0 0 I\n"
        "# Age: NaN\n"
        "# Sex: Female\n"
        "# Dx: 713426002"
    )

    df = build_snomed_manifest_from_headers(
        [
            ("WFDBRecords/01/010/JS00001", chap_hea),
            ("WFDBRecords/12/120/JS11400", ningbo_hea),
        ]
    )
    assert list(df["cohort_subset"]) == ["chapman_shaoxing", "ningbo"]
    assert list(df["split"]) == ["dev", "diagnostic"]
    assert df.loc[0, "AF"] == 1 and df.loc[0, "mask_AF"] == 1
    assert pd.isna(df.loc[1, "AF"]) and df.loc[1, "mask_AF"] == 0
    assert df.loc[1, "AFL"] == 1 and df.loc[1, "af_or_afl"] == 1
    assert df.loc[1, "RBBB"] == 1

    g12_row = parse_wfdb_hea_manifest_row(
        g12_hea, rel_path="g1/E00001", cohort_subset="g12ec"
    )
    assert g12_row["split"] == "locked_test"
    assert g12_row["age_years"] is None
    assert g12_row["irbbb"] == 1
    assert g12_row["RBBB"] == 0
    assert g12_row["has_rhythm_label"] == 0

    # Placeholder #Dx: Unknown and lowercase comment keys must parse cleanly.
    unknown_dx_hea = (
        "E00002/1 12 500 5000\n"
        "E00002.mat 16x1+24 1000.0(0)/mV 16 0 0 0 0 I\n"
        "# age: 54\n"
        "# sex: Male\n"
        "# dx: Unknown"
    )
    u_row = parse_wfdb_hea_manifest_row(
        unknown_dx_hea, rel_path="g1/E00002", cohort_subset="g12ec"
    )
    assert u_row["record_id"] == "E00002"
    assert u_row["AF"] == 0 and u_row["has_rhythm_label"] == 0

    with pytest.raises(ValueError, match="Duplicate record_id"):
        build_snomed_manifest_from_headers(
            [("a/JS00001", chap_hea), ("b/JS00001", chap_hea)]
        )

    with pytest.raises(ValueError, match="Empty WFDB header"):
        parse_wfdb_hea_manifest_row("# only comments", rel_path="bad")

    # Real upstream PhysioNet ecg-arrhythmia 1.0.0 corrupt headers (JS01052, JS23074).
    corrupt_js01052 = (
        "JS01052 12 500 500000/mV 16 0 15 31255 0 I\n"
        "JS01052.mat 16+24 1000/mV 16 0 0 -4430 0 II\n"
    )
    corrupt_js23074 = (
        "S23074 12 500 5000 JS23074.mat 16+24 1000/mV 16 0 54 12431 0 I\n"
        "JS23074.mat 16+24 1000/mV 16 0 -24 -23878 0 II\n"
    )
    with pytest.raises(ValueError):
        build_snomed_manifest_from_headers(
            [("WFDBRecords/01/019/JS01052", corrupt_js01052)]
        )
    corrupt_log: list[dict[str, str]] = []
    cleaned = build_snomed_manifest_from_headers(
        [
            ("WFDBRecords/01/010/JS00001", chap_hea),
            ("WFDBRecords/01/019/JS01052", corrupt_js01052),
            ("WFDBRecords/23/236/JS23074", corrupt_js23074),
        ],
        corrupt_out=corrupt_log,
    )
    assert len(cleaned) == 1
    assert cleaned.loc[0, "record_id"] == "JS00001"
    assert [c["rel_path"] for c in corrupt_log] == [
        "WFDBRecords/01/019/JS01052",
        "WFDBRecords/23/236/JS23074",
    ]


def test_select_mimic_5000_subjects_deterministic_unique() -> None:
    """Select exactly N unique subjects picking earliest study per subject."""
    rows = []
    for subj in range(1000, 1020):
        rows.append(
            {
                "subject_id": subj,
                "study_id": subj * 10 + 2,
                "ecg_time": "2180-05-02 10:00:00",
                "path": f"files/p1000/p{subj}/s{subj * 10 + 2}/{subj * 10 + 2}",
            }
        )
        rows.append(
            {
                "subject_id": subj,
                "study_id": subj * 10 + 1,
                "ecg_time": "2180-05-01 08:00:00",
                "path": f"files/p1000/p{subj}/s{subj * 10 + 1}/{subj * 10 + 1}",
            }
        )
    rl_df = pd.DataFrame(rows)

    sel1 = select_mimic_5000_subjects(rl_df, n_subjects=10, seed=42)
    sel2 = select_mimic_5000_subjects(rl_df, n_subjects=10, seed=42)
    assert len(sel1) == 10
    assert sel1["subject_id"].nunique() == 10
    assert sel1["study_id"].tolist() == sel2["study_id"].tolist()
    # Earliest study (ending in 1) must be selected for every chosen subject.
    assert all(int(sid) % 10 == 1 for sid in sel1["study_id"])

    with pytest.raises(ValueError, match="only 20 are available"):
        select_mimic_5000_subjects(rl_df, n_subjects=25)


def test_build_table1_by_site_produces_smd_without_pval(tmp_path: Path) -> None:
    """Generate Table 1 with SMD columns, no p-values, and Ningbo masked AF preserved."""
    csv_path = tmp_path / "ptbxl.csv"
    pd.DataFrame(
        [
            {
                "ecg_id": i,
                "patient_id": 100 + i,
                "age": 55 + i * 5,
                "sex": i % 2,
                "scp_codes": "{'AFIB': 0.0}" if i % 2 == 0 else "{'SR': 0.0}",
                "strat_fold": 1,
                "filename_hr": f"records500/00000/{i:05d}_hr",
            }
            for i in range(1, 7)
        ]
    ).to_csv(csv_path, index=False)
    ptb = build_ptbxl_manifest(csv_path).drop(columns=["strat_fold"])

    ningbo_items = [
        (
            f"WFDBRecords/12/120/JS{11000 + i}",
            (
                f"JS{11000 + i} 12 500 5000\n"
                f"JS{11000 + i}.mat 16+24 1000/mV 16 0 0 0 0 I\n"
                f"#Age: {60 + i * 3}\n"
                f"#Sex: {'Male' if i % 2 == 0 else 'Female'}\n"
                f"#Dx: {'164890007' if i % 2 == 0 else '426177001'}"
            ),
        )
        for i in range(6)
    ]
    ningbo = build_snomed_manifest_from_headers(ningbo_items)
    combined = pd.concat([ptb, ningbo], ignore_index=True)

    t1_df, t1_md = build_table1_by_site(combined, site_order=["PTB-XL", "Ningbo"])
    assert not t1_df.empty
    assert "SMD" in t1_md
    assert "P-Value" not in t1_md
    assert "PTB-XL" in t1_md and "Ningbo" in t1_md
    col_names = [str(c[1]) for c in t1_df.columns]
    assert col_names.index("PTB-XL") < col_names.index("Ningbo")

    # Critical regression: Ningbo masked AF must render as "Masked", never "0 (0.0)".
    top_col = t1_df.columns.levels[0][0]
    af_rows = [idx for idx in t1_df.index if str(idx[0]).startswith("AF,")]
    assert len(af_rows) == 1
    assert t1_df.loc[af_rows[0], (top_col, "Ningbo")] == "Masked"
    assert t1_df.loc[af_rows[0], (top_col, "PTB-XL")] != "Masked"

    # All-zero binary rows (e.g. LBBB) must still report level "1" as "0 (0.0)", not "0" as 100%.
    lbbb_rows = [idx for idx in t1_df.index if str(idx[0]).startswith("LBBB,")]
    assert len(lbbb_rows) == 1
    assert str(lbbb_rows[0][1]) == "1"
    assert t1_df.loc[lbbb_rows[0], (top_col, "PTB-XL")] == "0 (0.0)"

    # Non-binary values or unlisted sites must fail explicitly.
    bad_bin = combined.copy()
    bad_bin.loc[0, "SB"] = 2
    with pytest.raises(ValueError, match="non-binary"):
        build_table1_by_site(bad_bin, site_order=["PTB-XL", "Ningbo"])
    with pytest.raises(ValueError, match="not listed in site_order"):
        build_table1_by_site(combined, site_order=["PTB-XL"])

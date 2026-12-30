"""Canonical cohort manifest builders, deterministic MIMIC subsetting, and Table 1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from tableone import TableOne

from ecg_shift.cohort.labels import (
    CohortSubset,
    classify_ecg_arrhythmia_subset,
    parse_ptbxl_labels,
    parse_snomed_labels,
    sanitize_age,
)
from ecg_shift.constants import DESCRIPTIVE_CLASSES, PRIMARY_CLASSES

MANIFEST_COLUMNS: tuple[str, ...] = (
    "record_id",
    "site",
    "cohort_subset",
    "patient_id",
    "split",
    "rel_path",
    "fs",
    "n_samples",
    "age_years",
    "age_ge_90",
    "sex",
    *PRIMARY_CLASSES,
    *(f"mask_{cls}" for cls in PRIMARY_CLASSES),
    *DESCRIPTIVE_CLASSES,
    "af_or_afl",
    "irbbb",
    "ilbbb",
    "has_rhythm_label",
)

SITE_DISPLAY_NAMES: dict[CohortSubset, str] = {
    "ptbxl": "PTB-XL",
    "chapman_shaoxing": "Chapman-Shaoxing",
    "ningbo": "Ningbo",
    "g12ec": "G12EC",
}

_DX_PLACEHOLDERS: frozenset[str] = frozenset({"", "unknown", "nan", "none"})


def normalize_sex(raw_sex: object) -> str:
    """Normalize sex encodings across PTB-XL (0/1), SNOMED headers, and MIMIC."""
    if raw_sex is None:
        return "Unknown"
    if isinstance(raw_sex, float) and math.isnan(raw_sex):
        return "Unknown"
    if type(raw_sex).__name__ == "NAType":
        return "Unknown"

    if isinstance(raw_sex, (int, np.integer)) and not isinstance(
        raw_sex, (bool, np.bool_)
    ):
        # PTB-XL metadata encodes sex as 0 = Male, 1 = Female.
        if int(raw_sex) == 0:
            return "Male"
        if int(raw_sex) == 1:
            return "Female"
        return "Unknown"

    text = str(raw_sex).strip().casefold()
    if text in {"m", "male", "0", "0.0"}:
        return "Male"
    if text in {"f", "female", "1", "1.0"}:
        return "Female"
    return "Unknown"


def _ptbxl_fold_to_split(strat_fold: int) -> str:
    if 1 <= strat_fold <= 8:
        return "train"
    if strat_fold == 9:
        return "val"
    if strat_fold == 10:
        return "test"
    raise ValueError(f"Unexpected PTB-XL strat_fold: {strat_fold}")


def build_ptbxl_manifest(
    ptbxl_csv_path: str | Path,
    *,
    min_diagnostic_likelihood: float = 0.0,
) -> pd.DataFrame:
    """Build the canonical manifest for all 21,799 PTB-XL 500 Hz records."""
    csv_file = Path(ptbxl_csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"PTB-XL database CSV not found: {csv_file}")

    df = pd.read_csv(csv_file)
    required = {
        "ecg_id",
        "patient_id",
        "age",
        "sex",
        "scp_codes",
        "strat_fold",
        "filename_hr",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"PTB-XL CSV missing required columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        parsed = parse_ptbxl_labels(
            row.scp_codes,
            min_diagnostic_likelihood=min_diagnostic_likelihood,
        )
        age_years, age_ge_90 = sanitize_age(row.age)
        fold = int(row.strat_fold)
        entry: dict[str, object] = {
            "record_id": f"ptbxl_{int(row.ecg_id):05d}",
            "site": SITE_DISPLAY_NAMES["ptbxl"],
            "cohort_subset": "ptbxl",
            "patient_id": f"ptbxl_p{int(float(row.patient_id))}",
            "split": _ptbxl_fold_to_split(fold),
            "rel_path": str(row.filename_hr).strip(),
            "fs": 500.0,
            "n_samples": 5000,
            "age_years": age_years,
            "age_ge_90": int(age_ge_90),
            "sex": normalize_sex(row.sex),
        }
        for cls in PRIMARY_CLASSES:
            entry[cls] = parsed.primary[cls]
            entry[f"mask_{cls}"] = int(parsed.primary_mask[cls])
        for cls in DESCRIPTIVE_CLASSES:
            entry[cls] = parsed.descriptive[cls]
        entry["af_or_afl"] = parsed.af_or_afl
        entry["irbbb"] = parsed.irbbb
        entry["ilbbb"] = parsed.ilbbb
        entry["has_rhythm_label"] = int(parsed.has_rhythm_label)
        rows.append(entry)

    out = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    out["strat_fold"] = df["strat_fold"].astype(int).to_numpy()
    return out


def parse_wfdb_hea_manifest_row(
    hea_text: str,
    *,
    rel_path: str,
    cohort_subset: Literal["chapman_shaoxing", "ningbo", "g12ec"] | None = None,
) -> dict[str, object]:
    """Parse one WFDB .hea header into a canonical manifest row."""
    lines = [ln.strip() for ln in hea_text.splitlines() if ln.strip()]
    comments = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    data_lines = [ln for ln in lines if not ln.startswith("#")]
    if not data_lines:
        raise ValueError(f"Empty WFDB header for {rel_path!r}")

    first_parts = data_lines[0].split()
    if len(first_parts) < 4:
        raise ValueError(
            f"Malformed WFDB record line in {rel_path!r}: {data_lines[0]!r}"
        )
    rec_name = first_parts[0].split("/")[0]
    fs = float(first_parts[2].split("/")[0])
    n_samples = int(first_parts[3])

    resolved_subset = cohort_subset
    if resolved_subset is None:
        resolved_subset = classify_ecg_arrhythmia_subset(rec_name)
    elif resolved_subset not in ("chapman_shaoxing", "ningbo", "g12ec"):
        raise ValueError(
            f"Unsupported cohort_subset {resolved_subset!r}; expected one of "
            "('chapman_shaoxing', 'ningbo', 'g12ec')"
        )

    meta: dict[str, str] = {}
    for comment in comments:
        if ":" in comment:
            key, value = comment.split(":", 1)
            meta[key.strip().casefold()] = value.strip()

    dx_raw = meta.get("dx", "")
    if dx_raw.strip().casefold() in _DX_PLACEHOLDERS:
        dx_raw = ""
    parsed = parse_snomed_labels(dx_raw, cohort_subset=resolved_subset)
    age_years, age_ge_90 = sanitize_age(meta.get("age"))

    split_by_subset = {
        "chapman_shaoxing": "dev",
        "ningbo": "diagnostic",
        "g12ec": "locked_test",
    }
    entry: dict[str, object] = {
        "record_id": rec_name,
        "site": SITE_DISPLAY_NAMES[resolved_subset],
        "cohort_subset": resolved_subset,
        "patient_id": rec_name,
        "split": split_by_subset[resolved_subset],
        "rel_path": rel_path.strip(),
        "fs": fs,
        "n_samples": n_samples,
        "age_years": age_years,
        "age_ge_90": int(age_ge_90),
        "sex": normalize_sex(meta.get("sex")),
    }
    for cls in PRIMARY_CLASSES:
        entry[cls] = parsed.primary[cls]
        entry[f"mask_{cls}"] = int(parsed.primary_mask[cls])
    for cls in DESCRIPTIVE_CLASSES:
        entry[cls] = parsed.descriptive[cls]
    entry["af_or_afl"] = parsed.af_or_afl
    entry["irbbb"] = parsed.irbbb
    entry["ilbbb"] = parsed.ilbbb
    entry["has_rhythm_label"] = int(parsed.has_rhythm_label)
    return entry


def build_snomed_manifest_from_headers(
    header_items: Sequence[tuple[str, str]],
    *,
    cohort_subset: Literal["chapman_shaoxing", "ningbo", "g12ec"] | None = None,
    corrupt_out: list[dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Build a canonical manifest DataFrame from (rel_path, hea_text) pairs.

    By default, malformed WFDB headers raise ``ValueError``. When a list is
    passed via ``corrupt_out``, malformed headers are appended there with their
    ``rel_path`` and exact error message so callers can audit and report every
    excluded upstream file explicitly.
    """
    if not header_items:
        raise ValueError("header_items must be non-empty")
    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for rel_path, hea_text in header_items:
        try:
            row = parse_wfdb_hea_manifest_row(
                hea_text,
                rel_path=rel_path,
                cohort_subset=cohort_subset,
            )
        except ValueError as exc:
            if corrupt_out is None:
                raise
            corrupt_out.append(
                {
                    "rel_path": rel_path,
                    "cohort_hint": cohort_subset or "ecg_arrhythmia",
                    "error": str(exc),
                }
            )
            continue
        rec_id = str(row["record_id"])
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id in headers: {rec_id!r}")
        seen_ids.add(rec_id)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


def select_mimic_5000_subjects(
    record_list_df: pd.DataFrame,
    *,
    n_subjects: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically select 1 ECG record per unique subject_id from MIMIC-IV-ECG.

    Sorts by (subject_id, ecg_time, study_id) to pick each subject's earliest
    study, then samples ``n_subjects`` unique subjects without replacement using
    a fixed Generator seed. Strictly for Track B storage and diagnostics (never
    model training).
    """
    required = {"subject_id", "study_id", "ecg_time", "path"}
    missing = required - set(record_list_df.columns)
    if missing:
        raise ValueError(
            f"MIMIC record_list missing required columns: {sorted(missing)}"
        )
    if n_subjects < 1:
        raise ValueError(f"n_subjects must be >= 1, got {n_subjects}")

    sorted_df = record_list_df.sort_values(
        by=["subject_id", "ecg_time", "study_id"],
        kind="mergesort",
    )
    first_per_subject = sorted_df.drop_duplicates(
        subset=["subject_id"], keep="first"
    ).reset_index(drop=True)

    available = len(first_per_subject)
    if available < n_subjects:
        raise ValueError(
            f"Requested {n_subjects} unique MIMIC subjects, but only "
            f"{available} are available"
        )

    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(available, size=n_subjects, replace=False))
    selected = first_per_subject.iloc[chosen_idx].reset_index(drop=True).copy()
    selected["record_id"] = selected["study_id"].map(lambda sid: f"mimic_s{int(sid)}")
    selected["site"] = "MIMIC-IV-ECG"
    selected["cohort_subset"] = "mimic_iv_ecg"
    selected["split"] = "storage_diag"
    return selected


def _validate_binary_column(series: pd.Series, col_name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    non_null = numeric.dropna()
    invalid = non_null[~non_null.isin([0, 1])]
    if not invalid.empty:
        bad_vals = sorted(set(invalid.tolist()))
        raise ValueError(
            f"Binary column {col_name!r} contains non-binary values: {bad_vals}"
        )
    return numeric.map(
        lambda v: (
            "1" if pd.notna(v) and int(v) == 1 else ("0" if pd.notna(v) else np.nan)
        )
    )


def build_table1_by_site(
    combined_manifest: pd.DataFrame,
    *,
    site_order: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Generate a Table 1 cohort summary grouped by site (smd=True, pval=False).

    Preserves masked site-level labels (such as AF on Ningbo) explicitly as
    ``Masked`` rather than rendering ``0 (0.0)``, and excludes binary columns
    that have zero positive observations globally from misleading ``limit=1``
    level flipping.
    """
    required = {
        "site",
        "age_years",
        "age_ge_90",
        "sex",
        *PRIMARY_CLASSES,
        *DESCRIPTIVE_CLASSES,
        "irbbb",
        "ilbbb",
        "has_rhythm_label",
    }
    missing = required - set(combined_manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns for Table 1: {sorted(missing)}")

    work = combined_manifest.copy()
    work["site"] = work["site"].astype(str)
    present_sites = sorted(work["site"].dropna().unique().tolist())
    if site_order is not None:
        unexpected = sorted(set(present_sites) - set(site_order))
        if unexpected:
            raise ValueError(
                f"Manifest contains sites not listed in site_order: {unexpected}"
            )
        ordered_sites = [s for s in site_order if s in set(present_sites)]
    else:
        ordered_sites = present_sites

    binary_cols = [
        "age_ge_90",
        *PRIMARY_CLASSES,
        *DESCRIPTIVE_CLASSES,
        "irbbb",
        "ilbbb",
        "has_rhythm_label",
    ]

    # Track (col, site) pairs where 100% of records in that site are null/masked.
    masked_cells: set[tuple[str, str]] = set()
    active_binary_cols: list[str] = []
    for col in binary_cols:
        formatted = _validate_binary_column(work[col], col)
        work[col] = formatted
        if formatted.notna().any():
            active_binary_cols.append(col)
        for site_name in ordered_sites:
            site_vals = formatted[work["site"] == site_name]
            if len(site_vals) > 0 and site_vals.isna().all():
                masked_cells.add((col, site_name))

    columns = ["age_years", "sex", *active_binary_cols]
    categorical = ["sex", *active_binary_cols]

    # Only request order/limit for levels that exist in the data so tableone
    # never flips an all-zero binary column to display the "0" level.
    order: dict[str, list[str]] = {}
    limit: dict[str, int] = {}
    present_sex = [
        lvl for lvl in ("Male", "Female", "Unknown") if lvl in set(work["sex"].dropna())
    ]
    if present_sex:
        order["sex"] = present_sex

    all_zero_binary: list[str] = []
    for col in active_binary_cols:
        levels = set(work[col].dropna())
        if "1" in levels:
            order[col] = ["1", "0"] if "0" in levels else ["1"]
            limit[col] = 1
        else:
            all_zero_binary.append(col)
            order[col] = ["0"]
            limit[col] = 1

    t1 = TableOne(
        work,
        columns=columns,
        categorical=categorical,
        groupby="site",
        nonnormal=["age_years"],
        order=order,
        limit=limit,
        include_null=False,
        smd=True,
        pval=False,
        overall=False,
    )
    table_df = t1.tableone.copy()

    # Replace masked site cells (e.g. Ningbo AF) explicitly with "Masked".
    top_col = table_df.columns.levels[0][0]
    for col_name, site_name in masked_cells:
        if (top_col, site_name) not in table_df.columns:
            continue
        for row_idx in table_df.index:
            var_label = str(row_idx[0])
            if var_label.startswith(f"{col_name},"):
                table_df.loc[row_idx, (top_col, site_name)] = "Masked"

    # Relabel any all-zero binary columns so they clearly report level "1" as 0 (0.0).
    for col_name in all_zero_binary:
        for row_idx in list(table_df.index):
            var_label, level_label = str(row_idx[0]), str(row_idx[1])
            if var_label.startswith(f"{col_name},") and level_label == "0":
                for site_name in ordered_sites:
                    if (col_name, site_name) not in masked_cells and (
                        top_col,
                        site_name,
                    ) in table_df.columns:
                        table_df.loc[row_idx, (top_col, site_name)] = "0 (0.0)"
                new_index = [
                    (row_idx[0], "1") if idx == row_idx else idx
                    for idx in table_df.index
                ]
                table_df.index = pd.MultiIndex.from_tuples(
                    new_index, names=table_df.index.names
                )

    # Order non-SMD columns as Missing + requested site_order, then sorted SMDs.
    # Avoids passing pd.Categorical groupby to TableOne (crashes pandas 2.2 join).
    existing_cols = list(table_df.columns)
    missing_cols = [c for c in existing_cols if str(c[1]) == "Missing"]
    site_cols = [(top_col, s) for s in ordered_sites if (top_col, s) in existing_cols]
    smd_cols = sorted(
        [c for c in existing_cols if str(c[1]).startswith("SMD")],
        key=lambda c: str(c[1]),
    )
    known = set(missing_cols) | set(site_cols) | set(smd_cols)
    other_cols = [c for c in existing_cols if c not in known]
    table_df = table_df[missing_cols + site_cols + other_cols + smd_cols]

    # Render clean GitHub markdown directly from the post-processed DataFrame.
    flat = table_df.copy()
    flat.columns = [str(c[1]) for c in flat.columns]
    flat = flat.reset_index()
    flat.columns = ["Variable", "Level", *list(flat.columns[2:])]
    md_text = str(flat.to_markdown(index=False))
    return table_df, md_text


__all__ = [
    "MANIFEST_COLUMNS",
    "SITE_DISPLAY_NAMES",
    "build_ptbxl_manifest",
    "build_snomed_manifest_from_headers",
    "build_table1_by_site",
    "normalize_sex",
    "parse_wfdb_hea_manifest_row",
    "select_mimic_5000_subjects",
]

#!/usr/bin/env python3
"""Phase 1 end-to-end execution script for Google Colab NVMe staging.

Runs on local /content/ NVMe (never loose files on Google Drive FUSE):
1. Downloads official bulk archives for PTB-XL 1.0.3 and ecg-arrhythmia 1.0.0,
   locked G12EC inventory headers (+ technical PSD sample), and the deterministic
   5,000-subject MIMIC-IV-ECG subset.
2. Builds canonical cohort manifests and Table 1 by site.
3. Executes Track B (wfdb v7 FLAC format 516 #1090 bit-exact roundtrip,
   compression, and throughput) across all 21,799 PTB-XL + 5,000 MIMIC records.
4. Packs 250 Hz 8-lead physical mV shards with strict signal QA.
5. Computes cross-site Welch PSD and objective wfdb.processing.xqrs heart rate
   audits (vs. MIMIC rr_interval and vs. SB/STach labels across hospitals).
"""

from __future__ import annotations

import os

# Avoid BLAS thread oversubscription inside ProcessPoolExecutor workers.
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import concurrent.futures
import http.client
import json
import math
import multiprocessing
import random
import re
import tempfile
import threading
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from ecg_shift.cohort import (
    build_ptbxl_manifest,
    build_snomed_manifest_from_headers,
    build_table1_by_site,
    select_mimic_5000_subjects,
)
from ecg_shift.cohort.labels import sanitize_mimic_rr_interval
from ecg_shift.constants import CANONICAL_12_LEADS
from ecg_shift.data import (
    check_signal_quality,
    pack_wfdb_records_to_shards,
    read_ecg_record,
    roundtrip_flac_516,
)
from ecg_shift.evaluation import (
    compute_welch_psd_spectrum,
    estimate_hr_xqrs,
    evaluate_xqrs_vs_mimic_rr,
    plot_flac_benchmark,
    plot_welch_psd_by_site,
    plot_xqrs_hr_audit,
    summarize_flac_benchmark,
    summarize_hr_by_rhythm_label,
    summarize_psd_by_site,
)

PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
ARRH_ZIP_URL = (
    "https://physionet.org/static/published-projects/ecg-arrhythmia/"
    "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0.zip"
)
G12EC_BASE_URL = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia"
MIMIC_BASE_URL = "https://physionet.org/files/mimic-iv-ecg/1.0"

_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    session: requests.Session | None = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({"User-Agent": "ecg-shift-phase1/0.1"})
        _THREAD_LOCAL.session = session
    return session


def _retry_delay_seconds(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(60.0, max(1.0, float(retry_after)))
        except ValueError:
            pass
    base = min(60.0, 1.5 * (2**attempt))
    return base + random.uniform(0.0, 0.75)


def _download_with_retry(
    url: str,
    dest: Path,
    *,
    timeout: int = 60,
    max_retries: int = 6,
) -> Path:
    """Download url atomically with keep-alive, Content-Length check, and jitter."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = _get_http_session()

    for attempt in range(max_retries):
        tmp_path: Path | None = None
        try:
            with session.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == max_retries - 1:
                        resp.raise_for_status()
                    time.sleep(
                        _retry_delay_seconds(attempt, resp.headers.get("Retry-After"))
                    )
                    continue
                resp.raise_for_status()

                expected_len_raw = resp.headers.get("Content-Length")
                has_encoding = bool(resp.headers.get("Content-Encoding"))
                expected_len = (
                    int(expected_len_raw)
                    if expected_len_raw
                    and expected_len_raw.isdigit()
                    and not has_encoding
                    else None
                )

                bytes_written = 0
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=dest.parent,
                    prefix=f".{dest.name}.",
                    suffix=".part",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            bytes_written += len(chunk)

                if bytes_written == 0:
                    raise OSError(f"Downloaded 0 bytes from {url}")
                if expected_len is not None and bytes_written != expected_len:
                    raise OSError(
                        f"Truncated download from {url}: "
                        f"got {bytes_written} of {expected_len} bytes"
                    )

                os.replace(tmp_path, dest)
                tmp_path = None
                return dest
        except (
            requests.RequestException,
            http.client.HTTPException,
            OSError,
            TimeoutError,
        ) as exc:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if not retryable or attempt == max_retries - 1:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            retry_after = (
                exc.response.headers.get("Retry-After")
                if getattr(exc, "response", None) is not None
                else None
            )
            time.sleep(_retry_delay_seconds(attempt, retry_after))
    raise RuntimeError(f"Exhausted retries downloading {url}")


def _fetch_text_with_retry(url: str, *, timeout: int = 30, max_retries: int = 6) -> str:
    session = _get_http_session()
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == max_retries - 1:
                    resp.raise_for_status()
                time.sleep(
                    _retry_delay_seconds(attempt, resp.headers.get("Retry-After"))
                )
                continue
            resp.raise_for_status()
            return resp.text
        except (
            requests.RequestException,
            http.client.HTTPException,
            OSError,
            TimeoutError,
        ) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if not retryable or attempt == max_retries - 1:
                raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc
            time.sleep(_retry_delay_seconds(attempt, None))
    raise RuntimeError(f"Exhausted retries fetching {url}")


def _extract_zip_filtered(
    zip_path: Path,
    dest_dir: Path,
    *,
    skip_substring: str | None = None,
) -> Path:
    marker = dest_dir / ".extracted_ok"
    if marker.is_file():
        return dest_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if skip_substring and skip_substring in member.filename:
                continue
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe zip member path: {member.filename!r}")
            zf.extract(member, dest_root)
    marker.write_text("ok\n", encoding="utf-8")
    return dest_dir


def stage_ptbxl(stage_root: Path) -> Path:
    """Download and extract PTB-XL 1.0.3 (records500 + metadata) on local NVMe."""
    zpath = _download_with_retry(
        PTBXL_ZIP_URL, stage_root / "zips" / "ptbxl_1.0.3.zip", timeout=180
    )
    out_dir = stage_root / "raw" / "ptbxl"
    # Skip records100 (we use records500 resampled to 250 Hz via resample_poly).
    _extract_zip_filtered(zpath, out_dir, skip_substring="records100/")
    csv_hits = list(out_dir.rglob("ptbxl_database.csv"))
    if not csv_hits:
        raise FileNotFoundError(f"ptbxl_database.csv not found under {out_dir}")
    return csv_hits[0].parent


def stage_ecg_arrhythmia(stage_root: Path) -> Path:
    """Download and extract ecg-arrhythmia 1.0.0 (Chapman-Shaoxing + Ningbo)."""
    zpath = _download_with_retry(
        ARRH_ZIP_URL, stage_root / "zips" / "ecg_arrhythmia_1.0.0.zip", timeout=240
    )
    out_dir = stage_root / "raw" / "ecg_arrhythmia"
    _extract_zip_filtered(zpath, out_dir)
    rec_hits = list(out_dir.rglob("WFDBRecords"))
    if not rec_hits:
        raise FileNotFoundError(f"WFDBRecords not found under {out_dir}")
    return rec_hits[0].parent


def _parse_g12ec_index_html(group_dir: str, html: str) -> list[str]:
    """Extract verified record stems from a PhysioNet G12EC directory index.

    PhysioNet challenge-2021/1.0.3/training/georgia/g{k}/RECORDS has an
    off-by-one boundary error (for example E01000 is listed in g1/RECORDS
    but actually stored in g2/). Parsing the directory index HTML yields
    the exact on-disk paths for all 10,344 records.
    """
    stems = sorted(set(re.findall(r'href="(E\d+)\.hea"', html)))
    return [f"{group_dir}/{stem}" for stem in stems]


def stage_g12ec_locked_inventory(
    stage_root: Path,
    *,
    psd_sample_size: int = 300,
    max_workers: int = 12,
) -> tuple[Path, list[tuple[str, str]], list[Path]]:
    """Fetch G12EC locked inventory .hea files + technical PSD waveform sample."""
    g12_dir = stage_root / "raw" / "g12ec_locked"
    g12_dir.mkdir(parents=True, exist_ok=True)
    rec_list_path = g12_dir / "all_records_verified.txt"

    if rec_list_path.is_file():
        all_stems = [
            ln.strip() for ln in rec_list_path.read_text().splitlines() if ln.strip()
        ]
    else:
        all_stems = []
        for g in range(1, 12):
            html = _fetch_text_with_retry(f"{G12EC_BASE_URL}/g{g}/")
            all_stems.extend(_parse_g12ec_index_html(f"g{g}", html))
        all_stems.sort()
        if not all_stems:
            raise RuntimeError("Failed to discover G12EC records from directory index")
        rec_list_path.write_text("\n".join(all_stems) + "\n", encoding="utf-8")

    print(
        f"[G12EC] Fetching {len(all_stems):,} locked inventory .hea files "
        f"({max_workers} threads)..."
    )
    t_g12 = time.perf_counter()

    # Download all .hea files (~7 MB total) with keep-alive pool for exact Table 1.
    def _get_hea(stem: str) -> tuple[str, str]:
        hea_local = g12_dir / f"{stem}.hea"
        _download_with_retry(f"{G12EC_BASE_URL}/{stem}.hea", hea_local, timeout=30)
        return stem, hea_local.read_text(encoding="utf-8", errors="replace")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        header_items = list(pool.map(_get_hea, all_stems))
    print(
        f"[G12EC] Fetched {len(header_items):,} .hea files in "
        f"{time.perf_counter() - t_g12:.1f}s"
    )

    # Download evenly spaced .mat files strictly for technical Welch PSD check.
    psd_idx = np.linspace(
        0, len(all_stems) - 1, min(psd_sample_size, len(all_stems)), dtype=int
    )
    psd_stems = [all_stems[i] for i in psd_idx]

    def _get_mat(stem: str) -> Path:
        mat_local = g12_dir / f"{stem}.mat"
        _download_with_retry(f"{G12EC_BASE_URL}/{stem}.mat", mat_local, timeout=45)
        return g12_dir / stem

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        psd_paths = list(pool.map(_get_mat, psd_stems))
    print(f"[G12EC] Fetched {len(psd_paths)} PSD .mat sample files.")

    return g12_dir, header_items, psd_paths


def stage_mimic_5000(
    stage_root: Path,
    *,
    n_subjects: int = 5000,
    seed: int = 42,
    max_workers: int = 12,
    min_completeness: float = 0.99,
) -> tuple[Path, pd.DataFrame]:
    """Download MIMIC-IV-ECG metadata and the deterministic 5,000-subject subset."""
    mimic_dir = stage_root / "raw" / "mimic_5000"
    mimic_dir.mkdir(parents=True, exist_ok=True)

    rl_path = _download_with_retry(
        f"{MIMIC_BASE_URL}/record_list.csv", mimic_dir / "record_list.csv", timeout=120
    )
    mm_path = _download_with_retry(
        f"{MIMIC_BASE_URL}/machine_measurements.csv",
        mimic_dir / "machine_measurements.csv",
        timeout=180,
    )

    rl_df = pd.read_csv(rl_path)
    selected = select_mimic_5000_subjects(rl_df, n_subjects=n_subjects, seed=seed)

    mm_cols = ["subject_id", "study_id", "rr_interval", "bandwidth", "filtering"]
    mm_df = pd.read_csv(
        mm_path,
        usecols=mm_cols,
        low_memory=False,
        dtype={"bandwidth": "string", "filtering": "string"},
    )
    mm_df = mm_df.drop_duplicates(subset=["subject_id", "study_id"], keep="first")
    selected = selected.merge(mm_df, on=["subject_id", "study_id"], how="left")

    def _get_pair(rel_path: str) -> tuple[str, bool]:
        hea_dst = mimic_dir / f"{rel_path}.hea"
        dat_dst = mimic_dir / f"{rel_path}.dat"
        try:
            _download_with_retry(f"{MIMIC_BASE_URL}/{rel_path}.hea", hea_dst)
            _download_with_retry(f"{MIMIC_BASE_URL}/{rel_path}.dat", dat_dst)
            return rel_path, True
        except (RuntimeError, OSError, ValueError, http.client.HTTPException):
            return rel_path, False

    paths = selected["path"].astype(str).tolist()
    print(
        f"[MIMIC] Fetching {len(paths):,} deterministic subject pairs "
        f"({max_workers} threads)..."
    )
    t_mimic = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        dl_status = dict(pool.map(_get_pair, paths))
    print(
        f"[MIMIC] Initial pass complete in {time.perf_counter() - t_mimic:.1f}s "
        f"({sum(dl_status.values())}/{len(dl_status)} OK)"
    )

    # Gentle sequential retry pass for any transient misses before enforcing cutoff.
    failed_paths = [p for p, ok in dl_status.items() if not ok]
    if failed_paths:
        print(f"[MIMIC] Retrying {len(failed_paths)} failed downloads sequentially...")
        for p in failed_paths:
            _, ok = _get_pair(p)
            dl_status[p] = ok

    selected["download_ok"] = selected["path"].map(dl_status)
    completeness = float(selected["download_ok"].mean())
    if completeness < min_completeness:
        raise RuntimeError(
            f"MIMIC-5000 download completeness {completeness:.3%} fell below "
            f"minimum {min_completeness:.1%}"
        )
    return mimic_dir, selected


def _flac_worker(args: tuple[str, str, str]) -> dict[str, object]:
    dataset, rec_id, src_str = args
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            dst_stem = Path(tmpdir) / "rt_516"
            res = roundtrip_flac_516(src_str, dst_stem, assert_bit_exact=False)
            row = asdict(res)
            row["dataset"] = dataset
            row["record_id"] = rec_id
            row["error"] = ""
            return row
    except (ValueError, OSError, TypeError, RuntimeError) as exc:
        return {
            "source_path": src_str,
            "output_stem": "",
            "n_frames": 0,
            "n_channels": 0,
            "fs": 0.0,
            "channel_names": (),
            "units": (),
            "storage_formats": (),
            "data_files": (),
            "bit_exact": False,
            "mask_exact": False,
            "write_seconds": 0.0,
            "read_seconds": 0.0,
            "source_bytes": 0,
            "flac_bytes": 0,
            "compression_ratio": 0.0,
            "dataset": dataset,
            "record_id": rec_id,
            "error": f"{type(exc).__name__}:{exc}",
        }


def run_track_b_flac_benchmark(
    ptbxl_root: Path,
    ptbxl_manifest: pd.DataFrame,
    mimic_dir: Path,
    mimic_df: pd.DataFrame,
    *,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run wfdb v7 FLAC 516 roundtrip separately for PTB-XL and MIMIC-IV-ECG."""
    mp_ctx = multiprocessing.get_context("spawn")
    dataset_tasks = [
        (
            "PTB-XL",
            [
                ("PTB-XL", str(r.record_id), str(ptbxl_root / str(r.rel_path)))
                for r in ptbxl_manifest.itertuples(index=False)
            ],
        ),
        (
            "MIMIC-IV-ECG",
            [
                ("MIMIC-IV-ECG", str(r.record_id), str(mimic_dir / str(r.path)))
                for r in mimic_df[mimic_df["download_ok"]].itertuples(index=False)
            ],
        ),
    ]

    all_rows: list[dict[str, object]] = []
    wall_by_ds: dict[str, tuple[float, int]] = {}

    for ds_name, tasks in dataset_tasks:
        print(
            f"[Track B] Running FLAC 516 roundtrip on {len(tasks):,} {ds_name} "
            f"records ({workers} spawn workers)..."
        )
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_ctx
        ) as pool:
            rows = list(pool.map(_flac_worker, tasks, chunksize=64))
        elapsed = time.perf_counter() - t0
        wall_by_ds[ds_name] = (elapsed, len(rows))
        all_rows.extend(rows)
        print(f"[Track B] {ds_name}: {len(rows):,} records in {elapsed:.1f}s")

    per_record_df = pd.DataFrame(all_rows)
    summary_df = summarize_flac_benchmark(per_record_df)
    summary_df["workers"] = workers
    summary_df["wall_clock_seconds"] = summary_df["dataset"].map(
        lambda d: round(wall_by_ds[str(d)][0], 2)
    )
    summary_df["wall_clock_records_per_s"] = summary_df["dataset"].map(
        lambda d: round(wall_by_ds[str(d)][1] / max(wall_by_ds[str(d)][0], 1e-9), 1)
    )
    return per_record_df, summary_df


def _psd_and_xqrs_worker(
    args: tuple[str, str, str, bool, bool],
) -> tuple[dict[str, object] | None, np.ndarray | None, dict[str, object] | None]:
    site, rec_id, wf_path, do_psd, do_xqrs = args
    try:
        rec = read_ecg_record(wf_path, target_leads=CANONICAL_12_LEADS)
    except (ValueError, OSError, TypeError, RuntimeError) as exc:
        return (
            None,
            None,
            {
                "site": site,
                "record_id": rec_id,
                "xqrs_lead": None,
                "xqrs_n_peaks": 0,
                "xqrs_rr_ms": np.nan,
                "xqrs_hr_bpm": np.nan,
                "xqrs_status": f"read_error:{type(exc).__name__}",
            }
            if do_xqrs
            else None,
        )

    psd_row = None
    psd_curve = None
    if do_psd:
        try:
            qa = check_signal_quality(rec.signal, rec.lead_names)
            all_flat = len(qa.flat_or_zero_leads) == len(rec.lead_names)
            if (
                qa.masked_count == 0
                and qa.nan_count == 0
                and qa.inf_count == 0
                and not all_flat
                and rec.signal.shape[1] >= 2000
            ):
                _, mean_psd, metrics = compute_welch_psd_spectrum(rec.signal, rec.fs)
                if math.isclose(rec.fs, 500.0) and mean_psd.shape[0] == 1001:
                    psd_curve = mean_psd.astype(np.float32)
                psd_row = {"site": site, "record_id": rec_id, **asdict(metrics)}
        except (ValueError, RuntimeError):
            psd_row = None
            psd_curve = None

    xqrs_row = None
    if do_xqrs:
        try:
            hr_res = estimate_hr_xqrs(rec.signal, rec.lead_names, rec.fs)
            xqrs_row = {
                "site": site,
                "record_id": rec_id,
                "xqrs_lead": hr_res.lead_used,
                "xqrs_n_peaks": hr_res.n_peaks,
                "xqrs_rr_ms": (
                    hr_res.median_rr_ms if hr_res.median_rr_ms is not None else np.nan
                ),
                "xqrs_hr_bpm": hr_res.hr_bpm if hr_res.hr_bpm is not None else np.nan,
                "xqrs_status": hr_res.status,
            }
        except (ValueError, RuntimeError) as exc:
            xqrs_row = {
                "site": site,
                "record_id": rec_id,
                "xqrs_lead": None,
                "xqrs_n_peaks": 0,
                "xqrs_rr_ms": np.nan,
                "xqrs_hr_bpm": np.nan,
                "xqrs_status": f"xqrs_error:{type(exc).__name__}",
            }

    return psd_row, psd_curve, xqrs_row


def run_phase1_diagnostics(
    ptbxl_root: Path,
    ptbxl_manifest: pd.DataFrame,
    arrh_root: Path,
    chap_manifest: pd.DataFrame,
    ningbo_manifest: pd.DataFrame,
    g12_psd_paths: list[Path],
    mimic_dir: Path,
    mimic_df: pd.DataFrame,
    *,
    psd_per_site: int = 500,
    xqrs_per_site: int = 4000,
    workers: int = 8,
    seed: int = 42,
) -> dict[str, object]:
    """Run large-scale Welch PSD and xqrs heart rate audits across sites."""
    rng = np.random.default_rng(seed)
    tasks: list[tuple[str, str, str, bool, bool]] = []

    def add_site_tasks(
        site: str,
        df: pd.DataFrame,
        root: Path,
        path_col: str,
        n_psd: int,
        n_xqrs: int,
    ) -> None:
        n = len(df)
        psd_set = set(rng.choice(n, size=min(n_psd, n), replace=False).tolist())
        xqrs_set = set(rng.choice(n, size=min(n_xqrs, n), replace=False).tolist())
        for i in sorted(psd_set | xqrs_set):
            row = df.iloc[i]
            tasks.append(
                (
                    site,
                    str(row["record_id"]),
                    str(root / str(row[path_col])),
                    i in psd_set,
                    i in xqrs_set,
                )
            )

    add_site_tasks(
        "PTB-XL", ptbxl_manifest, ptbxl_root, "rel_path", psd_per_site, xqrs_per_site
    )
    add_site_tasks(
        "Chapman-Shaoxing",
        chap_manifest,
        arrh_root,
        "rel_path",
        psd_per_site,
        xqrs_per_site,
    )
    add_site_tasks(
        "Ningbo", ningbo_manifest, arrh_root, "rel_path", psd_per_site, xqrs_per_site
    )

    # G12EC: PSD technical check only (no label/HR tuning on locked test).
    for p in g12_psd_paths:
        tasks.append(("G12EC", p.name, str(p), True, False))

    # MIMIC-IV-ECG: full 5,000 subjects for xqrs vs rr_interval + psd_per_site for PSD.
    mimic_ok = mimic_df[mimic_df["download_ok"]].reset_index(drop=True)
    add_site_tasks(
        "MIMIC-IV-ECG", mimic_ok, mimic_dir, "path", psd_per_site, len(mimic_ok)
    )

    print(
        f"[Diagnostics] Processing {len(tasks):,} records for PSD & xqrs "
        f"({workers} spawn workers)..."
    )
    t0 = time.perf_counter()
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=mp_ctx
    ) as pool:
        results = list(pool.map(_psd_and_xqrs_worker, tasks, chunksize=32))
    print(f"[Diagnostics] Completed in {time.perf_counter() - t0:.1f}s")

    psd_rows: list[dict[str, object]] = []
    psd_curves_by_site: dict[str, list[np.ndarray]] = {}
    xqrs_rows: list[dict[str, object]] = []

    for psd_row, psd_curve, xqrs_row in results:
        if psd_row is not None:
            psd_rows.append(psd_row)
            if psd_curve is not None:
                psd_curves_by_site.setdefault(str(psd_row["site"]), []).append(
                    psd_curve
                )
        if xqrs_row is not None:
            xqrs_rows.append(xqrs_row)

    psd_df = pd.DataFrame(psd_rows)
    psd_summary = summarize_psd_by_site(psd_df)
    freqs_500 = np.fft.rfftfreq(2000, d=1.0 / 500.0)
    median_curves = {
        site: np.median(np.stack(curves, axis=0), axis=0)
        for site, curves in sorted(psd_curves_by_site.items())
        if curves
    }

    xqrs_df = pd.DataFrame(xqrs_rows)

    mimic_xqrs = xqrs_df[xqrs_df["site"] == "MIMIC-IV-ECG"].merge(
        mimic_ok[["record_id", "rr_interval", "bandwidth", "filtering"]],
        on="record_id",
        how="inner",
    )
    mimic_xqrs = mimic_xqrs.rename(columns={"rr_interval": "raw_mimic_rr_ms"})
    mimic_val_summary = evaluate_xqrs_vs_mimic_rr(mimic_xqrs)

    sanitized_rr = mimic_xqrs["raw_mimic_rr_ms"].map(sanitize_mimic_rr_interval)
    paired_mask = sanitized_rr.notna() & mimic_xqrs["xqrs_hr_bpm"].notna()
    mimic_paired_plot = pd.DataFrame(
        {
            "mimic_hr_bpm": 60000.0
            / sanitized_rr[paired_mask].to_numpy(dtype=np.float64),
            "xqrs_hr_bpm": mimic_xqrs.loc[paired_mask, "xqrs_hr_bpm"].to_numpy(
                dtype=np.float64
            ),
        }
    )

    labeled_manifests = pd.concat(
        [
            ptbxl_manifest[["record_id", "site", "SB", "NSR", "STach", "AF"]],
            chap_manifest[["record_id", "site", "SB", "NSR", "STach", "AF"]],
            ningbo_manifest[["record_id", "site", "SB", "NSR", "STach", "AF"]],
        ],
        ignore_index=True,
    )
    rhythm_merged = xqrs_df[
        xqrs_df["site"].isin(["PTB-XL", "Chapman-Shaoxing", "Ningbo"])
    ].merge(labeled_manifests, on=["record_id", "site"], how="inner")
    rhythm_hr_summary = summarize_hr_by_rhythm_label(rhythm_merged)

    return {
        "psd_summary": psd_summary,
        "freqs_500": freqs_500,
        "median_curves": median_curves,
        "mimic_val_summary": mimic_val_summary,
        "mimic_paired_plot": mimic_paired_plot,
        "rhythm_hr_summary": rhythm_hr_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ecg-shift Phase 1 pipeline on Colab."
    )
    parser.add_argument(
        "--stage-root",
        type=Path,
        default=Path("/content/ecg_shift_stage"),
        help="Local NVMe staging root (never Drive FUSE).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("/content/ecg-shift"),
        help="Repository root where reports/tables and reports/figures are written.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel worker count for CPU benchmarks.",
    )
    parser.add_argument(
        "--skip-shards",
        action="store_true",
        help="Skip packing 250 Hz 8-lead shards.",
    )
    parser.add_argument(
        "--skip-flac",
        action="store_true",
        help="Skip Track B FLAC 516 roundtrip benchmark.",
    )
    args = parser.parse_args()

    stage_root: Path = args.stage_root
    tables_dir = args.repo_root / "reports" / "tables"
    figures_dir = args.repo_root / "reports" / "figures"
    manifests_dir = stage_root / "manifests"
    shards_dir = stage_root / "shards"
    for d in (tables_dir, figures_dir, manifests_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # 1. Stage datasets on local NVMe
    print(
        "[Stage 1/5] Staging PTB-XL, ecg-arrhythmia, G12EC inventory, and MIMIC-5000..."
    )
    ptbxl_root = stage_ptbxl(stage_root)
    arrh_root = stage_ecg_arrhythmia(stage_root)
    _, g12_headers, g12_psd_paths = stage_g12ec_locked_inventory(stage_root)
    mimic_dir, mimic_df = stage_mimic_5000(stage_root)
    print(
        f"[Stage 1/5] Ready. MIMIC downloads OK: "
        f"{int(mimic_df['download_ok'].sum())}/{len(mimic_df)}"
    )

    # 2. Build canonical manifests and Table 1
    print("[Stage 2/5] Building canonical cohort manifests and Table 1...")
    ptbxl_manifest = build_ptbxl_manifest(ptbxl_root / "ptbxl_database.csv")

    arrh_hea_paths = sorted((arrh_root / "WFDBRecords").rglob("*.hea"))
    arrh_items = [
        (
            str(p.relative_to(arrh_root).with_suffix("")),
            p.read_text(encoding="utf-8", errors="replace"),
        )
        for p in arrh_hea_paths
    ]
    corrupt_headers: list[dict[str, str]] = []
    arrh_manifest = build_snomed_manifest_from_headers(
        arrh_items, corrupt_out=corrupt_headers
    )
    chap_manifest = arrh_manifest[
        arrh_manifest["cohort_subset"] == "chapman_shaoxing"
    ].reset_index(drop=True)
    ningbo_manifest = arrh_manifest[
        arrh_manifest["cohort_subset"] == "ningbo"
    ].reset_index(drop=True)
    g12_manifest = build_snomed_manifest_from_headers(
        g12_headers, cohort_subset="g12ec", corrupt_out=corrupt_headers
    )
    corrupt_df = pd.DataFrame(
        corrupt_headers, columns=["rel_path", "cohort_hint", "error"]
    )
    corrupt_df.to_csv(tables_dir / "corrupt_headers_excluded.csv", index=False)
    (tables_dir / "corrupt_headers_excluded.md").write_text(
        (
            corrupt_df.to_markdown(index=False)
            if not corrupt_df.empty
            else "| rel_path | cohort_hint | error |\n| --- | --- | --- |"
        )
        + "\n",
        encoding="utf-8",
    )
    if corrupt_headers:
        print(f"[Stage 2/5] Excluded {len(corrupt_headers)} corrupt upstream headers:")
        for item in corrupt_headers:
            print(f"  - {item['rel_path']}: {item['error']}")

    ptbxl_manifest.to_parquet(manifests_dir / "ptbxl_manifest.parquet", index=False)
    chap_manifest.to_parquet(
        manifests_dir / "chapman_shaoxing_manifest.parquet", index=False
    )
    ningbo_manifest.to_parquet(manifests_dir / "ningbo_manifest.parquet", index=False)
    g12_manifest.to_parquet(
        manifests_dir / "g12ec_locked_manifest.parquet", index=False
    )
    mimic_df.to_parquet(manifests_dir / "mimic_5000_manifest.parquet", index=False)

    combined_table1 = pd.concat(
        [
            ptbxl_manifest.drop(columns=["strat_fold"]),
            chap_manifest,
            ningbo_manifest,
            g12_manifest,
        ],
        ignore_index=True,
    )
    t1_df, t1_md = build_table1_by_site(
        combined_table1,
        site_order=["PTB-XL", "Chapman-Shaoxing", "Ningbo", "G12EC"],
    )
    t1_df.to_csv(tables_dir / "table1_cohorts.csv")
    (tables_dir / "table1_cohorts.md").write_text(t1_md + "\n", encoding="utf-8")

    cohort_counts = pd.DataFrame(
        [
            {
                "site": name,
                "n_records": len(df),
                "n_patients": (
                    int(df["patient_id"].nunique())
                    if "patient_id" in df.columns
                    else len(df)
                ),
            }
            for name, df in [
                ("PTB-XL (all)", ptbxl_manifest),
                (
                    "PTB-XL (train 1-8)",
                    ptbxl_manifest[ptbxl_manifest["split"] == "train"],
                ),
                ("PTB-XL (val 9)", ptbxl_manifest[ptbxl_manifest["split"] == "val"]),
                ("PTB-XL (test 10)", ptbxl_manifest[ptbxl_manifest["split"] == "test"]),
                ("Chapman-Shaoxing (dev)", chap_manifest),
                ("Ningbo (diagnostic)", ningbo_manifest),
                ("G12EC (locked_test)", g12_manifest),
                ("MIMIC-IV-ECG (storage_diag)", mimic_df[mimic_df["download_ok"]]),
            ]
        ]
    )
    cohort_counts.to_csv(tables_dir / "cohort_inventory.csv", index=False)
    (tables_dir / "cohort_inventory.md").write_text(
        cohort_counts.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    print(cohort_counts.to_string(index=False))

    # 3. Track B: wfdb v7 FLAC 516 benchmark (21,799 PTB-XL + 5,000 MIMIC)
    if not args.skip_flac:
        print("[Stage 3/5] Running Track B FLAC 516 benchmark...")
        flac_records_df, flac_summary_df = run_track_b_flac_benchmark(
            ptbxl_root,
            ptbxl_manifest,
            mimic_dir,
            mimic_df,
            workers=args.workers,
        )
        flac_records_df.to_parquet(
            manifests_dir / "flac516_per_record.parquet", index=False
        )
        flac_summary_df.to_csv(
            tables_dir / "flac516_benchmark_summary.csv", index=False
        )
        (tables_dir / "flac516_benchmark_summary.md").write_text(
            flac_summary_df.to_markdown(index=False) + "\n", encoding="utf-8"
        )
        plot_flac_benchmark(
            flac_records_df, flac_summary_df, figures_dir / "flac516_benchmark.png"
        )
        print(flac_summary_df.to_string(index=False))

    # 4. Pack 250 Hz 8-lead shards + QA summary
    if not args.skip_shards:
        print("[Stage 4/5] Packing 250 Hz 8-lead mV shards with signal QA...")
        qa_summary_rows: list[dict[str, object]] = []
        shard_catalog: list[dict[str, object]] = []

        for prefix, df, root in [
            ("ptbxl", ptbxl_manifest, ptbxl_root),
            ("chapman_shaoxing", chap_manifest, arrh_root),
            ("ningbo", ningbo_manifest, arrh_root),
        ]:
            t_sh = time.perf_counter()
            print(f"[Stage 4/5] Packing {prefix} ({len(df):,} records)...")
            rec_pairs = [
                (str(r.record_id), root / str(r.rel_path))
                for r in df.itertuples(index=False)
            ]
            metas, idx_rows = pack_wfdb_records_to_shards(
                rec_pairs,
                shards_dir / prefix,
                prefix=prefix,
                shard_size=2048,
                dtype="float16",
                compressed=True,
            )
            print(
                f"[Stage 4/5] Packed {prefix}: {len(metas)} shards in "
                f"{time.perf_counter() - t_sh:.1f}s"
            )
            idx_df = pd.DataFrame(idx_rows)
            idx_df.to_parquet(
                manifests_dir / f"{prefix}_shard_index.parquet", index=False
            )

            n_valid = int(idx_df["signal_valid"].sum())
            n_invalid = len(idx_df) - n_valid
            total_mb = sum(m.size_bytes for m in metas) / (1024**2)
            qa_summary_rows.append(
                {
                    "cohort": prefix,
                    "n_total": len(idx_df),
                    "n_valid": n_valid,
                    "n_excluded_qa": n_invalid,
                    "valid_pct": round(100.0 * n_valid / max(len(idx_df), 1), 2),
                    "n_shards": len(metas),
                    "shards_total_mb": round(total_mb, 2),
                    "top_qa_exclusion": (
                        str(
                            idx_df.loc[~idx_df["signal_valid"], "qa_reason"]
                            .value_counts()
                            .index[0]
                        )
                        if n_invalid > 0
                        else "none"
                    ),
                }
            )
            for m in metas:
                shard_catalog.append({"cohort": prefix, **asdict(m)})

        qa_df = pd.DataFrame(qa_summary_rows)
        qa_df.to_csv(tables_dir / "signal_qa_and_shards_summary.csv", index=False)
        (tables_dir / "signal_qa_and_shards_summary.md").write_text(
            qa_df.to_markdown(index=False) + "\n", encoding="utf-8"
        )
        (manifests_dir / "shard_catalog.json").write_text(
            json.dumps(shard_catalog, indent=2), encoding="utf-8"
        )
        print(qa_df.to_string(index=False))

    # 5. Welch PSD and xqrs heart rate diagnostics
    print("[Stage 5/5] Running cross-site Welch PSD and xqrs heart rate audits...")
    diag = run_phase1_diagnostics(
        ptbxl_root=ptbxl_root,
        ptbxl_manifest=ptbxl_manifest,
        arrh_root=arrh_root,
        chap_manifest=chap_manifest,
        ningbo_manifest=ningbo_manifest,
        g12_psd_paths=g12_psd_paths,
        mimic_dir=mimic_dir,
        mimic_df=mimic_df,
        workers=args.workers,
    )

    psd_summary: pd.DataFrame = diag["psd_summary"]  # type: ignore[assignment]
    psd_summary.to_csv(tables_dir / "welch_psd_summary.csv", index=False)
    (tables_dir / "welch_psd_summary.md").write_text(
        psd_summary.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    plot_welch_psd_by_site(
        diag["freqs_500"],  # type: ignore[arg-type]
        diag["median_curves"],  # type: ignore[arg-type]
        figures_dir / "welch_psd_by_site.png",
    )

    mimic_val: pd.DataFrame = diag["mimic_val_summary"]  # type: ignore[assignment]
    mimic_val.to_csv(tables_dir / "xqrs_mimic_validation.csv", index=False)
    (tables_dir / "xqrs_mimic_validation.md").write_text(
        mimic_val.to_markdown(index=False) + "\n", encoding="utf-8"
    )

    rhythm_hr: pd.DataFrame = diag["rhythm_hr_summary"]  # type: ignore[assignment]
    rhythm_hr.to_csv(tables_dir / "xqrs_hr_by_rhythm.csv", index=False)
    (tables_dir / "xqrs_hr_by_rhythm.md").write_text(
        rhythm_hr.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    plot_xqrs_hr_audit(
        diag["mimic_paired_plot"],  # type: ignore[arg-type]
        rhythm_hr,
        figures_dir / "xqrs_hr_audit.png",
    )

    print("=== WELCH PSD SUMMARY ===")
    print(psd_summary.to_string(index=False))
    print("=== XQRS VS MIMIC RR VALIDATION ===")
    print(mimic_val.to_string(index=False))
    print("=== XQRS HR BY RHYTHM LABEL ===")
    print(rhythm_hr.to_string(index=False))
    print(f"[Phase 1] ALL DONE in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()

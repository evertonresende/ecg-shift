#!/usr/bin/env python3
"""Generate Track B wfdb v7 FLAC 516 (#1090) deep-dive tables and figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_track_b_stratified_tables(
    flac_df: pd.DataFrame,
    ptb_df: pd.DataFrame,
    mimic_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build latency tail table and stratified compression table from real outputs."""
    tail_rows: list[dict[str, object]] = []
    for ds, g in flac_df.groupby("dataset", sort=True):
        w_ms = g["write_seconds"].to_numpy(dtype=np.float64) * 1000.0
        r_ms = g["read_seconds"].to_numpy(dtype=np.float64) * 1000.0
        cr = g["compression_ratio"].to_numpy(dtype=np.float64)
        total_samples = int((g["n_frames"] * g["n_channels"]).sum())
        bits_per_sample = 8.0 * float(g["flac_bytes"].sum()) / max(total_samples, 1)
        two_file_pct = 100.0 * float((g["data_files"].map(len) == 2).mean())
        tail_rows.append(
            {
                "dataset": str(ds),
                "n_records": len(g),
                "bit_exact_pct": round(100.0 * float(g["bit_exact"].mean()), 4),
                "mask_exact_pct": round(100.0 * float(g["mask_exact"].mean()), 4),
                "two_file_split_pct": round(two_file_pct, 4),
                "bits_per_sample": round(bits_per_sample, 2),
                "savings_pct": round(
                    100.0
                    * (
                        1.0
                        - float(g["flac_bytes"].sum()) / float(g["source_bytes"].sum())
                    ),
                    2,
                ),
                "cr_p05": round(float(np.quantile(cr, 0.05)), 3),
                "cr_p50": round(float(np.quantile(cr, 0.50)), 3),
                "cr_p95": round(float(np.quantile(cr, 0.95)), 3),
                "cr_p99": round(float(np.quantile(cr, 0.99)), 3),
                "cr_max": round(float(np.max(cr)), 3),
                "write_p50_ms": round(float(np.quantile(w_ms, 0.50)), 2),
                "write_p95_ms": round(float(np.quantile(w_ms, 0.95)), 2),
                "write_p99_ms": round(float(np.quantile(w_ms, 0.99)), 2),
                "read_p50_ms": round(float(np.quantile(r_ms, 0.50)), 2),
                "read_p95_ms": round(float(np.quantile(r_ms, 0.95)), 2),
                "read_p99_ms": round(float(np.quantile(r_ms, 0.99)), 2),
                "read_max_ms": round(float(np.max(r_ms)), 2),
            }
        )

    strat_rows: list[dict[str, object]] = []
    pm = flac_df[flac_df["dataset"] == "PTB-XL"].merge(
        ptb_df, on="record_id", how="inner"
    )
    for cls in ("SB", "NSR", "1AVB", "RBBB", "LBBB", "AF", "STach"):
        sub = pm[pm[cls] == 1]
        if sub.empty:
            continue
        cr = sub["compression_ratio"].to_numpy(dtype=np.float64)
        strat_rows.append(
            {
                "dataset": "PTB-XL",
                "stratum_type": "clinical_class",
                "stratum": cls,
                "n_records": len(sub),
                "median_cr": round(float(np.median(cr)), 3),
                "p25_cr": round(float(np.quantile(cr, 0.25)), 3),
                "p75_cr": round(float(np.quantile(cr, 0.75)), 3),
                "p95_cr": round(float(np.quantile(cr, 0.95)), 3),
            }
        )

    mm = flac_df[flac_df["dataset"] == "MIMIC-IV-ECG"].merge(
        mimic_df, on="record_id", how="inner"
    )
    for col_name in ("bandwidth", "filtering"):
        if col_name not in mm.columns:
            continue
        for val, sub in mm.groupby(col_name, dropna=False):
            if len(sub) < 50:
                continue
            cr = sub["compression_ratio"].to_numpy(dtype=np.float64)
            strat_rows.append(
                {
                    "dataset": "MIMIC-IV-ECG",
                    "stratum_type": col_name,
                    "stratum": str(val),
                    "n_records": len(sub),
                    "median_cr": round(float(np.median(cr)), 3),
                    "p25_cr": round(float(np.quantile(cr, 0.25)), 3),
                    "p75_cr": round(float(np.quantile(cr, 0.75)), 3),
                    "p95_cr": round(float(np.quantile(cr, 0.95)), 3),
                }
            )
    return pd.DataFrame(tail_rows), pd.DataFrame(strat_rows)


def plot_track_b_deep_dive(
    flac_df: pd.DataFrame,
    ptb_df: pd.DataFrame,
    mimic_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Render 3-panel deep-dive figure for Track B wfdb v7 FLAC 516 validation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=180)

    # Panel A: PTB-XL compression ratio by clinical rhythm/conduction class
    pm = flac_df[flac_df["dataset"] == "PTB-XL"].merge(
        ptb_df, on="record_id", how="inner"
    )
    classes = [
        c
        for c in ("SB", "NSR", "1AVB", "RBBB", "LBBB", "AF", "STach")
        if int((pm[c] == 1).sum()) > 0
    ]
    cls_data = [
        pm.loc[pm[c] == 1, "compression_ratio"].to_numpy(dtype=np.float64)
        for c in classes
    ]
    bp = axes[0].boxplot(
        cls_data,
        tick_labels=classes,
        patch_artist=True,
        showfliers=False,
    )
    for idx, patch in enumerate(bp["boxes"]):
        if classes[idx] == "SB":
            patch.set_facecolor("#2ca02c")
        elif classes[idx] == "STach":
            patch.set_facecolor("#d62728")
        else:
            patch.set_facecolor("#1f77b4")
        patch.set_alpha(0.75)
    axes[0].set_ylabel("Compression Ratio (Format 16 / FLAC 516)")
    axes[0].set_title("A. PTB-XL Compression by Rhythm Class")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: MIMIC-IV-ECG bimodal compression split by hardware bandwidth
    mm = flac_df[flac_df["dataset"] == "MIMIC-IV-ECG"].merge(
        mimic_df, on="record_id", how="inner"
    )
    bins = np.linspace(2.5, 10.5, 45)
    bw_specs = [
        ("0.005-150 Hz", "#1f77b4"),
        ("0.05-150 Hz", "#2ca02c"),
        ("0.0005-150 Hz", "#ff7f0e"),
    ]
    for bw_key, color in bw_specs:
        raw_vals = mm.loc[mm["bandwidth"] == bw_key, "compression_ratio"].to_numpy(
            dtype=np.float64
        )
        if raw_vals.size == 0:
            continue
        vals = raw_vals[raw_vals <= 10.5]
        axes[1].hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.55,
            color=color,
            label=f"{bw_key} (n={raw_vals.size:,})",
            edgecolor="none",
        )
    axes[1].set_xlabel("Compression Ratio (capped at 10.5x)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("B. MIMIC-IV-ECG Bimodal Split by Bandwidth")
    axes[1].legend(frameon=True, fontsize=8, loc="upper right")
    axes[1].grid(True, linestyle=":", alpha=0.35)

    # Panel C: Exact ECDF of write vs read latencies across all records
    for ds, color, ls in [
        ("PTB-XL", "#1f77b4", "-"),
        ("MIMIC-IV-ECG", "#ff7f0e", "--"),
    ]:
        g = flac_df[flac_df["dataset"] == ds]
        if g.empty:
            continue
        r_sorted = np.sort(g["read_seconds"].to_numpy(dtype=np.float64) * 1000.0)
        w_sorted = np.sort(g["write_seconds"].to_numpy(dtype=np.float64) * 1000.0)
        ecdf = np.arange(1, len(r_sorted) + 1, dtype=np.float64) / float(len(r_sorted))
        axes[2].plot(
            r_sorted,
            ecdf,
            color=color,
            linestyle=ls,
            linewidth=1.8,
            label=f"{ds} Read (p99={np.quantile(r_sorted, 0.99):.1f} ms)",
        )
        axes[2].plot(
            w_sorted,
            ecdf,
            color=color,
            linestyle=":" if ds == "PTB-XL" else "-.",
            linewidth=1.5,
            alpha=0.85,
            label=f"{ds} Write (p99={np.quantile(w_sorted, 0.99):.1f} ms)",
        )
    axes[2].set_xlim(0.0, 38.0)
    axes[2].set_xlabel("Per-Record Latency Under 8-Worker Pool (ms)")
    axes[2].set_ylabel("Empirical CDF")
    axes[2].set_title(f"C. Decode vs. Encode Tail Latency (n={len(flac_df):,})")
    axes[2].legend(frameon=True, fontsize=7.5, loc="lower right")
    axes[2].grid(True, linestyle=":", alpha=0.35)

    fig.suptitle(
        f"Track B Deep Dive: wfdb v7 FLAC Format 516 (#1090) Across "
        f"{len(flac_df):,} Clinical ECGs",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Track B FLAC 516 benchmark.")
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()

    flac_df = pd.read_parquet(args.manifests_dir / "flac516_per_record.parquet")
    ptb_df = pd.read_parquet(args.manifests_dir / "ptbxl_manifest.parquet")
    mimic_df = pd.read_parquet(args.manifests_dir / "mimic_5000_manifest.parquet")

    tail_df, strat_df = build_track_b_stratified_tables(flac_df, ptb_df, mimic_df)
    tables_dir = args.repo_root / "reports" / "tables"
    figures_dir = args.repo_root / "reports" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tail_df.to_csv(tables_dir / "track_b_flac_tails.csv", index=False)
    (tables_dir / "track_b_flac_tails.md").write_text(
        tail_df.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    strat_df.to_csv(tables_dir / "track_b_flac_stratified.csv", index=False)
    (tables_dir / "track_b_flac_stratified.md").write_text(
        strat_df.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    plot_track_b_deep_dive(
        flac_df, ptb_df, mimic_df, figures_dir / "track_b_flac_deep_dive.png"
    )
    print(tail_df.to_string(index=False))
    print(strat_df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Publication-ready matplotlib figures for Phase 1 storage and shift diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_shift.evaluation.metrics import (
    compute_ece_and_ace,
    compute_van_calster_calibration,
    sigmoid_stable,
)
from ecg_shift.evaluation.shift_decomposition import compute_reliability_bins

SITE_COLORS: dict[str, str] = {
    "PTB-XL": "#1f77b4",
    "Chapman-Shaoxing": "#2ca02c",
    "Ningbo": "#9467bd",
    "G12EC": "#d62728",
    "MIMIC-IV-ECG": "#ff7f0e",
}


def plot_welch_psd_by_site(
    freqs_hz: np.ndarray,
    median_psd_by_site: Mapping[str, np.ndarray],
    output_path: str | Path,
) -> Path:
    """Plot median Welch PSD curves (full 0 to 250 Hz and 0 to 90 Hz mains zoom)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    for ax, xmax, title in [
        (axes[0], 250.0, "Full Spectrum (0 to 250 Hz)"),
        (axes[1], 90.0, "ECG Band and Mains Zoom (0 to 90 Hz)"),
    ]:
        mask = (freqs_hz >= 0.25) & (freqs_hz <= xmax)
        for site, psd_vals in median_psd_by_site.items():
            color = SITE_COLORS.get(site)
            ax.semilogy(
                freqs_hz[mask],
                np.maximum(psd_vals[mask], 1e-12),
                label=site,
                linewidth=1.6,
                color=color,
            )
        ax.axvline(50.0, color="#555555", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.axvline(60.0, color="#aa2222", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.text(50.8, 0.92, "50 Hz", transform=ax.get_xaxis_transform(), fontsize=8)
        ax.text(60.8, 0.84, "60 Hz", transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Median Welch PSD (mV^2 / Hz)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.35)

    axes[1].legend(frameon=True, fontsize=8.5, loc="lower left")
    fig.suptitle("Cross-Hospital 12-Lead ECG Spectral Comparison (500 Hz)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_flac_benchmark(
    per_record_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot Track B wfdb v7 FLAC 516 compression ratio and I/O throughput."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    datasets = list(summary_df["dataset"])

    # Panel A: compression ratio distributions
    ratio_data = [
        per_record_df.loc[per_record_df["dataset"] == ds, "compression_ratio"].to_numpy(
            dtype=np.float64
        )
        for ds in datasets
    ]
    bp = axes[0].boxplot(
        ratio_data,
        tick_labels=datasets,
        patch_artist=True,
        showfliers=False,
    )
    for patch, ds in zip(bp["boxes"], datasets, strict=True):
        patch.set_facecolor(SITE_COLORS.get(ds, "#4c72b0"))
        patch.set_alpha(0.75)
    min_exact = float(summary_df["bit_exact_pct"].min())
    exact_label = (
        "100% Bit-Exact" if min_exact == 100.0 else f"Min {min_exact:.2f}% Bit-Exact"
    )
    axes[0].set_ylabel("Compression Ratio (Format 16 / FLAC 516)")
    axes[0].set_title(f"Per-Record Lossless Compression Ratio ({exact_label})")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: write vs read throughput
    x = np.arange(len(datasets))
    width = 0.35
    axes[1].bar(
        x - width / 2,
        summary_df["per_worker_write_records_per_s"],
        width=width,
        label="Write FLAC 516",
        color="#1f77b4",
    )
    axes[1].bar(
        x + width / 2,
        summary_df["per_worker_read_records_per_s"],
        width=width,
        label="Read FLAC 516",
        color="#2ca02c",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets)
    axes[1].set_ylabel("Per-Worker Throughput (records / s)")
    axes[1].set_title("Per-Worker Write vs. Read Throughput (Under Pool Load)")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Track B: wfdb v7 FLAC Format 516 (#1090) Benchmark", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_xqrs_hr_audit(
    mimic_paired_df: pd.DataFrame,
    rhythm_hr_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot MIMIC xqrs validation scatter and cross-site SB/NSR/STach HR distributions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)

    # Panel A: MIMIC-IV-ECG xqrs HR vs machine rr_interval HR
    ref_hr = mimic_paired_df["mimic_hr_bpm"].to_numpy(dtype=np.float64)
    est_hr = mimic_paired_df["xqrs_hr_bpm"].to_numpy(dtype=np.float64)
    axes[0].scatter(ref_hr, est_hr, s=8, alpha=0.25, color="#ff7f0e", edgecolors="none")
    lo, hi = 25.0, 200.0
    axes[0].plot([lo, hi], [lo, hi], color="#222222", linestyle="--", linewidth=1.1)
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].set_xlabel("MIMIC-IV-ECG Machine HR from rr_interval (bpm)")
    axes[0].set_ylabel("wfdb.processing.xqrs HR (bpm)")
    axes[0].set_title(f"MIMIC-IV-ECG xqrs Validation (n={len(ref_hr):,})")
    axes[0].grid(True, linestyle=":", alpha=0.35)

    # Panel B: Cross-site HR median + IQR for SB, NSR, STach
    labels = ["SB", "NSR", "STach"]
    sites = [
        s
        for s in ("PTB-XL", "Chapman-Shaoxing", "Ningbo")
        if s in set(rhythm_hr_df["site"])
    ]
    x = np.arange(len(labels))
    width = 0.24
    for s_idx, site in enumerate(sites):
        sub = rhythm_hr_df[rhythm_hr_df["site"] == site].set_index("label")
        medians = [
            float(sub.loc[lb, "median_bpm"]) if lb in sub.index else np.nan
            for lb in labels
        ]
        err_lo = [
            float(sub.loc[lb, "median_bpm"] - sub.loc[lb, "p25_bpm"])
            if lb in sub.index
            else 0.0
            for lb in labels
        ]
        err_hi = [
            float(sub.loc[lb, "p75_bpm"] - sub.loc[lb, "median_bpm"])
            if lb in sub.index
            else 0.0
            for lb in labels
        ]
        offset = (s_idx - (len(sites) - 1) / 2.0) * width
        axes[1].bar(
            x + offset,
            medians,
            width=width,
            yerr=[err_lo, err_hi],
            capsize=3,
            label=site,
            color=SITE_COLORS.get(site),
            alpha=0.85,
        )

    axes[1].axhline(60.0, color="#1f77b4", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].axhline(100.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("xqrs Estimated Heart Rate (bpm, median & IQR)")
    axes[1].set_title("Cross-Hospital Heart Rate by Rhythm Label")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.35)

    fig.suptitle(
        "Phase 1 Objective Heart Rate Audit (wfdb.processing.xqrs)", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


MODEL_COLORS: dict[str, str] = {
    "xresnet1d101": "#1f77b4",
    "ecg_jepa_lp": "#ff7f0e",
    "ecg_jepa_ft": "#2ca02c",
    "ecg_jepa_ssl": "#9467bd",
}


def plot_phase2_l0_shift(
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot cross-hospital macro-AUROC shift (L0) and per-class AUROC on Chapman."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    # Panel A: Macro-AUROC across PTB-XL (fold 10), Chapman-Shaoxing (L0), Ningbo (5-cls)
    l0 = summary_df[summary_df["rung"] == "L0"].copy()
    eval_order = [
        e
        for e in ("PTB-XL (test)", "Chapman-Shaoxing", "Ningbo (5-class)")
        if e in set(l0["eval_cohort"])
    ]
    models = [
        m
        for m in ("xresnet1d101", "ecg_jepa_lp", "ecg_jepa_ft")
        if m in set(l0["model"])
    ]
    x = np.arange(len(eval_order))
    width = 0.25
    for m_idx, model_name in enumerate(models):
        sub = l0[l0["model"] == model_name].set_index("eval_cohort")
        vals = [
            float(sub.loc[ec, "macro_auroc"]) if ec in sub.index else np.nan
            for ec in eval_order
        ]
        offset = (m_idx - (len(models) - 1) / 2.0) * width
        bars = axes[0].bar(
            x + offset,
            vals,
            width=width,
            label=model_name,
            color=MODEL_COLORS.get(model_name, "#4c72b0"),
            alpha=0.88,
        )
        for bar, v in zip(bars, vals, strict=True):
            if np.isfinite(v):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.008,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(eval_order)
    axes[0].set_ylim(0.5, 1.04)
    axes[0].set_ylabel("Macro-AUROC")
    axes[0].set_title("Zero-Shot (L0) Macro-AUROC Across Hospitals")
    axes[0].legend(frameon=True, fontsize=8.5, loc="lower left")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Per-class AUROC on Chapman-Shaoxing (L0)
    chap_pc = per_class_df[
        (per_class_df["rung"] == "L0")
        & (per_class_df["eval_cohort"] == "Chapman-Shaoxing")
    ]
    classes = ["AF", "SB", "STach", "1AVB", "LBBB", "RBBB"]
    xc = np.arange(len(classes))
    for m_idx, model_name in enumerate(models):
        sub = chap_pc[chap_pc["model"] == model_name].set_index("class")
        vals = [
            float(sub.loc[c, "auroc"]) if c in sub.index else np.nan for c in classes
        ]
        offset = (m_idx - (len(models) - 1) / 2.0) * width
        axes[1].bar(
            xc + offset,
            vals,
            width=width,
            label=model_name,
            color=MODEL_COLORS.get(model_name, "#4c72b0"),
            alpha=0.88,
        )
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(classes)
    axes[1].set_ylim(0.5, 1.04)
    axes[1].set_ylabel("AUROC")
    axes[1].set_title("Chapman-Shaoxing L0 Per-Class AUROC")
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower left")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Phase 2 Source Baselines: Cross-Hospital Zero-Shot Shift", fontsize=12
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_phase2_calibration_and_site_probe(
    summary_df: pd.DataFrame,
    site_probe_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot L0 vs L1 calibration error on Chapman and 4-hospital site probe scores."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    # Panel A: Chapman-Shaoxing macro |CITL intercept| across L0 and L1 rungs
    chap = summary_df[summary_df["eval_cohort"] == "Chapman-Shaoxing"].copy()
    chap["label"] = chap["model"] + "\n" + chap["rung"]
    x = np.arange(len(chap))
    colors = [MODEL_COLORS.get(str(m), "#4c72b0") for m in chap["model"]]
    axes[0].bar(
        x,
        chap["macro_abs_cal_intercept_citl"],
        color=colors,
        alpha=0.85,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(chap["label"], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Macro |Calibration Intercept (CITL)|")
    axes[0].set_title("Chapman-Shaoxing Calibration Shift (L0 vs. L1)")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: 4-hospital linear site probe on frozen embeddings
    reps = list(site_probe_df["representation"])
    xs = np.arange(len(reps))
    w = 0.34
    axes[1].bar(
        xs - w / 2,
        site_probe_df["accuracy"],
        width=w,
        label="4-Site Accuracy",
        color="#1f77b4",
    )
    axes[1].bar(
        xs + w / 2,
        site_probe_df["macro_ovr_auroc"],
        width=w,
        label="Macro OvR AUROC",
        color="#2ca02c",
    )
    axes[1].axhline(
        0.25,
        color="#aa2222",
        linestyle="--",
        linewidth=1.0,
        label="Chance Acc (0.25)",
    )
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(reps, rotation=12, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Out-of-Fold Score (5-Fold Stratified CV)")
    axes[1].set_title("Hospital Site Probe on Frozen Embeddings (4 Sites)")
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower right")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Phase 2 Calibration Diagnostics and Embedding Site Identifiability",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _ladder_series_style(method: str) -> tuple[str, str, str, str]:
    """Return unique (color, marker, linestyle, clean_label) without color reuse."""
    m = method.lower()
    is_xr = m.startswith("xresnet")
    is_inc = m.startswith("inception")
    ls = "--" if is_xr else (":" if is_inc else "-")
    arch = "XResNet" if is_xr else ("InceptionTime" if is_inc else "JEPA")
    if "l0" in m:
        return "#4d4d4d", ("v" if is_xr else "o"), ls, f"{arch} L0"
    if "adabn_em" in m:
        return "#e69f00", "^", ls, f"{arch} L1 AdaBN+EM"
    if "adabn" in m:
        return "#f0e442", "<", ls, f"{arch} L1 AdaBN"
    if "l1_em" in m:
        return "#d55e00", "s", ls, f"{arch} L1 EM"
    if "l2_bcts" in m:
        return "#009e73", ("^" if is_xr else "D"), ls, f"{arch} L2 BCTS"
    if "l3_linear" in m:
        return "#0072b2", ("P" if is_xr else "o"), ls, f"{arch} L3 Linear"
    if "arm_b" in m:
        return "#cc79a7", "X", ls, f"{arch} L4 Arm B"
    if "arm_s" in m:
        return "#b2182b", "o", ls, f"{arch} L4 Arm S"
    if "l5_full_ft" in m:
        return "#8c510a", ("D" if is_xr else "*"), ls, f"{arch} L5 Full FT"
    return "#333333", "o", ls, method


def plot_reliability_grid(
    y_true: np.ndarray,
    logits_by_rung: Mapping[str, np.ndarray],
    class_names: Sequence[str],
    output_path: str | Path,
    *,
    mask: np.ndarray | None = None,
    n_bins: int = 10,
    title: str = "Calibration Reliability Diagrams by Class",
) -> Path:
    """Plot a 2x3 Van Calster reliability grid with merged-tie bins and density rugs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true, dtype=np.float64)
    n_classes = len(class_names)
    ncols = 3
    nrows = int(np.ceil(n_classes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 4.6 * nrows), dpi=200)
    axes_flat = np.asarray(axes).reshape(-1)
    palette = ["#b2182b", "#d55e00", "#009e73", "#0072b2", "#8c510a"]
    legend_added = False

    rung_items = list(logits_by_rung.items())
    for c_idx, cls in enumerate(class_names):
        ax = axes_flat[c_idx]
        ax.plot([0, 1], [0, 1], color="#333333", linestyle="--", linewidth=1.0)
        vm = (
            np.isfinite(y[:, c_idx])
            if mask is None
            else (np.asarray(mask[:, c_idx], dtype=bool) & np.isfinite(y[:, c_idx]))
        )
        if not np.any(vm):
            ax.text(0.5, 0.5, "Masked", ha="center", va="center", fontsize=11)
            ax.set_title(cls, fontweight="bold")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            continue

        yc = y[vm, c_idx]
        prev = float(np.mean(yc))
        badge_lines = [f"prev={100.0 * prev:.1f}% (n={int(yc.size):,})"]

        # Subtle bottom histogram for the final (best adapted) rung
        _last_name, last_logits = rung_items[-1]
        last_p = sigmoid_stable(np.asarray(last_logits, dtype=np.float64)[vm, c_idx])
        ax_hist = ax.twinx()
        ax_hist.hist(
            last_p,
            bins=np.linspace(0.0, 1.0, 21),
            color="#0072b2",
            alpha=0.14,
            edgecolor="none",
        )
        ax_hist.set_ylim(0, max(1.0, float(yc.size) * 3.8))
        ax_hist.set_yticks([])
        for sp in ("top", "right"):
            ax_hist.spines[sp].set_visible(False)

        for r_idx, (rung_name, logits) in enumerate(rung_items):
            zc = np.asarray(logits, dtype=np.float64)[vm, c_idx]
            pc = sigmoid_stable(zc)
            bins_df = compute_reliability_bins(
                yc, pc, n_bins=n_bins, strategy="quantile", merge_ties=True
            )
            if bins_df.empty:
                continue
            x_val = bins_df["mean_pred"].to_numpy(dtype=np.float64)
            y_val = bins_df["obs_rate"].to_numpy(dtype=np.float64)
            yerr_lo = np.maximum(
                0.0, y_val - bins_df["ci_low"].to_numpy(dtype=np.float64)
            )
            yerr_hi = np.maximum(
                0.0, bins_df["ci_high"].to_numpy(dtype=np.float64) - y_val
            )
            ax.errorbar(
                x_val,
                y_val,
                yerr=[yerr_lo, yerr_hi],
                fmt="-o",
                markersize=4.0,
                linewidth=1.5,
                capsize=2.2,
                color=palette[r_idx % len(palette)],
                label=rung_name,
                alpha=0.92,
                zorder=5 + r_idx,
            )
            if r_idx in (0, len(rung_items) - 1):
                ece_v, _ = compute_ece_and_ace(yc, pc)
                citl_v = compute_van_calster_calibration(yc, zc).citl_intercept
                short = rung_name.split()[0]
                badge_lines.append(f"{short}: ECE={ece_v:.3f}, CITL={citl_v:+.2f}")

        ax.text(
            0.97,
            0.05,
            "\n".join(badge_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "#cccccc",
            },
            zorder=15,
        )
        ax.set_title(cls, fontweight="bold")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Observed Prevalence")
        ax.grid(True, linestyle=":", alpha=0.35)
        if not legend_added:
            ax.legend(frameon=True, fontsize=7.8, loc="upper left")
            legend_added = True

    for extra_ax in axes_flat[n_classes:]:
        extra_ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_adaptation_ladder(
    ladder_summary_df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = "Label-Budgeted Adaptation Ladder (L0 to L5)",
) -> Path:
    """Plot 3-panel Macro-AUROC (auto-zoomed), |CITL|, and |Slope - 1| vs. budget N."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    budget_order = ["0", "256", "1024", "pool"]
    budget_pos = {b: i for i, b in enumerate(budget_order)}
    df = ladder_summary_df.copy()
    df["budget_key"] = df["budget"].astype(str)
    has_slope = "macro_abs_slope_err_mean" in df.columns

    ncols = 3 if has_slope else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 5.2), dpi=200)
    axes_list = list(np.asarray(axes).reshape(-1))
    series_list = sorted(df["method"].unique().tolist())

    panels = [
        (
            axes_list[0],
            "macro_auroc_mean",
            "macro_auroc_sd",
            "Macro-AUROC (mean +/- SD)",
            "A. Discrimination (Zoomed Band)",
            True,
        ),
        (
            axes_list[1],
            "macro_abs_citl_mean",
            "macro_abs_citl_sd",
            "Macro |Calibration Intercept (CITL)|",
            "B. Calibration Intercept Shift",
            False,
        ),
    ]
    if has_slope:
        panels.append(
            (
                axes_list[2],
                "macro_abs_slope_err_mean",
                "macro_abs_slope_err_sd",
                "Macro |Calibration Slope - 1|",
                "C. Calibration Slope Error",
                False,
            )
        )

    # Smart zoom floor on AUROC so a single low Arm B@256 outlier never crushes 13 series
    auroc_vals = df["macro_auroc_mean"].dropna().to_numpy(dtype=np.float64)
    auroc_floor = None
    if auroc_vals.size >= 4:
        p15 = float(np.percentile(auroc_vals, 15))
        if float(np.min(auroc_vals)) < p15 - 0.03:
            auroc_floor = max(0.0, p15 - 0.015)

    n_series = max(1, len(series_list))
    for ax, mean_col, std_col, ylabel, panel_title, is_auroc in panels:
        offscale_notes: list[str] = []
        for s_idx, method in enumerate(series_list):
            sub = df[df["method"] == method].copy()
            sub["x"] = sub["budget_key"].map(budget_pos)
            sub = sub.dropna(subset=["x"]).sort_values("x")
            if sub.empty:
                continue
            color, marker, ls, clean_lbl = _ladder_series_style(method)
            is_xr = method.lower().startswith("xresnet")
            jitter = (s_idx - (n_series - 1) / 2.0) * 0.022
            xs = sub["x"].to_numpy(dtype=np.float64) + jitter
            ys = sub[mean_col].to_numpy(dtype=np.float64)
            es = (
                sub[std_col].fillna(0.0).to_numpy(dtype=np.float64)
                if std_col in sub.columns
                else np.zeros_like(ys)
            )
            if is_auroc and auroc_floor is not None:
                for xv, yv in zip(xs, ys, strict=True):
                    if yv < auroc_floor:
                        offscale_notes.append(f"{clean_lbl} @ N=256: {yv:.3f}")
                        ax.annotate(
                            f"{clean_lbl}\n({yv:.3f})",
                            xy=(xv, auroc_floor + 0.0005),
                            xytext=(xv + 0.12, auroc_floor + 0.0055),
                            fontsize=7.2,
                            color=color,
                            fontweight="bold",
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1},
                        )
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                marker=marker,
                markerfacecolor=("white" if is_xr else color),
                markeredgewidth=1.2,
                linestyle=ls,
                linewidth=1.6,
                markersize=5.2,
                capsize=2.3,
                color=color,
                label=clean_lbl,
                alpha=0.92,
            )
        if is_auroc and auroc_floor is not None:
            ax.set_ylim(auroc_floor, min(1.001, float(np.max(auroc_vals)) + 0.006))
        ax.set_xticks(range(len(budget_order)))
        ax.set_xticklabels(["N=0\n(L0/L1)", "N=256", "N=1024", "N=pool"])
        ax.set_xlabel("Target Label Budget (Categorical Scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=min(5, max(1, len(labels))),
        frameon=True,
        fontsize=7.8,
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.94))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_decision_curves(
    dca_df: pd.DataFrame,
    output_path: str | Path,
    *,
    cohort: str,
    title: str | None = None,
) -> Path:
    """Plot 3-panel Vickers & Elkin Decision Curve Analysis (Macro-6, SB, AF)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = dca_df[dca_df["cohort"] == cohort].copy()
    focus_methods = [
        ("JEPA L0 (N=0)", "#4d4d4d", "--"),
        ("JEPA L1 EM (N=0)", "#d55e00", "-."),
        ("JEPA L2 BCTS (N=256)", "#009e73", "-"),
        ("JEPA L3 Lin (pool)", "#0072b2", "-"),
        ("JEPA L4 Arm S (pool)", "#b2182b", "-"),
        ("JEPA L5 Full FT (pool)", "#8c510a", ":"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    for ax, (cls_key, panel_title) in zip(
        axes,
        [
            ("MACRO_6", "A. Macro 6-Class Mean Net Benefit"),
            ("SB", "B. Sinus Bradycardia (SB)"),
            ("AF", "C. Atrial Fibrillation (AF)"),
        ],
        strict=True,
    ):
        cdf = sub[sub["class"] == cls_key]
        if cdf.empty:
            ax.set_visible(False)
            continue
        pts = sorted(cdf["threshold_pt"].unique())
        first_m = cdf[cdf["method"] == cdf["method"].iloc[0]].sort_values(
            "threshold_pt"
        )
        ax.plot(
            first_m["threshold_pt"],
            first_m["net_benefit_treat_all"],
            color="#888888",
            linestyle=":",
            linewidth=1.3,
            label="Treat All",
        )
        ax.axhline(
            0.0, color="#222222", linestyle="-", linewidth=0.9, label="Treat None"
        )
        has_ci = {
            "net_benefit_ci95_low",
            "net_benefit_ci95_high",
        }.issubset(cdf.columns)
        for m_lbl, col, ls in focus_methods:
            mdf = cdf[cdf["method"] == m_lbl].sort_values("threshold_pt")
            if mdf.empty:
                continue
            ax.plot(
                mdf["threshold_pt"],
                mdf["net_benefit_model"],
                color=col,
                linestyle=ls,
                linewidth=1.9,
                marker="o",
                markersize=3.2,
                label=m_lbl,
            )
            if has_ci and m_lbl in {
                "JEPA L0 (N=0)",
                "JEPA L2 BCTS (N=256)",
                "JEPA L4 Arm S (pool)",
            }:
                ax.fill_between(
                    mdf["threshold_pt"],
                    mdf["net_benefit_ci95_low"],
                    mdf["net_benefit_ci95_high"],
                    color=col,
                    alpha=0.12,
                    linewidth=0.0,
                )
        max_col = "net_benefit_ci95_high" if has_ci else "net_benefit_model"
        max_nb = float(cdf[max_col].max())
        ax.set_xlim(min(pts) - 0.01, max(pts) + 0.01)
        ax.set_ylim(-0.02, max(0.05, max_nb * 1.15))
        ax.set_xlabel("Clinical Threshold Probability ($p_t$)")
        ax.set_ylabel("Net Benefit")
        ax.set_title(panel_title, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.38)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        frameon=True,
        fontsize=8.2,
    )
    fig.suptitle(
        title or f"Decision Curve Analysis (Vickers & Elkin Net Benefit): {cohort}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_subgroup_fairness(
    fairness_df: pd.DataFrame,
    output_path: str | Path,
    *,
    cohort: str,
    title: str | None = None,
) -> Path:
    """Plot Sex and Age-Band Macro-AUROC and |CITL| equity comparison."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = fairness_df[fairness_df["cohort"] == cohort].copy()
    methods = [
        ("JEPA L0 (N=0)", "#4d4d4d"),
        ("JEPA L2 BCTS (N=256)", "#009e73"),
        ("JEPA L3 Lin (pool)", "#0072b2"),
        ("JEPA L4 Arm S (pool)", "#b2182b"),
        ("JEPA L5 Full FT (pool)", "#8c510a"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.2), dpi=200)
    for row_idx, (axis_key, order, row_label) in enumerate(
        [
            ("sex", ["Male", "Female"], "Sex"),
            ("age_band", ["<50", "50-69", ">=70"], "Age Band (Years)"),
        ]
    ):
        adf = sub[(sub["subgroup_axis"] == axis_key) & (sub["subgroup"].isin(order))]
        x = np.arange(len(order), dtype=np.float64)
        w = 0.15
        for col_idx, (metric_col, ylabel, p_suffix) in enumerate(
            [
                ("macro_auroc", "Macro-AUROC (95% CI)", "Discrimination"),
                ("macro_abs_citl", "Macro |CITL| (Point Est.)", "Calibration Shift"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            lo_col = f"{metric_col}_ci95_low"
            hi_col = f"{metric_col}_ci95_high"
            has_ci = (
                metric_col == "macro_auroc"
                and lo_col in adf.columns
                and hi_col in adf.columns
            )
            for m_idx, (m_lbl, col) in enumerate(methods):
                mdf = adf[adf["method"] == m_lbl].set_index("subgroup")
                vals = np.asarray(
                    [
                        float(mdf.loc[g, metric_col]) if g in mdf.index else np.nan
                        for g in order
                    ],
                    dtype=np.float64,
                )
                yerr = None
                if has_ci:
                    lo_v = np.asarray(
                        [
                            float(mdf.loc[g, lo_col]) if g in mdf.index else np.nan
                            for g in order
                        ],
                        dtype=np.float64,
                    )
                    hi_v = np.asarray(
                        [
                            float(mdf.loc[g, hi_col]) if g in mdf.index else np.nan
                            for g in order
                        ],
                        dtype=np.float64,
                    )
                    err_lo = np.where(
                        np.isfinite(vals) & np.isfinite(lo_v),
                        np.maximum(0.0, vals - lo_v),
                        0.0,
                    )
                    err_hi = np.where(
                        np.isfinite(vals) & np.isfinite(hi_v),
                        np.maximum(0.0, hi_v - vals),
                        0.0,
                    )
                    yerr = np.vstack([err_lo, err_hi])
                offset = (m_idx - (len(methods) - 1) / 2.0) * w
                ax.bar(
                    x + offset,
                    vals,
                    width=w * 0.92,
                    yerr=yerr,
                    capsize=2.0 if yerr is not None else 0.0,
                    error_kw={"elinewidth": 0.9, "ecolor": "#222222", "alpha": 0.85},
                    color=col,
                    label=m_lbl,
                    alpha=0.9,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(order)
            ax.set_xlabel(row_label)
            ax.set_ylabel(ylabel)
            if metric_col == "macro_auroc":
                valid_v = adf[lo_col if has_ci else metric_col].dropna()
                if not valid_v.empty:
                    ax.set_ylim(max(0.80, float(valid_v.min()) - 0.015), 1.005)
            ax.set_title(f"{row_label}: {p_suffix}", fontweight="bold")
            ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        fontsize=8.2,
    )
    fig.suptitle(
        title or f"Demographic Subgroup Fairness and Calibration Audit: {cohort}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fair_l5_ablation(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    *,
    cohort: str = "Chapman-Shaoxing",
    title: str | None = None,
) -> Path:
    """Plot Fair L5 (85/15 internal ES + LR/WD sweep + BCTS) vs L4 Arm S and L3."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = summary_df[summary_df["eval_cohort"] == cohort].copy()
    order = [
        ("ecg_jepa_L3_linear", "JEPA L3\nLinear", "#0072b2"),
        ("ecg_jepa_L4_arm_S_fixed", "JEPA L4\nArm S", "#b2182b"),
        ("ecg_jepa_L4_arm_S_es_bcts", "JEPA L4\nES+BCTS", "#e41a1c"),
        ("ecg_jepa_L5_fixed_8ep", "JEPA L5\nFixed 8ep", "#8c510a"),
        ("ecg_jepa_L5_fair_es", "JEPA L5\nFair ES", "#bf812d"),
        ("ecg_jepa_L5_fair_es_bcts", "JEPA L5\nES+BCTS", "#dfc27d"),
        ("xresnet_L5_fair_es_bcts", "XResNet L5\nES+BCTS", "#35978f"),
    ]
    sub_idx = sub.set_index("method")
    present = [(k, lbl, c) for k, lbl, c in order if k in sub_idx.index]
    x = np.arange(len(present), dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)
    for ax, col_name, ylabel, ptitle in [
        (axes[0], "macro_auroc_mean", "Macro-AUROC", "A. Discrimination"),
        (axes[1], "macro_abs_citl_mean", "Macro |CITL|", "B. Calibration Intercept"),
        (
            axes[2],
            "macro_abs_slope_err_mean",
            "Macro |Slope - 1|",
            "C. Calibration Slope Error",
        ),
    ]:
        vals = [float(sub_idx.loc[k, col_name]) for k, _, _ in present]
        bars = ax.bar(x, vals, color=[c for _, _, c in present], alpha=0.92, width=0.62)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v,
                f"{v:.4f}" if "auroc" in col_name else f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )
        if "auroc" in col_name:
            ax.set_ylim(max(0.95, min(vals) - 0.008), min(1.001, max(vals) + 0.005))
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        title
        or f"Budget-Matched Fair L5 Full FT Ablation (Internal 85/15 ES + BCTS): {cohort}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_track_b_codec_comparison(
    codec_summary_df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = "Track B: WFDB FLAC 516 vs. Format 16, 212, gzip, zstd, and FLAC Levels",
) -> Path:
    """Plot compression ratio and warm vs. cold-cache decode latency across codecs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    codec_order = [
        ("wfdb_16", "WFDB 16\n(raw)"),
        ("wfdb_212", "WFDB 212\n(12-bit)"),
        ("wfdb_16_gzip_l6", "16+gzip\n(L6)"),
        ("wfdb_16_zstd_l3", "16+zstd\n(L3)"),
        ("wfdb_flac_516", "WFDB 516\n(FLAC)"),
        ("flac_level_0.00", "FLAC\nlvl 0.0"),
        ("flac_level_0.50", "FLAC\nlvl 0.5"),
        ("flac_level_1.00", "FLAC\nlvl 1.0"),
    ]
    present = [
        (k, lbl)
        for k, lbl in codec_order
        if k in set(codec_summary_df["codec"].astype(str))
    ]
    x = np.arange(len(present), dtype=np.float64)
    w = 0.36
    datasets = [("PTB-XL", "#1f77b4"), ("MIMIC-IV-ECG", "#ff7f0e")]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), dpi=200)
    # Panel A: Lossless compression ratio
    w212_idx: int | None = None
    w212_ptb_exact: float | None = None
    w212_mim_exact: float | None = None
    for d_idx, (ds, col) in enumerate(datasets):
        sub = codec_summary_df[codec_summary_df["dataset"] == ds].set_index("codec")
        vals = [
            float(sub.loc[k, "overall_ratio"]) if k in sub.index else np.nan
            for k, _ in present
        ]
        exact_pcts = [
            float(sub.loc[k, "bit_mask_exact_pct"]) if k in sub.index else 0.0
            for k, _ in present
        ]
        offset = (d_idx - 0.5) * w
        bars = axes[0].bar(
            x + offset, vals, width=w * 0.92, color=col, label=ds, alpha=0.9
        )
        for idx_k, (bar, v, ex) in enumerate(zip(bars, vals, exact_pcts, strict=True)):
            codec_key = present[idx_k][0]
            if codec_key == "wfdb_212":
                w212_idx = idx_k
                if ds == "PTB-XL":
                    w212_ptb_exact = ex
                else:
                    w212_mim_exact = ex
            if ex < 100.0:
                bar.set_hatch("///")
                bar.set_edgecolor("#7f1d1d")
                bar.set_linewidth(0.8)
            if np.isfinite(v):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.06,
                    f"{v:.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold" if codec_key == "wfdb_flac_516" else "normal",
                )
    if w212_idx is not None and w212_ptb_exact is not None and w212_ptb_exact < 99.9:
        ov_ptb = 100.0 - w212_ptb_exact
        ov_mim = (100.0 - w212_mim_exact) if w212_mim_exact is not None else 0.0
        axes[0].annotate(
            f"12-bit overflow (ValueError)\nPTB-XL: {ov_ptb:.1f}% rejected\nMIMIC: {ov_mim:.1f}% rejected",
            xy=(w212_idx - w / 2.0, 1.62),
            xytext=(w212_idx - 0.15, 2.88),
            fontsize=7.6,
            color="#991b1b",
            fontweight="bold",
            ha="center",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#fef2f2",
                "edgecolor": "#dc2626",
                "linewidth": 0.9,
            },
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
        )
    axes[0].set_ylim(0.0, 4.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
    axes[0].set_ylabel("Overall Compression Ratio (higher = smaller)")
    axes[0].set_title("A. Storage Compression Ratio and Exactness", fontweight="bold")
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Warm vs Cold-cache median decode latency on MIMIC-IV-ECG
    mim = codec_summary_df[codec_summary_df["dataset"] == "MIMIC-IV-ECG"].set_index(
        "codec"
    )
    warm_v = [
        float(mim.loc[k, "warm_read_p50_ms"]) if k in mim.index else np.nan
        for k, _ in present
    ]
    cold_v = [
        float(mim.loc[k, "cold_read_p50_ms"]) if k in mim.index else np.nan
        for k, _ in present
    ]
    axes[1].bar(
        x - w / 2, warm_v, width=w * 0.92, color="#0072b2", label="Warm-cache p50 (ms)"
    )
    cold_bars = axes[1].bar(
        x + w / 2,
        cold_v,
        width=w * 0.92,
        color="#d55e00",
        label="Cold-cache p50 (POSIX_FADV_DONTNEED)",
    )
    for bar, cv in zip(cold_bars, cold_v, strict=True):
        if np.isfinite(cv):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                cv + 0.06,
                f"{cv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#9a3412",
            )
    axes[1].set_ylim(0.0, max(4.65, float(np.nanmax(cold_v)) * 1.18))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
    axes[1].set_ylabel("Per-Record Decode Latency (ms)")
    axes[1].set_title(
        "B. Warm vs. Cold-Cache Decode Latency (MIMIC-IV-ECG)", fontweight="bold"
    )
    axes[1].legend(frameon=True, fontsize=8.2, loc="upper left")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sb_hr_zone_decomposition(
    decomp_df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = "Sinus Bradycardia Error Decomposition by Physiological xqrs HR Zone",
) -> Path:
    """Plot SB sensitivity and false-negative share across xqrs HR zones by rung."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    methods = list(dict.fromkeys(decomp_df["method"].astype(str).tolist()))
    zones = [
        ("deep_brady_lt_50", "< 50 bpm (Deep Bradycardia)", "#1f77b4"),
        ("policy_zone_50_to_60", "50 to 60 bpm (Policy Shift Zone)", "#d62728"),
        ("norm_or_tachy_ge_60", ">= 60 bpm (Norm / Tachy)", "#7f7f7f"),
    ]
    x = np.arange(len(methods), dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=180)

    # Panel A: SB sensitivity in < 50 bpm vs. 50 to 60 bpm disagreement zone
    width = 0.36
    for z_idx, (z_key, z_lbl, color) in enumerate(zones[:2]):
        vals = []
        for m in methods:
            sub = decomp_df[
                (decomp_df["method"] == m) & (decomp_df["hr_zone"] == z_key)
            ]
            vals.append(
                float(sub["sensitivity"].iloc[0]) if not sub.empty else float("nan")
            )
        offset = (z_idx - 0.5) * width
        bars = axes[0].bar(
            x + offset,
            np.nan_to_num(vals, nan=0.0),
            width=width,
            label=z_lbl,
            color=color,
            alpha=0.88,
        )
        for bar, v in zip(bars, vals, strict=True):
            if np.isfinite(v):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(1.03, v + 0.02),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.0, 1.12)
    axes[0].set_ylabel("SB Sensitivity (Recall at p >= 0.5)")
    axes[0].set_title("A. SB Sensitivity by Physiological HR Zone")
    axes[0].legend(frameon=True, fontsize=8, loc="lower right")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Stacked false-negative counts by HR zone
    bottom = np.zeros(len(methods), dtype=np.float64)
    for z_key, z_lbl, color in zones:
        counts = np.zeros(len(methods), dtype=np.float64)
        for m_idx, m in enumerate(methods):
            sub = decomp_df[
                (decomp_df["method"] == m) & (decomp_df["hr_zone"] == z_key)
            ]
            if not sub.empty:
                counts[m_idx] = float(sub["fn_count"].iloc[0])
        axes[1].bar(
            x,
            counts,
            bottom=bottom,
            width=0.55,
            label=z_lbl,
            color=color,
            alpha=0.88,
        )
        bottom += counts
    for m_idx, total_fn in enumerate(bottom):
        axes[1].text(
            x[m_idx],
            total_fn + max(1.0, float(np.max(bottom)) * 0.02),
            f"{round(float(total_fn))}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("SB False Negatives (count)")
    axes[1].set_title("B. SB False Negatives Partitioned by HR Zone")
    axes[1].legend(frameon=True, fontsize=8, loc="upper right")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_multiseed_3arch_summary(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = (
        "Phase 5B Multi-Seed Source Training (S=3 Seeds) Across 3 Model Families"
    ),
) -> Path:
    """Plot 3-seed mean +/- SD across ECG-JEPA, XResNet1D101, and InceptionTime1D."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    families = [
        ("ecg_jepa", "ECG-JEPA (85.4M, SSL-seen China)", "#0072b2"),
        ("xresnet1d101", "XResNet1D101 (33.0M, SSL-unseen)", "#e69f00"),
        ("inceptiontime1d", "InceptionTime1D (0.92M, SSL-unseen)", "#009e73"),
    ]

    def _lookup(
        cohort: str, fam: str, method_suffix: str, budget: str, col: str
    ) -> float:
        sub = summary_df[
            (summary_df["eval_cohort"] == cohort)
            & (summary_df["model_family"] == fam)
            & (summary_df["method"] == f"{fam}_{method_suffix}")
            & (summary_df["budget"].astype(str) == budget)
        ]
        if sub.empty:
            return float("nan")
        return float(sub[col].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    w = 0.25

    # Panel A: Zero-shot L0 AUROC across PTB-XL test, Chapman L0, Ningbo L0
    cohorts_a = [
        ("PTB-XL (test)", "PTB-XL\n(Internal Test)"),
        ("Chapman-Shaoxing", "Chapman\n(L0 Zero-Shot)"),
        ("Ningbo", "Ningbo\n(L0 Zero-Shot)"),
    ]
    xa = np.arange(len(cohorts_a), dtype=np.float64)
    for f_idx, (fam, lbl, color) in enumerate(families):
        means = [_lookup(c, fam, "L0", "0", "macro_auroc_mean") for c, _ in cohorts_a]
        sds = [_lookup(c, fam, "L0", "0", "macro_auroc_sd") for c, _ in cohorts_a]
        off = (f_idx - 1.0) * w
        bars = axes[0].bar(
            xa + off,
            means,
            yerr=sds,
            capsize=3,
            width=w * 0.92,
            color=color,
            label=lbl,
            alpha=0.9,
        )
        for bar, m_val, s_val in zip(bars, means, sds, strict=True):
            if np.isfinite(m_val):
                top = m_val + (s_val if np.isfinite(s_val) else 0.0)
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top + 0.0012,
                    f"{m_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                )
    axes[0].set_ylim(0.945, 0.998)
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([lbl for _, lbl in cohorts_a], fontsize=8.5)
    axes[0].set_ylabel("Macro-AUROC (3-Seed Mean +/- SD)")
    axes[0].set_title("A. Source & Zero-Shot Transfer (L0)", fontweight="bold")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Universal L2 BCTS calibration rescue (|CITL|) across all 3 families
    stages_b = [
        ("Chapman-Shaoxing", "L0", "0", "Chapman\nL0"),
        ("Chapman-Shaoxing", "L2_bcts", "256", "Chapman\nL2 (256)"),
        ("Chapman-Shaoxing", "L3_linear", "pool", "Chapman\nL3 (pool)"),
        ("Ningbo", "L0", "0", "Ningbo\nL0"),
        ("Ningbo", "L2_bcts", "256", "Ningbo\nL2 (256)"),
        ("Ningbo", "L3_linear", "pool", "Ningbo\nL3 (pool)"),
    ]
    xb = np.arange(len(stages_b), dtype=np.float64)
    for f_idx, (fam, lbl, color) in enumerate(families):
        means = [
            _lookup(c, fam, suf, bud, "macro_abs_citl_mean")
            for c, suf, bud, _ in stages_b
        ]
        sds = [
            _lookup(c, fam, suf, bud, "macro_abs_citl_sd")
            for c, suf, bud, _ in stages_b
        ]
        off = (f_idx - 1.0) * w
        axes[1].bar(
            xb + off,
            means,
            yerr=sds,
            capsize=2.5,
            width=w * 0.92,
            color=color,
            label=lbl,
            alpha=0.9,
        )
    axes[1].set_ylim(0.0, 3.35)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, _, _, lbl in stages_b], fontsize=7.8)
    axes[1].set_ylabel("Macro |CITL| (lower = better)")
    axes[1].set_title("B. Universal Calibration Rescue (3 Seeds)", fontweight="bold")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel C: Adapted target AUROC at N=pool across Chapman & Ningbo
    targets_c = [
        ("Chapman-Shaoxing", "Chapman\n(N=pool)"),
        ("Ningbo", "Ningbo\n(N=pool)"),
    ]
    xc = np.arange(len(targets_c), dtype=np.float64)
    bars_spec_c = [
        ("ecg_jepa", "L4_arm_S", "ECG-JEPA L4 Arm S", "#b2182b"),
        ("ecg_jepa", "L3_linear", "ECG-JEPA L3 Linear", "#0072b2"),
        ("xresnet1d101", "L3_linear", "XResNet1D101 L3 (unseen)", "#e69f00"),
        ("inceptiontime1d", "L3_linear", "InceptionTime1D L3 (unseen)", "#009e73"),
    ]
    wc = 0.19
    for b_idx, (fam, suf, lbl, color) in enumerate(bars_spec_c):
        means = [_lookup(c, fam, suf, "pool", "macro_auroc_mean") for c, _ in targets_c]
        sds = [_lookup(c, fam, suf, "pool", "macro_auroc_sd") for c, _ in targets_c]
        off = (b_idx - 1.5) * wc
        bars = axes[2].bar(
            xc + off,
            means,
            yerr=sds,
            capsize=3,
            width=wc * 0.92,
            color=color,
            label=lbl,
            alpha=0.92,
        )
        for bar, m_val, s_val in zip(bars, means, sds, strict=True):
            if np.isfinite(m_val):
                top = m_val + (s_val if np.isfinite(s_val) else 0.0)
                axes[2].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top + 0.0007,
                    f"{m_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                )
    axes[2].set_ylim(0.972, 0.999)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([lbl for _, lbl in targets_c], fontsize=8.5)
    axes[2].set_ylabel("Macro-AUROC (3-Seed Mean +/- SD)")
    axes[2].set_title("C. Target Adaptation Across Families", fontweight="bold")
    axes[2].legend(frameon=True, fontsize=7.4, loc="lower right")
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.35, -0.02),
        ncol=3,
        frameon=True,
        fontsize=8.2,
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


__all__ = [
    "MODEL_COLORS",
    "SITE_COLORS",
    "plot_adaptation_ladder",
    "plot_decision_curves",
    "plot_fair_l5_ablation",
    "plot_flac_benchmark",
    "plot_multiseed_3arch_summary",
    "plot_phase2_calibration_and_site_probe",
    "plot_phase2_l0_shift",
    "plot_reliability_grid",
    "plot_sb_hr_zone_decomposition",
    "plot_subgroup_fairness",
    "plot_track_b_codec_comparison",
    "plot_welch_psd_by_site",
    "plot_xqrs_hr_audit",
]

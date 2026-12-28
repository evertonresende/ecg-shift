"""Publication-ready matplotlib figures for Phase 1 storage and shift diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_shift.evaluation.metrics import sigmoid_stable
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
    """Plot a 2x3 reliability diagram grid comparing rungs with 95% Wilson CIs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true, dtype=np.float64)
    n_classes = len(class_names)
    ncols = 3
    nrows = int(np.ceil(n_classes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.0, 4.3 * nrows), dpi=180)
    axes_flat = np.asarray(axes).reshape(-1)
    palette = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
    legend_added = False

    for c_idx, cls in enumerate(class_names):
        ax = axes_flat[c_idx]
        ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.0)
        vm = (
            np.isfinite(y[:, c_idx])
            if mask is None
            else (np.asarray(mask[:, c_idx], dtype=bool) & np.isfinite(y[:, c_idx]))
        )
        if not np.any(vm):
            ax.text(0.5, 0.5, "Masked", ha="center", va="center", fontsize=11)
            ax.set_title(cls)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            continue

        yc = y[vm, c_idx]
        for r_idx, (rung_name, logits) in enumerate(logits_by_rung.items()):
            pc = sigmoid_stable(np.asarray(logits, dtype=np.float64)[vm, c_idx])
            bins_df = compute_reliability_bins(
                yc, pc, n_bins=n_bins, strategy="quantile"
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
                markersize=3.5,
                linewidth=1.4,
                capsize=2.0,
                color=palette[r_idx % len(palette)],
                label=rung_name,
                alpha=0.88,
            )
        ax.set_title(cls)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Observed Prevalence")
        ax.grid(True, linestyle=":", alpha=0.35)
        if not legend_added:
            ax.legend(frameon=True, fontsize=8, loc="upper left")
            legend_added = True

    for extra_ax in axes_flat[n_classes:]:
        extra_ax.axis("off")

    fig.suptitle(title, fontsize=12.5)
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
    """Plot Macro-AUROC and |CITL| calibration error vs. target label budget N."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    budget_order = ["0", "256", "1024", "pool"]
    budget_pos = {b: i for i, b in enumerate(budget_order)}
    df = ladder_summary_df.copy()
    df["budget_key"] = df["budget"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
    series_list = sorted(df["method"].unique().tolist())
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    linestyles = ["-", "--", "-.", ":"]

    for ax, mean_col, std_col, ylabel, panel_title in [
        (
            axes[0],
            "macro_auroc_mean",
            "macro_auroc_sd",
            "Macro-AUROC (mean +/- SD)",
            "A. Discrimination vs. Target Label Budget",
        ),
        (
            axes[1],
            "macro_abs_citl_mean",
            "macro_abs_citl_sd",
            "Macro |Calibration Intercept (CITL)|",
            "B. Calibration Shift vs. Target Label Budget",
        ),
    ]:
        n_series = max(1, len(series_list))
        for s_idx, method in enumerate(series_list):
            sub = df[df["method"] == method].copy()
            sub["x"] = sub["budget_key"].map(budget_pos)
            sub = sub.dropna(subset=["x"]).sort_values("x")
            if sub.empty:
                continue
            jitter = (s_idx - (n_series - 1) / 2.0) * 0.025
            xs = sub["x"].to_numpy(dtype=np.float64) + jitter
            ys = sub[mean_col].to_numpy(dtype=np.float64)
            es = (
                sub[std_col].fillna(0.0).to_numpy(dtype=np.float64)
                if std_col in sub.columns
                else np.zeros_like(ys)
            )
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                marker=markers[s_idx % len(markers)],
                linestyle=linestyles[(s_idx // len(colors)) % len(linestyles)],
                linewidth=1.5,
                markersize=5,
                capsize=2.5,
                color=colors[s_idx % len(colors)],
                label=method,
            )
        ax.set_xticks(range(len(budget_order)))
        ax.set_xticklabels(["N=0\n(L0/L1)", "N=256", "N=1024", "N=pool"])
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(4, max(1, len(labels))),
        frameon=True,
        fontsize=8,
    )
    fig.suptitle(title, fontsize=12.5)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.95))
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


__all__ = [
    "MODEL_COLORS",
    "SITE_COLORS",
    "plot_adaptation_ladder",
    "plot_flac_benchmark",
    "plot_phase2_calibration_and_site_probe",
    "plot_phase2_l0_shift",
    "plot_reliability_grid",
    "plot_sb_hr_zone_decomposition",
    "plot_welch_psd_by_site",
    "plot_xqrs_hr_audit",
]

"""Evaluation metrics, diagnostics, and plotting utilities."""

from ecg_shift.evaluation.diagnostics import (
    DEFAULT_XQRS_LEAD_PRIORITY,
    PsdRecordMetrics,
    XqrsHeartRateResult,
    compute_welch_psd_spectrum,
    estimate_hr_xqrs,
    evaluate_xqrs_vs_mimic_rr,
    summarize_flac_benchmark,
    summarize_hr_by_rhythm_label,
    summarize_psd_by_site,
)
from ecg_shift.evaluation.plots import (
    SITE_COLORS,
    plot_flac_benchmark,
    plot_welch_psd_by_site,
    plot_xqrs_hr_audit,
)

__all__ = [
    "DEFAULT_XQRS_LEAD_PRIORITY",
    "SITE_COLORS",
    "PsdRecordMetrics",
    "XqrsHeartRateResult",
    "compute_welch_psd_spectrum",
    "estimate_hr_xqrs",
    "evaluate_xqrs_vs_mimic_rr",
    "plot_flac_benchmark",
    "plot_welch_psd_by_site",
    "plot_xqrs_hr_audit",
    "summarize_flac_benchmark",
    "summarize_hr_by_rhythm_label",
    "summarize_psd_by_site",
]

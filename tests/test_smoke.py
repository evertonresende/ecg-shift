"""Smoke tests for package setup, constants, and wfdb FLAC format 516."""

from pathlib import Path

import numpy as np
import wfdb

import ecg_shift
from ecg_shift.constants import (
    CANONICAL_12_LEADS,
    DEFAULT_SAMPLING_RATE_HZ,
    DESCRIPTIVE_CLASSES,
    INDEPENDENT_8_LEADS,
    PRIMARY_CLASSES,
)


def test_package_import_and_exports() -> None:
    """Verify top-level package exports and version."""
    assert ecg_shift.__version__ == "0.1.0"
    assert ecg_shift.CANONICAL_12_LEADS == CANONICAL_12_LEADS
    assert ecg_shift.INDEPENDENT_8_LEADS == INDEPENDENT_8_LEADS
    assert ecg_shift.PRIMARY_CLASSES == PRIMARY_CLASSES
    assert ecg_shift.DESCRIPTIVE_CLASSES == DESCRIPTIVE_CLASSES
    assert ecg_shift.DEFAULT_SAMPLING_RATE_HZ == DEFAULT_SAMPLING_RATE_HZ


def test_constants_integrity() -> None:
    """Verify lead names, class taxonomies, and default sampling rate."""
    assert CANONICAL_12_LEADS == (
        "I",
        "II",
        "III",
        "aVR",
        "aVL",
        "aVF",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    )
    assert len(set(CANONICAL_12_LEADS)) == 12

    assert INDEPENDENT_8_LEADS == ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
    assert len(set(INDEPENDENT_8_LEADS)) == 8
    assert set(INDEPENDENT_8_LEADS) < set(CANONICAL_12_LEADS)

    assert PRIMARY_CLASSES == ("AF", "SB", "STach", "1AVB", "LBBB", "RBBB")
    assert DESCRIPTIVE_CLASSES == ("NSR", "AFL")
    assert set(PRIMARY_CLASSES).isdisjoint(DESCRIPTIVE_CLASSES)

    assert DEFAULT_SAMPLING_RATE_HZ == 250


def test_wfdb_flac_516_12lead_split_and_bit_exact_roundtrip(tmp_path: Path) -> None:
    """Verify format 516 splits 12 leads across two files with bit-exact roundtrip."""
    rng = np.random.default_rng(42)
    n_samples = DEFAULT_SAMPLING_RATE_HZ * 10
    n_leads = len(CANONICAL_12_LEADS)

    # Stay inside signed 16-bit valid range (-32768 is the WFDB missing sentinel).
    d_signal = rng.integers(-32767, 32768, size=(n_samples, n_leads), dtype=np.int16)
    d_signal[0, :] = -32767
    d_signal[1, :] = 32767

    record_stem = tmp_path / "synthetic_12lead"
    wfdb.write_signals(
        record_stem,
        d_signal,
        fs=DEFAULT_SAMPLING_RATE_HZ,
        kind="digital",
        formats="516",
        channel_names=list(CANONICAL_12_LEADS),
        units=["mV"] * n_leads,
        adc_gain=[1000.0] * n_leads,
        baseline=[0] * n_leads,
        missing="none",
    )

    hea_path = tmp_path / "synthetic_12lead.hea"
    split_0 = tmp_path / "synthetic_12lead_0.dat"
    split_1 = tmp_path / "synthetic_12lead_1.dat"
    single_dat = tmp_path / "synthetic_12lead.dat"

    assert hea_path.is_file()
    assert split_0.is_file() and split_0.stat().st_size > 0
    assert split_1.is_file() and split_1.stat().st_size > 0
    assert not single_dat.exists()

    record = wfdb.read_record(record_stem, layout="uniform", kind="digital")
    assert not np.ma.getmaskarray(record.signals.values).any()
    assert record.signals.values.shape == d_signal.shape
    assert np.array_equal(np.asarray(record.signals.values), d_signal)

    legacy = record.to_legacy_record()
    assert legacy.d_signal is not None
    assert np.array_equal(legacy.d_signal, d_signal)

    assert [ch.logical.name for ch in record.metadata.channels] == list(
        CANONICAL_12_LEADS
    )
    assert [ch.logical.units for ch in record.metadata.channels] == ["mV"] * n_leads
    assert [ch.storage.format for ch in record.metadata.channels] == ["516"] * n_leads
    assert [ch.storage.file_name for ch in record.metadata.channels] == (
        ["synthetic_12lead_0.dat"] * 8 + ["synthetic_12lead_1.dat"] * 4
    )
    assert record.metadata.fs == DEFAULT_SAMPLING_RATE_HZ

"""Unit and negative tests for packed ECG waveform shards and QA filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import wfdb

from ecg_shift.constants import CANONICAL_12_LEADS, INDEPENDENT_8_LEADS
from ecg_shift.data import (
    pack_wfdb_records_to_shards,
    read_packed_shard,
    write_packed_shard,
)


def _write_wfdb(
    stem: Path,
    d_signal: np.ndarray,
    *,
    channel_names: list[str] | None = None,
    units: list[str] | None = None,
    fs: int = 500,
) -> Path:
    names = channel_names or list(CANONICAL_12_LEADS)
    u = units or ["mV"] * len(names)
    kwargs: dict[str, object] = {
        "fs": fs,
        "kind": "digital",
        "formats": "16",
        "channel_names": names,
        "units": u,
        "adc_gain": [1000.0] * len(names),
        "baseline": [0] * len(names),
    }
    if not np.ma.isMaskedArray(d_signal):
        kwargs["missing"] = "none"
    wfdb.write_signals(stem, d_signal, **kwargs)
    return stem


def test_write_and_read_packed_shard_roundtrip_and_guards(tmp_path: Path) -> None:
    """Verify float16/float32 shard roundtrip, SHA-256 verification, and rejections."""
    rng = np.random.default_rng(7)
    signals = rng.normal(0.0, 0.35, size=(4, 8, 2500)).astype(np.float32)
    rec_ids = ["rec_0", "rec_1", "rec_2", "rec_3"]

    shard_path = tmp_path / "test_shard.npz"
    meta = write_packed_shard(shard_path, signals, rec_ids, dtype="float16")
    assert meta.n_records == 4
    assert meta.n_leads == 8
    assert meta.n_samples == 2500
    assert meta.dtype == "float16"
    assert len(meta.sha256) == 64

    loaded, loaded_ids, info = read_packed_shard(
        shard_path, expected_sha256=meta.sha256
    )
    assert loaded.dtype == np.float32
    assert loaded.shape == (4, 8, 2500)
    assert loaded_ids == tuple(rec_ids)
    assert info["fs"] == 250
    assert info["units"] == "mV"
    # float16 quantization error stays below 2e-3 mV (< 2 uV) for clinical amplitudes.
    assert float(np.max(np.abs(loaded - signals))) < 2e-3

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_packed_shard(shard_path, expected_sha256="0" * 64)

    with pytest.raises(ValueError, match="lead order mismatch"):
        read_packed_shard(
            shard_path, expected_leads=("II", "I", "V1", "V2", "V3", "V4", "V5", "V6")
        )

    bad_nan = signals.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        write_packed_shard(tmp_path / "bad.npz", bad_nan, rec_ids)

    with pytest.raises(ValueError, match="Duplicate record_ids"):
        write_packed_shard(tmp_path / "dup.npz", signals, ["a", "a", "b", "c"])


def test_pack_wfdb_records_to_shards_applies_qa_and_resampling(tmp_path: Path) -> None:
    """Pack valid records into 250 Hz 8-lead shards while flagging QA exclusions."""
    rng = np.random.default_rng(11)
    t = np.linspace(0.0, 10.0, 5000, endpoint=False)
    wave = (500.0 * np.sin(2.0 * np.pi * 1.2 * t)).astype(np.int16)

    def make_good() -> np.ndarray:
        noise = rng.integers(-20, 21, size=(5000, 12), dtype=np.int16)
        return (wave[:, None] + noise).astype(np.int16)

    # 3 valid records (including uppercase PTB-XL aliases)
    good_paths = []
    ptb_names = [
        "I",
        "II",
        "III",
        "AVR",
        "AVL",
        "AVF",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ]
    for idx in range(3):
        p = _write_wfdb(tmp_path / f"good_{idx}", make_good(), channel_names=ptb_names)
        good_paths.append((f"good_{idx}", p))

    # 1 bad record: V1..V6 all zero (JS11400-style)
    zero_sig = make_good()
    zero_sig[:, 6:] = 0
    bad_zero = _write_wfdb(tmp_path / "bad_zero", zero_sig)

    # 1 bad record: missing digital sample -> NaN in physical mV
    masked_sig = np.ma.array(make_good(), mask=np.zeros((5000, 12), dtype=bool))
    masked_sig.mask[10, 0] = True
    bad_nan = _write_wfdb(tmp_path / "bad_nan", masked_sig)

    # 1 bad record: invalid physical unit uV
    bad_unit = _write_wfdb(tmp_path / "bad_unit", make_good(), units=["uV"] * 12)

    records = [
        *good_paths,
        ("bad_zero", bad_zero),
        ("bad_nan", bad_nan),
        ("bad_unit", bad_unit),
    ]
    metas, idx_rows = pack_wfdb_records_to_shards(
        records,
        tmp_path / "shards",
        prefix="demo",
        shard_size=2,
        dtype="float16",
    )

    # 3 valid records with shard_size=2 -> 2 shards (2 + 1).
    assert len(metas) == 2
    assert [m.n_records for m in metas] == [2, 1]

    by_id = {row["record_id"]: row for row in idx_rows}
    assert by_id["good_0"]["signal_valid"] is True
    assert by_id["good_2"]["shard_file"] == "demo_shard_0001.npz"
    assert by_id["bad_zero"]["signal_valid"] is False
    assert "flat_or_zero" in str(by_id["bad_zero"]["qa_reason"])
    assert by_id["bad_nan"]["signal_valid"] is False
    assert "non_finite" in str(by_id["bad_nan"]["qa_reason"])
    assert by_id["bad_unit"]["signal_valid"] is False
    assert "read_error" in str(by_id["bad_unit"]["qa_reason"])

    s0, ids0, _ = read_packed_shard(metas[0].path, expected_sha256=metas[0].sha256)
    assert s0.shape == (2, len(INDEPENDENT_8_LEADS), 2500)
    assert ids0 == ("good_0", "good_1")

    # Dotted output stem preserves version dot instead of stripping it.
    dotted = write_packed_shard(
        tmp_path / "ptbxl_v1.0",
        s0,
        ids0,
        dtype="float16",
    )
    assert Path(dotted.path).name == "ptbxl_v1.0.npz"

    # Duplicate record_ids across the input must fail fast upfront.
    with pytest.raises(ValueError, match="Duplicate record_id"):
        pack_wfdb_records_to_shards(
            [good_paths[0], good_paths[0]],
            tmp_path / "dup_shards",
            prefix="dup",
            shard_size=2,
        )

    # Record with huge physical amplitude (> 65504 mV) must be excluded without
    # poisoning the shard buffer for subsequent valid records.
    overflow_stem = tmp_path / "overflow_rec"
    overflow_sig = make_good()
    wfdb.write_signals(
        overflow_stem,
        overflow_sig,
        fs=500,
        kind="digital",
        formats="16",
        channel_names=list(CANONICAL_12_LEADS),
        units=["mV"] * 12,
        adc_gain=[0.001] * 12,  # 500 / 0.001 = 500,000 mV -> overflows float16
        baseline=[0] * 12,
        missing="none",
    )
    ov_metas, ov_rows = pack_wfdb_records_to_shards(
        [good_paths[0], ("ov_rec", overflow_stem), good_paths[1]],
        tmp_path / "ov_shards",
        prefix="ov",
        shard_size=2,
        dtype="float16",
    )
    ov_by_id = {r["record_id"]: r for r in ov_rows}
    assert ov_by_id["ov_rec"]["signal_valid"] is False
    assert ov_by_id["ov_rec"]["qa_reason"] == "float16_overflow"
    assert ov_by_id["good_0"]["signal_valid"] is True
    assert ov_by_id["good_1"]["signal_valid"] is True
    assert len(ov_metas) == 1 and ov_metas[0].n_records == 2

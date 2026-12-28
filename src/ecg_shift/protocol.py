"""Gate 2 cryptographic freeze verifier for locked G12EC external evaluation.

Enforces AGENTS.md Rule 1 in code: any single-pass evaluation on locked G12EC
must refuse to execute until PROTOCOL.md and configs/frozen_g12ec.yaml contain
zero TBD/TODO placeholders, declare ``FROZEN`` status, satisfy the complete
required frozen schema (including valid 64-hex source checkpoint SHA-256
digests), and match the committed SHA-256 lockfile digests.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TBD_RE = re.compile(r"\b(?:TBD|TODO)[A-Z0-9_]*\b", re.IGNORECASE)
_FROZEN_LINE_RE = re.compile(
    r"^\s*>?\s*\*\*Protocol Status:\*\*\s*`FROZEN`\s*$", re.MULTILINE
)
_DRAFT_LINE_RE = re.compile(
    r"^\s*>?\s*\*\*Protocol Status:\*\*\s*`DRAFT`", re.MULTILINE | re.IGNORECASE
)

_REQUIRED_CHECKPOINT_KEYS: tuple[str, ...] = (
    "xresnet1d101_sha256",
    "ecg_jepa_ft_sha256",
    "ecg_jepa_ssl_sha256",
)
_REQUIRED_ADAPT_KEYS: tuple[str, ...] = (
    "L1_inductive_unlabeled_pool",
    "L1_adabn_batch_size",
    "L2_bcts_l2_reg",
    "L3_linear_epochs_256",
    "L3_linear_epochs_1024",
    "L3_linear_epochs_pool",
    "L3_linear_lr",
    "L3_linear_weight_decay",
    "L4_lora_r",
    "L4_lora_alpha",
    "L4_lora_dropout",
    "L4_lora_target_modules",
    "L4_lora_lr",
    "L4_lora_weight_decay",
    "L4_lora_epochs_256",
    "L4_lora_epochs_1024",
    "L4_lora_epochs_pool",
    "L4_merge_fp32_tol",
    "L5_full_ft_pool_only",
    "L5_xresnet_epochs",
    "L5_xresnet_lr",
    "L5_jepa_epochs",
    "L5_jepa_lr",
    "L5_jepa_encoder_lr",
)


class ProtocolFreezeError(RuntimeError):
    """Raised when Gate 2 pre-registration freeze requirements are not met."""


@dataclass(frozen=True)
class Gate2VerificationResult:
    """Verified Gate 2 freeze status and exact cryptographic checksums."""

    protocol_sha256: str
    config_sha256: str
    config: dict[str, Any]


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"Required file not found: {fp}")
    digest = hashlib.sha256()
    with fp.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config_dict(config_path: Path) -> dict[str, Any]:
    raw = config_path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as json_exc:
        try:
            import yaml
        except ImportError as exc:
            raise ProtocolFreezeError(
                f"Config {config_path} is not valid JSON-subset YAML and PyYAML "
                "is unavailable"
            ) from exc
        try:
            parsed = yaml.safe_load(raw)
        except yaml.YAMLError as yaml_exc:
            raise ProtocolFreezeError(
                f"Failed to parse config {config_path}: {yaml_exc}"
            ) from json_exc
    if not isinstance(parsed, dict):
        raise ProtocolFreezeError(
            f"Config {config_path} must deserialize to a mapping, got {type(parsed)}"
        )
    return parsed


def _find_tbd_or_null(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if obj is None:
        hits.append(f"{prefix}=None")
    elif isinstance(obj, str):
        if _TBD_RE.search(obj):
            hits.append(f"{prefix}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_s = str(k)
            sub = f"{prefix}.{key_s}" if prefix else key_s
            if _TBD_RE.search(key_s):
                hits.append(f"key:{sub}")
            hits.extend(_find_tbd_or_null(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_tbd_or_null(v, f"{prefix}[{i}]"))
    return hits


def _validate_frozen_content(proto_text: str, cfg: dict[str, Any], cfg_p: Path) -> None:
    if str(cfg.get("status", "")).upper() != "FROZEN":
        raise ProtocolFreezeError(
            f"Gate 2 locked: {cfg_p} has status={cfg.get('status')!r}, expected 'FROZEN'"
        )
    tbd_hits = _find_tbd_or_null(cfg)
    if tbd_hits:
        raise ProtocolFreezeError(
            f"Gate 2 locked: unresolved TBD/null fields in {cfg_p}: {tbd_hits[:5]}"
        )

    if _DRAFT_LINE_RE.search(proto_text):
        raise ProtocolFreezeError(
            "Gate 2 locked: PROTOCOL.md still contains a DRAFT Protocol Status line"
        )
    if not _FROZEN_LINE_RE.search(proto_text):
        raise ProtocolFreezeError(
            "Gate 2 locked: PROTOCOL.md must have an anchored "
            "'**Protocol Status:** `FROZEN`' line"
        )
    proto_tbd = _TBD_RE.findall(proto_text)
    if proto_tbd:
        raise ProtocolFreezeError(
            f"Gate 2 locked: PROTOCOL.md still contains unresolved placeholders: "
            f"{proto_tbd[:5]}"
        )

    ds = cfg.get("dataset")
    if not isinstance(ds, dict) or ds.get("name") != "G12EC":
        raise ProtocolFreezeError("Gate 2 locked: dataset.name must be 'G12EC'")
    if ds.get("allow_retuning") is not False or ds.get("single_pass_only") is not True:
        raise ProtocolFreezeError(
            "Gate 2 locked: dataset must set allow_retuning=false and "
            "single_pass_only=true"
        )

    ckpts = cfg.get("source_checkpoints")
    if not isinstance(ckpts, dict):
        raise ProtocolFreezeError("Gate 2 locked: missing source_checkpoints section")
    for key in _REQUIRED_CHECKPOINT_KEYS:
        val = str(ckpts.get(key, "")).strip().lower()
        if not _SHA256_RE.match(val):
            raise ProtocolFreezeError(
                f"Gate 2 locked: source_checkpoints.{key} must be a 64-hex SHA-256, "
                f"got {ckpts.get(key)!r}"
            )

    adapt = cfg.get("frozen_adaptation_hyperparameters")
    if not isinstance(adapt, dict):
        raise ProtocolFreezeError(
            "Gate 2 locked: missing frozen_adaptation_hyperparameters section"
        )
    missing_adapt = [k for k in _REQUIRED_ADAPT_KEYS if k not in adapt]
    if missing_adapt:
        raise ProtocolFreezeError(
            f"Gate 2 locked: missing frozen hyperparameters: {missing_adapt[:5]}"
        )
    if adapt.get("L5_full_ft_pool_only") is not True:
        raise ProtocolFreezeError("Gate 2 locked: L5_full_ft_pool_only must be true")

    inf = cfg.get("inference")
    if not isinstance(inf, dict):
        raise ProtocolFreezeError("Gate 2 locked: missing inference section")
    margin = inf.get("h4_non_inferiority_margin_auroc")
    if not isinstance(margin, (int, float)) or isinstance(margin, bool) or margin <= 0:
        raise ProtocolFreezeError(
            "Gate 2 locked: inference.h4_non_inferiority_margin_auroc must be > 0"
        )


def write_gate2_lockfile(
    *,
    protocol_path: str | Path,
    config_path: str | Path,
    lockfile_path: str | Path,
) -> dict[str, str]:
    """Compute and write SHA-256 lockfile once PROTOCOL.md and config are frozen."""
    proto_p = Path(protocol_path)
    cfg_p = Path(config_path)
    cfg = _load_config_dict(cfg_p)
    proto_text = proto_p.read_text(encoding="utf-8")
    _validate_frozen_content(proto_text, cfg, cfg_p)

    payload = {
        "protocol_path": proto_p.name,
        "protocol_sha256": compute_file_sha256(proto_p),
        "config_path": cfg_p.name,
        "config_sha256": compute_file_sha256(cfg_p),
    }
    lock_p = Path(lockfile_path)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    lock_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_g12ec_unlock_gate(
    *,
    protocol_path: str | Path = "PROTOCOL.md",
    config_path: str | Path = "configs/frozen_g12ec.yaml",
    lockfile_path: str | Path = "configs/frozen_g12ec_lock.json",
) -> Gate2VerificationResult:
    """Verify Gate 2 cryptographic lock before permitting any G12EC evaluation."""
    proto_p = Path(protocol_path)
    cfg_p = Path(config_path)
    lock_p = Path(lockfile_path)
    for required_path in (proto_p, cfg_p, lock_p):
        if not required_path.is_file():
            raise ProtocolFreezeError(
                f"Gate 2 locked: missing required freeze artifact {required_path}"
            )

    cfg = _load_config_dict(cfg_p)
    proto_text = proto_p.read_text(encoding="utf-8")
    _validate_frozen_content(proto_text, cfg, cfg_p)

    try:
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProtocolFreezeError(
            f"Gate 2 locked: corrupt JSON lockfile {lock_p}: {exc}"
        ) from exc
    if not isinstance(lock, dict):
        raise ProtocolFreezeError(
            f"Gate 2 locked: lockfile {lock_p} must be a JSON object"
        )

    exp_proto = str(lock.get("protocol_sha256", "")).strip().lower()
    exp_cfg = str(lock.get("config_sha256", "")).strip().lower()
    if not (_SHA256_RE.match(exp_proto) and _SHA256_RE.match(exp_cfg)):
        raise ProtocolFreezeError(f"Gate 2 locked: invalid SHA-256 format in {lock_p}")

    act_proto = compute_file_sha256(proto_p)
    act_cfg = compute_file_sha256(cfg_p)
    if not hmac.compare_digest(act_proto, exp_proto):
        raise ProtocolFreezeError(
            f"Gate 2 locked: PROTOCOL.md SHA-256 mismatch "
            f"(expected {exp_proto}, got {act_proto})"
        )
    if not hmac.compare_digest(act_cfg, exp_cfg):
        raise ProtocolFreezeError(
            f"Gate 2 locked: {cfg_p} SHA-256 mismatch "
            f"(expected {exp_cfg}, got {act_cfg})"
        )

    return Gate2VerificationResult(
        protocol_sha256=act_proto,
        config_sha256=act_cfg,
        config=cfg,
    )


__all__ = [
    "Gate2VerificationResult",
    "ProtocolFreezeError",
    "compute_file_sha256",
    "verify_g12ec_unlock_gate",
    "write_gate2_lockfile",
]

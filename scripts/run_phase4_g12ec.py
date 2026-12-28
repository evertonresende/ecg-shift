#!/usr/bin/env python3
"""Phase 4 single-pass locked external evaluation on G12EC (strictly Gate 2 gated).

Refuses to run until ``verify_g12ec_unlock_gate`` confirms that PROTOCOL.md and
configs/frozen_g12ec.yaml are FROZEN with zero TBD fields and match their
committed SHA-256 lockfile digests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ecg_shift.protocol import verify_g12ec_unlock_gate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-pass locked external evaluation on G12EC (Gate 2 gated)."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--check-gate-only",
        action="store_true",
        help="Verify Gate 2 cryptographic lock status and exit without running GPU.",
    )
    args = parser.parse_args()

    gate = verify_g12ec_unlock_gate(
        protocol_path=args.repo_root / "PROTOCOL.md",
        config_path=args.repo_root / "configs" / "frozen_g12ec.yaml",
        lockfile_path=args.repo_root / "configs" / "frozen_g12ec_lock.json",
    )
    print(
        "[Gate 2 VERIFIED] "
        f"PROTOCOL.md={gate.protocol_sha256[:12]}... "
        f"frozen_g12ec.yaml={gate.config_sha256[:12]}..."
    )
    if args.check_gate_only:
        return
    raise NotImplementedError(
        "Single-pass G12EC GPU runner activates only after Phase 3 freezes "
        "exact hyperparameters and source checkpoint SHA-256 digests."
    )


if __name__ == "__main__":
    main()

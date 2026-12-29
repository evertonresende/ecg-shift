"""Label-budget accounting, paired target draws, Saerens EM (L1), and BCTS (L2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from ecg_shift.evaluation.metrics import logit_stable, sigmoid_stable

ReadPurpose = Literal["train", "val", "calibration", "threshold"]
BudgetSpec = int | Literal["pool"]

_LOCKED_COHORT_TOKENS: tuple[str, ...] = ("g12ec", "georgia", "locked_test")


class LabelBudgetExceededError(RuntimeError):
    """Raised when target label reads exceed the declared adaptation budget N."""


class LockedCohortAccessError(RuntimeError):
    """Raised when locked G12EC test data is accessed without explicit unlock."""


class LabelBudgetLedger:
    """Strict label-accounting ledger enforcing AGENTS.md Rules 1 and 2.

    Every target label read during training, validation, calibration, or
    threshold selection must be registered via ``record_read``. Exceeding
    ``budget_n`` or touching locked G12EC cohorts raises immediately.
    """

    def __init__(
        self,
        *,
        target_site: str,
        budget_n: int | None,
        allow_locked_g12ec: bool = False,
    ) -> None:
        if budget_n is not None and budget_n < 0:
            raise ValueError(f"budget_n must be >= 0 or None, got {budget_n}")
        site_norm = target_site.strip().casefold()
        if not allow_locked_g12ec and any(
            tok in site_norm for tok in _LOCKED_COHORT_TOKENS
        ):
            raise LockedCohortAccessError(
                f"Access to locked test cohort {target_site!r} is forbidden "
                "until PROTOCOL.md and configs/frozen_g12ec.yaml are frozen."
            )
        self.target_site = target_site
        self.budget_n = budget_n
        self.allow_locked_g12ec = allow_locked_g12ec
        self._spent_ids: set[str] = set()
        self._purpose_ids: dict[ReadPurpose, set[str]] = {
            "train": set(),
            "val": set(),
            "calibration": set(),
            "threshold": set(),
        }

    @property
    def n_spent(self) -> int:
        """Total distinct target record IDs whose labels have been read."""
        return len(self._spent_ids)

    @property
    def spent_ids(self) -> frozenset[str]:
        """Immutable snapshot of all target record IDs read so far."""
        return frozenset(self._spent_ids)

    def record_read(
        self,
        record_ids: Sequence[str],
        *,
        purpose: ReadPurpose,
    ) -> int:
        """Register target label reads and fail fast if budget_n would be exceeded."""
        if purpose not in self._purpose_ids:
            raise ValueError(f"Unsupported label read purpose: {purpose!r}")
        normalized = {str(rid) for rid in record_ids}
        projected = self._spent_ids | normalized
        if self.budget_n is not None and len(projected) > self.budget_n:
            raise LabelBudgetExceededError(
                f"Target label budget exceeded on {self.target_site!r}: "
                f"attempted {len(projected)} distinct labels (> budget N={self.budget_n}) "
                f"during {purpose!r}."
            )
        self._spent_ids = projected
        self._purpose_ids[purpose] = self._purpose_ids[purpose] | normalized
        return len(self._spent_ids)

    def summary(self) -> dict[str, object]:
        """Return an auditable summary of label usage across all purposes."""
        return {
            "target_site": self.target_site,
            "budget_n": self.budget_n,
            "n_spent": len(self._spent_ids),
            "by_purpose": {k: len(v) for k, v in self._purpose_ids.items()},
        }


@dataclass(frozen=True)
class PairedTargetDraw:
    """One paired adaptation/evaluation split at natural site prevalence."""

    budget: BudgetSpec
    replicate: int
    adapt_ids: tuple[str, ...]
    eval_ids: tuple[str, ...]


def generate_paired_target_draws(
    record_ids: Sequence[str],
    *,
    budgets: Sequence[BudgetSpec] = (256, 1024, "pool"),
    k_by_budget: Mapping[BudgetSpec, int] | None = None,
    pool_fraction: float = 0.5,
    seed: int = 42,
) -> list[PairedTargetDraw]:
    """Generate deterministic paired adaptation/eval splits at natural prevalence.

    For each replicate index ``k``, the target cohort is shuffled uniformly at
    random and partitioned into a candidate adaptation pool (``pool_fraction``)
    and a strictly disjoint evaluation holdout. Nested budgets (256 inside 1024
    inside full pool) share the identical evaluation holdout for replicate ``k``,
    enabling exact paired bootstrap comparisons across ladder rungs L0 to L5.
    """
    unique_ids = list(dict.fromkeys(str(r) for r in record_ids))
    if len(unique_ids) != len(record_ids):
        raise ValueError("record_ids must not contain duplicates")
    if not 0.1 <= pool_fraction <= 0.9:
        raise ValueError(f"pool_fraction must be in [0.1, 0.9], got {pool_fraction}")

    if not budgets:
        raise ValueError("budgets must be non-empty")
    default_k: dict[BudgetSpec, int] = {256: 5, 1024: 5, "pool": 3}
    resolved_k = dict(default_k) if k_by_budget is None else dict(k_by_budget)
    for b in budgets:
        if b != "pool" and (not isinstance(b, int) or isinstance(b, bool) or b < 1):
            raise ValueError(f"Numeric budget must be a positive int, got {b!r}")
        if b not in resolved_k or resolved_k[b] < 1:
            raise ValueError(f"Replicate count for budget {b!r} must be >= 1")

    n_total = len(unique_ids)
    n_pool = round(n_total * pool_fraction)
    if n_pool < 1 or n_total - n_pool < 1:
        raise ValueError(
            f"Insufficient records ({n_total}) for pool_fraction={pool_fraction}"
        )

    max_k = max(resolved_k[b] for b in budgets)
    rng = np.random.default_rng(seed)
    base_splits: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for _ in range(max_k):
        perm = rng.permutation(n_total)
        pool_ids = tuple(unique_ids[i] for i in perm[:n_pool])
        eval_ids = tuple(unique_ids[i] for i in perm[n_pool:])
        base_splits.append((pool_ids, eval_ids))

    draws: list[PairedTargetDraw] = []
    for budget in budgets:
        k_reps = resolved_k[budget]
        for rep in range(k_reps):
            pool_ids, eval_ids = base_splits[rep]
            if budget == "pool":
                adapt_ids = pool_ids
            else:
                if budget > len(pool_ids):
                    raise ValueError(
                        f"Requested budget N={budget} exceeds adaptation pool "
                        f"size {len(pool_ids)}"
                    )
                adapt_ids = pool_ids[:budget]
            draws.append(
                PairedTargetDraw(
                    budget=budget,
                    replicate=rep,
                    adapt_ids=adapt_ids,
                    eval_ids=eval_ids,
                )
            )
    return draws


@dataclass(frozen=True)
class SaerensEMResult:
    """Result of label-free Saerens EM prior shift adjustment (L1)."""

    adjusted_logits: np.ndarray
    estimated_target_priors: np.ndarray
    source_priors: np.ndarray
    delta_logits: np.ndarray
    n_iters: tuple[int, ...]
    converged: tuple[bool, ...]


def apply_saerens_prior_shift(
    logits: np.ndarray,
    em_result: SaerensEMResult,
    *,
    require_converged: bool = False,
) -> np.ndarray:
    """Inductively apply learned Saerens EM log-odds shift to held-out logits."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != em_result.delta_logits.shape[0]:
        raise ValueError(
            f"Expected 2D logits with C={em_result.delta_logits.shape[0]}, "
            f"got shape {z.shape}"
        )
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or Inf values")
    if require_converged and not all(em_result.converged):
        failed = [i for i, ok in enumerate(em_result.converged) if not ok]
        raise RuntimeError(
            f"Saerens EM did not converge for class indices {failed}; "
            "refusing to apply unconverged prior shifts"
        )
    return z + em_result.delta_logits[None, :]


def saerens_em_prior_shift(
    predictions: np.ndarray,
    source_priors: Sequence[float],
    *,
    is_logits: bool = True,
    tol: float = 1e-7,
    max_iter: int = 1000,
    eps: float = 1e-6,
) -> SaerensEMResult:
    """Apply label-free Saerens et al. (2002) EM prior shift adjustment per class.

    Uses zero target labels: iteratively estimates target class prevalences from
    unlabeled target predictions and shifts class log-odds by the exact Bayes
    prior-odds ratio ``logit(pi_t) - logit(pi_s)``.
    """
    arr = np.asarray(predictions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D (N, C) array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("predictions contain NaN or Inf values")
    if not is_logits and (np.any(arr < 0.0) or np.any(arr > 1.0)):
        raise ValueError(
            "When is_logits=False, predictions must be probabilities in [0, 1]"
        )

    priors_s = np.asarray(source_priors, dtype=np.float64)
    if priors_s.ndim != 1 or priors_s.shape[0] != arr.shape[1]:
        raise ValueError(
            f"source_priors length {priors_s.shape} must match C={arr.shape[1]}"
        )
    if np.any((priors_s <= 0.0) | (priors_s >= 1.0)):
        raise ValueError("source_priors must lie strictly inside (0, 1)")

    probs_s = sigmoid_stable(arr) if is_logits else np.clip(arr, eps, 1.0 - eps)
    base_logits = arr if is_logits else logit_stable(probs_s, eps=eps)

    n_classes = arr.shape[1]
    adj_logits = np.empty_like(base_logits, dtype=np.float64)
    est_priors = np.empty(n_classes, dtype=np.float64)
    delta_logits = np.empty(n_classes, dtype=np.float64)
    iters_list: list[int] = []
    conv_list: list[bool] = []

    for c in range(n_classes):
        pi_s = float(priors_s[c])
        pi_t = pi_s
        pc = np.clip(probs_s[:, c], eps, 1.0 - eps)
        converged = False
        n_it = 0
        for it in range(1, max_iter + 1):
            n_it = it
            num = (pi_t / pi_s) * pc
            den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - pc)
            post = num / np.maximum(den, 1e-15)
            pi_next = float(np.clip(np.mean(post), eps, 1.0 - eps))
            if abs(pi_next - pi_t) < tol:
                pi_t = pi_next
                converged = True
                break
            pi_t = pi_next

        # Exact closed-form log-odds shift matching converged EM posterior.
        delta = float(np.log(pi_t / (1.0 - pi_t)) - np.log(pi_s / (1.0 - pi_s)))
        adj_logits[:, c] = base_logits[:, c] + delta
        est_priors[c] = pi_t
        delta_logits[c] = delta
        iters_list.append(n_it)
        conv_list.append(converged)

    return SaerensEMResult(
        adjusted_logits=adj_logits,
        estimated_target_priors=est_priors,
        source_priors=priors_s.copy(),
        delta_logits=delta_logits,
        n_iters=tuple(iters_list),
        converged=tuple(conv_list),
    )


@dataclass(frozen=True)
class BCTSParameters:
    """Bias-Corrected Temperature Scaling parameters (C + 1 total parameters)."""

    temperature: float
    bias: tuple[float, ...]
    n_classes: int
    nll_before: float
    nll_after: float
    converged: bool


def fit_bcts(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    l2_reg: float = 1e-4,
    ledger: LabelBudgetLedger | None = None,
    record_ids: Sequence[str] | None = None,
    require_converged: bool = False,
) -> BCTSParameters:
    """Fit Bias-Corrected Temperature Scaling (1 shared temperature + C biases).

    Parameters are fitted by minimizing masked multi-label binary cross-entropy:
    ``z_cal = z / exp(log_t) + bias``. Masked classes with zero valid labels
    retain ``bias = 0.0``. When ``ledger`` is supplied, ``record_ids`` is
    mandatory and registered under purpose ``"calibration"`` before fitting.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if z.ndim != 2 or y.ndim != 2 or z.shape != y.shape:
        raise ValueError(f"logits {z.shape} and y_true {y.shape} must match as 2D")
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or Inf values")
    if ledger is not None:
        if record_ids is None or len(record_ids) != y.shape[0]:
            raise ValueError(
                "record_ids matching y_true row count is required when ledger is set"
            )
        ledger.record_read(record_ids, purpose="calibration")

    if mask is None:
        vm = np.isfinite(y)
    else:
        m_arr = np.asarray(mask, dtype=bool)
        if m_arr.shape != y.shape:
            raise ValueError(f"mask shape {m_arr.shape} must match {y.shape}")
        vm = m_arr & np.isfinite(y)

    n_valid_total = int(np.sum(vm))
    if n_valid_total == 0:
        raise ValueError("Cannot fit BCTS with zero valid labels")
    valid_vals = y[vm]
    if not np.all((valid_vals == 0.0) | (valid_vals == 1.0)):
        raise ValueError("Valid y_true entries for BCTS must be binary {0, 1}")

    y_clean = np.where(vm, y, 0.0)
    vm_float = vm.astype(np.float64)
    n_classes = z.shape[1]
    active_cols = np.any(vm, axis=0)

    def _masked_bce(eta: np.ndarray) -> float:
        loss_mat = -(y_clean * log_expit(eta) + (1.0 - y_clean) * log_expit(-eta))
        return float(np.sum(loss_mat * vm_float) / n_valid_total)

    nll_before = _masked_bce(z)

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        log_t = float(params[0])
        bias = np.where(active_cols, params[1:], 0.0)
        inv_t = np.exp(-log_t)
        scaled = z * inv_t
        eta = scaled + bias[None, :]
        nll = _masked_bce(eta)
        reg = 0.5 * l2_reg * (log_t**2 + float(np.sum(bias**2)))

        diff = (expit(eta) - y_clean) * vm_float / n_valid_total
        g_log_t = -float(np.sum(diff * scaled)) + l2_reg * log_t
        g_bias = np.sum(diff, axis=0) + l2_reg * bias
        g_bias = np.where(active_cols, g_bias, 0.0)
        grad = np.concatenate([[g_log_t], g_bias])
        return nll + reg, grad

    x0 = np.zeros(1 + n_classes, dtype=np.float64)
    bounds = [(-3.0, 3.0)] + [(-10.0, 10.0)] * n_classes
    res = minimize(
        obj,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not res.success:
        res_retry = minimize(
            obj,
            x0=np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds]),
            method="TNC",
            jac=True,
            bounds=bounds,
            options={"maxfun": 1000},
        )
        if res_retry.success or res_retry.fun < res.fun:
            res = res_retry
    if require_converged and not res.success:
        raise RuntimeError(
            f"BCTS optimizer failed to converge: {getattr(res, 'message', 'unknown')}"
        )

    temperature = float(np.exp(float(res.x[0])))
    bias_arr = np.where(active_cols, res.x[1:], 0.0)
    nll_after = _masked_bce(z / temperature + bias_arr[None, :])
    return BCTSParameters(
        temperature=temperature,
        bias=tuple(float(v) for v in bias_arr.tolist()),
        n_classes=n_classes,
        nll_before=nll_before,
        nll_after=nll_after,
        converged=bool(res.success),
    )


def apply_bcts(logits: np.ndarray, params: BCTSParameters) -> np.ndarray:
    """Apply fitted BCTS (1 shared temperature + C per-class biases) to logits."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != params.n_classes:
        raise ValueError(
            f"Expected logits with C={params.n_classes} columns, got shape {z.shape}"
        )
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or Inf values")
    if not np.isfinite(params.temperature) or params.temperature <= 0.0:
        raise ValueError(f"BCTS temperature must be > 0, got {params.temperature}")
    bias = np.asarray(params.bias, dtype=np.float64)
    if bias.shape != (params.n_classes,) or not np.isfinite(bias).all():
        raise ValueError("BCTS bias must be finite with length n_classes")
    return z / params.temperature + bias[None, :]


__all__ = [
    "BCTSParameters",
    "BudgetSpec",
    "LabelBudgetExceededError",
    "LabelBudgetLedger",
    "LockedCohortAccessError",
    "PairedTargetDraw",
    "ReadPurpose",
    "SaerensEMResult",
    "apply_bcts",
    "apply_saerens_prior_shift",
    "fit_bcts",
    "generate_paired_target_draws",
    "saerens_em_prior_shift",
]

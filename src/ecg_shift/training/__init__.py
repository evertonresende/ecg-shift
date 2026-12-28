"""Training, label-budget accounting, and calibration routines."""

from ecg_shift.training.calibration import (
    BCTSParameters,
    BudgetSpec,
    LabelBudgetExceededError,
    LabelBudgetLedger,
    LockedCohortAccessError,
    PairedTargetDraw,
    ReadPurpose,
    SaerensEMResult,
    apply_bcts,
    fit_bcts,
    generate_paired_target_draws,
    saerens_em_prior_shift,
)
from ecg_shift.training.source_trainer import (
    ArrayECGDataset,
    CohortTensorBundle,
    SourceTrainConfig,
    apply_adabn,
    load_cohort_shards_in_memory,
    predict_logits_and_embeddings,
    save_checkpoint_safetensors,
    train_source_classifier,
)

__all__ = [
    "ArrayECGDataset",
    "BCTSParameters",
    "BudgetSpec",
    "CohortTensorBundle",
    "LabelBudgetExceededError",
    "LabelBudgetLedger",
    "LockedCohortAccessError",
    "PairedTargetDraw",
    "ReadPurpose",
    "SaerensEMResult",
    "SourceTrainConfig",
    "apply_adabn",
    "apply_bcts",
    "fit_bcts",
    "generate_paired_target_draws",
    "load_cohort_shards_in_memory",
    "predict_logits_and_embeddings",
    "saerens_em_prior_shift",
    "save_checkpoint_safetensors",
    "train_source_classifier",
]

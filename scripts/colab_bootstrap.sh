#!/usr/bin/env bash
# Bootstrap Google Colab (T4 or H100) for ecg-shift Phase 0 validation.
# Stages working files on local /content/ NVMe and uses Drive only for
# packed shards, manifests, and single-file model checkpoints.

set -euo pipefail

REPO_DIR="${ECG_SHIFT_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DRIVE_ROOT="${ECG_SHIFT_DRIVE_ROOT:-/content/drive/MyDrive/ecg-shift}"
LOCAL_STAGE="${ECG_SHIFT_LOCAL_STAGE:-/content/ecg_shift_stage}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
# Upstream ECG-JEPA author-released checkpoint (sehunfromdaegu/ECG_JEPA, MIT,
# arXiv:2410.08559v5) verified strictly by pinned SHA-256 below.
CKPT_FILENAME="multiblock_epoch100.pth"
GDRIVE_FILE_ID="1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l"
GDRIVE_URL="https://drive.google.com/uc?id=${GDRIVE_FILE_ID}"
LOCAL_CKPT="${ECG_JEPA_CKPT_PATH:-${LOCAL_STAGE}/weights/${CKPT_FILENAME}}"
DRIVE_CKPT="${DRIVE_ROOT}/weights/${CKPT_FILENAME}"
DEFAULT_SHA256="61334869f905a7d6de32bc573c60024eaf6efba7c35c0e45fc2ea7d52b6ff66e"
EXPECTED_SHA256="${ECG_JEPA_EXPECTED_SHA256:-${DEFAULT_SHA256}}"
SKIP_DOWNLOAD="${SKIP_GDRIVE_DOWNLOAD:-0}"
RUN_GPU_CHECK="${RUN_GPU_CHECK:-1}"

echo "[ecg-shift] Repository: ${REPO_DIR}"
echo "[ecg-shift] Python: ${PYTHON_BIN}"
echo "[ecg-shift] Local NVMe stage: ${LOCAL_STAGE}"
mkdir -p "${LOCAL_STAGE}/weights" "${LOCAL_STAGE}/shards" "$(dirname "${LOCAL_CKPT}")"

if [[ -d "/content/drive/MyDrive" ]]; then
  echo "[ecg-shift] Google Drive mounted at /content/drive/MyDrive"
  mkdir -p "${DRIVE_ROOT}/weights" "${DRIVE_ROOT}/shards" "${DRIVE_ROOT}/manifests"
else
  echo "[ecg-shift] Google Drive not mounted. Mount it in Colab with:"
  echo "  from google.colab import drive; drive.mount('/content/drive')"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[ecg-shift] Installing uv..."
  "${PYTHON_BIN}" -m pip install -q uv
fi

# Preserve Colab's preinstalled CUDA torch/numpy stack when already present
# to avoid overwriting live C-extension wheels underneath a running kernel.
HAS_COLAB_STACK="$("${PYTHON_BIN}" -c '
import importlib.util
mods = ("torch", "numpy", "scipy", "pandas", "pyarrow", "sklearn", "matplotlib")
ok = all(importlib.util.find_spec(m) is not None for m in mods)
if ok:
    import torch
    ok = torch.cuda.is_available() and tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4)
print("1" if ok else "0")
')"

if [[ "${HAS_COLAB_STACK}" == "1" ]]; then
  echo "[ecg-shift] Detected preinstalled CUDA torch>=2.4 scientific stack; installing remaining ecg-shift deps..."
  uv pip install --python "${PYTHON_BIN}" \
    "tableone" \
    "wfdb @ git+https://github.com/MIT-LCP/wfdb-python.git@c22b3e0" \
    "aiohttp" \
    "physionet" \
    "peft>=0.13" \
    "safetensors>=0.4" \
    "huggingface-hub>=0.25" \
    "zstandard>=0.22" \
    "gdown>=5.0" \
    "pytest>=8"
  uv pip install --python "${PYTHON_BIN}" --no-deps -e "${REPO_DIR}"
else
  echo "[ecg-shift] Installing ecg-shift with [ml,cloud] extras via uv..."
  uv pip install --python "${PYTHON_BIN}" -e "${REPO_DIR}[ml,cloud]" "gdown>=5.0" "pytest>=8"
fi

echo "[ecg-shift] Checking GPU availability and recording installed package versions..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[ecg-shift] WARNING: nvidia-smi not found (CPU runtime)."
fi
"${PYTHON_BIN}" -c '
import importlib.metadata as md, platform
pkgs = ("torch", "peft", "safetensors", "wfdb", "numpy", "scipy", "scikit-learn", "pandas", "zstandard")
print("[ecg-shift] Runtime:", platform.python_version(), platform.platform())
for p in pkgs:
    try:
        print(f"  {p}=={md.version(p)}")
    except md.PackageNotFoundError:
        print(f"  {p}==<not-installed>")
'

verify_checkpoint() {
  local ckpt_file="$1"
  local ckpt_bytes
  ckpt_bytes=$(stat -c%s "${ckpt_file}" 2>/dev/null || stat -f%z "${ckpt_file}")
  if [[ "${ckpt_bytes}" -lt 50000000 ]]; then
    echo "[ecg-shift] ERROR: Checkpoint is unexpectedly small (${ckpt_bytes} bytes): ${ckpt_file}"
    return 1
  fi
  local actual_sha
  actual_sha=$(sha256sum "${ckpt_file}" | awk '{print $1}')
  local expected_sha
  expected_sha=$(printf '%s' "${EXPECTED_SHA256}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')
  if [[ -n "${expected_sha}" && "${actual_sha}" != "${expected_sha}" ]]; then
    echo "[ecg-shift] ERROR: SHA-256 mismatch (expected ${expected_sha}, got ${actual_sha})"
    return 1
  fi
  echo "[ecg-shift] Checkpoint verified (${ckpt_bytes} bytes, sha256=${actual_sha})"
}

if [[ "${SKIP_DOWNLOAD}" != "1" ]]; then
  if [[ -f "${LOCAL_CKPT}" ]]; then
    echo "[ecg-shift] Using staged checkpoint: ${LOCAL_CKPT}"
    verify_checkpoint "${LOCAL_CKPT}"
  elif [[ -f "${DRIVE_CKPT}" ]]; then
    echo "[ecg-shift] Copying cached checkpoint from Drive to local NVMe..."
    rm -f "${LOCAL_CKPT}.part"
    cp "${DRIVE_CKPT}" "${LOCAL_CKPT}.part"
    if ! verify_checkpoint "${LOCAL_CKPT}.part"; then
      rm -f "${LOCAL_CKPT}.part"
      exit 1
    fi
    mv "${LOCAL_CKPT}.part" "${LOCAL_CKPT}"
  else
    echo "[ecg-shift] Downloading ${CKPT_FILENAME} from Google Drive..."
    rm -f "${LOCAL_CKPT}.part"
    gdown "${GDRIVE_URL}" -O "${LOCAL_CKPT}.part"
    if ! verify_checkpoint "${LOCAL_CKPT}.part"; then
      echo "[ecg-shift] Google Drive may have rate-limited the download; download manually and place at ${DRIVE_CKPT}."
      rm -f "${LOCAL_CKPT}.part"
      exit 1
    fi
    mv "${LOCAL_CKPT}.part" "${LOCAL_CKPT}"
    if [[ -d "${DRIVE_ROOT}/weights" ]]; then
      echo "[ecg-shift] Caching single checkpoint file atomically to Drive..."
      cp "${LOCAL_CKPT}" "${DRIVE_CKPT}.part"
      mv "${DRIVE_CKPT}.part" "${DRIVE_CKPT}"
    fi
  fi
fi

if [[ "${RUN_GPU_CHECK}" == "1" ]]; then
  echo "[ecg-shift] Running Phase 0 model and LoRA smoke check..."
  ECG_JEPA_CKPT="${LOCAL_CKPT}" ECG_JEPA_EXPECTED_SHA256="${EXPECTED_SHA256}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

import peft
import torch
import wfdb
from torch import nn

from ecg_shift.models import (
    ECG_JEPA_LORA_ATTN_TARGETS,
    ECG_JEPA_MULTIBLOCK_SHA256,
    ECGJEPAForClassification,
    XResNet1D101,
    apply_ecg_jepa_lora,
    expected_encoder_linear_names,
    load_ecg_jepa_encoder,
    merge_lora_fp32,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"torch={torch.__version__} peft={peft.__version__} "
    f"wfdb={wfdb.__version__} device={device}"
)
if device.type == "cuda":
    print(f"gpu={torch.cuda.get_device_name(0)}")
    torch.cuda.reset_peak_memory_stats()

ckpt_path = Path(os.environ["ECG_JEPA_CKPT"])
if not ckpt_path.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

expected_sha = os.environ.get("ECG_JEPA_EXPECTED_SHA256") or ECG_JEPA_MULTIBLOCK_SHA256
encoder = load_ecg_jepa_encoder(
    ckpt_path,
    map_location="cpu",
    strict=True,
    expected_sha256=expected_sha,
)
linear_names = [
    name
    for name, mod in encoder.named_modules()
    if isinstance(mod, nn.Linear)
]
print(f"ECG-JEPA encoder nn.Linear count: {len(linear_names)}")
for name in linear_names[:8]:
    print(f"  {name}")
print("  ...")
for name in linear_names[-4:]:
    print(f"  {name}")

expected = expected_encoder_linear_names(depth=12, include_patch_proj=True)
assert set(linear_names) == set(expected), (
    f"Linear layer mismatch: got {len(linear_names)} vs expected {len(expected)}"
)

# 1. ECG-JEPA + LoRA forward + backward + optimizer step on (B=4, 8, 2500)
torch.manual_seed(42)
jepa_clf = ECGJEPAForClassification(encoder, num_classes=6).to(device)
jepa_lora = apply_ecg_jepa_lora(
    jepa_clf,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=ECG_JEPA_LORA_ATTN_TARGETS,
)
jepa_lora.print_trainable_parameters()

x8 = torch.randn(4, 8, 2500, device=device)
y = torch.randint(0, 2, (4, 6), dtype=torch.float32, device=device)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    [p for p in jepa_lora.parameters() if p.requires_grad], lr=1e-2
)

logits = jepa_lora(x8)
assert logits.shape == (4, 6), f"Unexpected ECG-JEPA logits shape: {logits.shape}"
loss = loss_fn(logits, y)
loss.backward()
optimizer.step()
optimizer.zero_grad()

lora_b_norm = sum(
    p.detach().float().norm().item()
    for name, p in jepa_lora.named_parameters()
    if "lora_B" in name
)
assert lora_b_norm > 0.0, "LoRA B matrices remained zero after optimizer step"
print(
    f"ECG-JEPA + LoRA forward/backward/step OK: "
    f"loss={loss.item():.4f} lora_B_norm={lora_b_norm:.4f}"
)

# Verify Arm S fp32 merge_and_unload numerical parity with non-zero LoRA weights
jepa_lora.eval()
with torch.no_grad():
    pre_merge = jepa_lora(x8).float()
merged = merge_lora_fp32(jepa_lora).to(device).eval()
with torch.no_grad():
    post_merge = merged(x8).float()
max_diff = float((pre_merge - post_merge).abs().max().item())
print(f"ECG-JEPA merge_and_unload fp32 max_abs_diff={max_diff:.2e}")
assert max_diff < 1e-4, f"Merge parity drift too large: {max_diff}"

# 2. Clean-room XResNet1D101 forward + backward on (B=4, 8, 2500)
cnn = XResNet1D101(in_channels=8, num_classes=6).to(device)
cnn_logits = cnn(x8)
assert cnn_logits.shape == (4, 6), f"Unexpected CNN logits shape: {cnn_logits.shape}"
cnn_loss = loss_fn(cnn_logits, y)
cnn_loss.backward()
print(f"XResNet1D101 (8-lead) forward/backward OK: loss={cnn_loss.item():.4f}")

if device.type == "cuda":
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"Peak CUDA memory allocated: {peak_mb:.1f} MiB")

print("[ecg-shift] Phase 0 Gate 0 GPU check PASSED.")
PY
fi

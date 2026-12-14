#!/usr/bin/env bash
# Creates .venv with everything that the experiments need.
set -euo pipefail
cd "$(dirname "$0")"
python="${PYTHON:-python3}"
unset PYTHONPATH PYTHONHOME  # pip would take packages from there for installed ones
"$python" - <<'PY'
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    sys.exit(f"Python 3.10, 3.11 or 3.12 is needed, this is {sys.version.split()[0]}. Set PYTHON to another one.")
PY
[ -d .venv ] || "$python" -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
PYTHONPATH=trainer python - <<'PY'
import cuda_home, deepspeed, torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "deepspeed", deepspeed.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 1e9:.0f} GB")
if not torch.cuda.is_available():
    print("No GPU is visible. Training needs an NVIDIA driver that supports CUDA 12.4 (550 or newer).")
PY
echo "Ready. Activate it with: source .venv/bin/activate"

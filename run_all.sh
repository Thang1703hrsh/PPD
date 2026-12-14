#!/usr/bin/env bash
# From an empty machine to the last table. Start it inside tmux. Arguments go to `run.py run`, for example
#   bash run_all.sh --free-disk            all suites
#   bash run_all.sh tinyllama opt          two of them
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then set -a; . ./.env; set +a; fi   # HF_TOKEN, HF_OWNER, STORE
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
[ -d .venv ] || bash setup.sh
. .venv/bin/activate
python run.py check
python run.py run "$@"

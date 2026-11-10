#!/usr/bin/env bash
# One-time setup of the GPU environment for the official Multi-GNN code (Linux + NVIDIA GPU).
# Usage: bash baselines/lab_setup.sh      Overrides: TORCH_VERSION=2.2.2 CUDA_TAG=cu118 PYTHON_VERSION=3.10
# A 4090 works with any cu118+ wheel; the official repo targets PyTorch 2.x with CUDA 11.8.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TORCH="${TORCH_VERSION:-2.2.2}"; CUDA="${CUDA_TAG:-cu118}"; PYV="${PYTHON_VERSION:-3.10}"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda env list | grep -q '^multignn ' || conda create -y -n multignn python="$PYV"
  conda activate multignn
else
  PY="$(command -v python3.10 || command -v python3.11 || command -v python3)"
  [ -d "$ROOT/.venv-gpu" ] || "$PY" -m venv "$ROOT/.venv-gpu"
  # shellcheck disable=SC1091
  source "$ROOT/.venv-gpu/bin/activate"
fi
python --version
pip install -q --upgrade pip
pip install "torch==${TORCH}" --index-url "https://download.pytorch.org/whl/${CUDA}"
pip install "torch_geometric==2.5.3"
pip install pyg_lib torch_scatter torch_sparse -f "https://data.pyg.org/whl/torch-${TORCH%.*}.0+${CUDA}.html"
pip install pandas numpy scikit-learn tqdm wandb munch datatable duckdb pyarrow pyyaml nbformat
pip install -e "$ROOT"

python - <<'PY'
import torch
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu visible:", torch.cuda.is_available())
assert torch.cuda.is_available(), "no CUDA GPU visible to PyTorch"
print("device:", torch.cuda.get_device_name(0), f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)")
d = Data(x=torch.ones(50, 1), edge_index=torch.randint(0, 50, (2, 400)), edge_attr=torch.rand(400, 3), y=torch.randint(0, 2, (400,)))
b = next(iter(LinkNeighborLoader(d, num_neighbors=[5, 5], batch_size=32, shuffle=True)))
print("LinkNeighborLoader ok:", b)
print("CUDA op ok:", float(torch.nn.Linear(1, 1).cuda()(torch.ones(1, 1).cuda())) is not None)
PY
echo "environment ready"

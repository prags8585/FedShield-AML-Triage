"""GPU + PyG smoke test for the baseline environment (used by lab_setup.sh / lab_setup.ps1)."""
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

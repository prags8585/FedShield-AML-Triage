"""Federated training (steps 3A.5 - 3A.7): FedAvg / FedProx over simulated branch clients.

The server only ever receives a `ClientUpdate`: model weights, a sample count and scalar numbers. `Server.receive` refuses anything else and
logs what crossed the boundary, so "no raw records leave a client" is checked at run time. This is privacy by construction of the simulation,
with no formal guarantee (no differential privacy, no secure aggregation).
"""
from dataclasses import dataclass, field

import numpy as np
import torch


def to_device(view, device):
    return (torch.from_numpy(view.cont).to(device), torch.from_numpy(view.cat).to(device),
            torch.from_numpy(view.mask).to(device), torch.from_numpy(view.y.astype(np.float32)).to(device))


def train_epoch(model, data, opt, rng, batch_size, pos_weight, global_params=None, mu=0.0):
    """One pass over one party's data. With mu > 0 adds the FedProx term mu/2 * ||w - w_global||^2."""
    cont, cat, mask, y = data
    model.train()
    order = torch.from_numpy(rng.permutation(len(y))).to(y.device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight), device=y.device))
    total = torch.zeros((), device=y.device)
    for b in order.split(batch_size):
        loss = loss_fn(model(cont[b], cat[b], mask[b]), y[b])
        if mu > 0:
            loss = loss + 0.5 * mu * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.detach() * len(b)
    return float(total) / len(y)


@torch.no_grad()
def predict(model, data, batch_size=2048):
    cont, cat, mask, _ = data
    model.eval()
    return np.concatenate([torch.sigmoid(model(cont[i:i + batch_size], cat[i:i + batch_size], mask[i:i + batch_size])).cpu().numpy()
                           for i in range(0, len(cont), batch_size)]).astype(np.float64)


@dataclass
class ClientUpdate:
    client: str
    weights: dict                          # name -> tensor, exactly the model's state
    n_samples: int
    scalars: dict = field(default_factory=dict)


class Server:
    def __init__(self, model):
        self.model = model
        self.log = []                      # one entry per message that crossed the client boundary

    def broadcast(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def receive(self, u):
        shapes = {k: v.shape for k, v in self.model.state_dict().items()}
        if set(u.weights) != set(shapes) or any(not torch.is_tensor(v) or v.shape != shapes[k] for k, v in u.weights.items()):
            raise ValueError("a client update may only contain the model's own weight tensors")
        if any(not isinstance(v, (int, float)) for v in u.scalars.values()) or not isinstance(u.n_samples, int):
            raise ValueError("besides weights a client may only send scalar numbers")
        self.log.append({"client": u.client, "tensors": len(u.weights), "values": int(sum(v.numel() for v in u.weights.values())),
                         "bytes": int(sum(v.numel() * v.element_size() for v in u.weights.values())), "n_samples": u.n_samples, "scalars": dict(u.scalars)})
        return u

    def aggregate(self, updates):
        """FedAvg: weights averaged in proportion to each client's number of samples."""
        total = sum(u.n_samples for u in updates)
        avg = {k: sum(u.weights[k] * (u.n_samples / total) for u in updates) for k in updates[0].weights}
        self.model.load_state_dict(avg)

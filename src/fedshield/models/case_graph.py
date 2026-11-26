"""GIN-style graph network on the graph of ONE case (accounts = nodes, transactions = directed edges), a comparison model for the Transformer.

It receives exactly the same inputs as the Transformer. Each layer sends messages along every transaction in both directions (separate weights,
as in the reverse message passing of Egressy et al.) and updates the transaction (edge) state. This is NOT the paper's GIN baseline, which scores
single transactions inside the whole transaction graph.
"""
import torch
from torch import nn

from fedshield.data.views import CONT_NAMES
from fedshield.models.fed_transformer import MAX_LOCAL_ACCOUNTS


def _mlp(i, d):
    return nn.Sequential(nn.Linear(i, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))


class GINLayer(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.node = _mlp(3 * d, d)
        self.edge = _mlp(3 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, s, r, m):
        pick = lambda idx: torch.gather(h, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        hs, hr = pick(s), pick(r)

        def gather_to(idx, msg):
            return torch.zeros_like(h).scatter_add(1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]), msg * m)

        incoming = gather_to(r, torch.relu(hs + e))          # sender -> receiver
        outgoing = gather_to(s, torch.relu(hr + e))          # receiver -> sender
        h = h + self.drop(self.node(torch.cat([(1 + self.eps) * h, incoming, outgoing], -1)))
        e = e + self.drop(self.edge(torch.cat([e, pick(s), pick(r)], -1))) * m
        return h, e


class CaseGraphNet(nn.Module):
    def __init__(self, n_currencies, n_formats, d=64, layers=2, dropout=0.1, use_payment_format=False, **unused):
        super().__init__()
        self.cont = nn.Linear(len(CONT_NAMES), d)
        self.cur_r = nn.Embedding(n_currencies, d)
        self.cur_p = nn.Embedding(n_currencies, d)
        self.fmt = nn.Embedding(n_formats, d) if use_payment_format else None
        self.to_client = nn.Embedding(3, d)
        self.node0 = nn.Parameter(torch.ones(1, 1, d) / d)
        self.layers = nn.ModuleList(GINLayer(d, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, cont, cat, mask):
        e = self.cont(cont) + self.cur_r(cat[..., 0]) + self.cur_p(cat[..., 1]) + self.to_client(cat[..., 3])
        if self.fmt is not None:
            e = e + self.fmt(cat[..., 2])
        m = mask.unsqueeze(-1).to(e.dtype)
        e = e * m
        s, r = cat[..., 4], cat[..., 5]
        used = torch.zeros(len(cont), MAX_LOCAL_ACCOUNTS, device=cont.device)
        used = used.scatter_add(1, s, m[..., 0]).scatter_add(1, r, m[..., 0]).gt(0).unsqueeze(-1).to(e.dtype)
        h = self.node0.expand(len(cont), MAX_LOCAL_ACCOUNTS, -1) * used
        for layer in self.layers:
            h, e = layer(h, e, s, r, m)
            h = h * used
        pooled = [(e * m).sum(1) / m.sum(1), e.masked_fill(~mask.unsqueeze(-1), -1e4).amax(1),
                  (h * used).sum(1) / used.sum(1), h.masked_fill(used == 0, -1e4).amax(1)]
        return self.head(torch.cat(pooled, -1)).squeeze(-1)

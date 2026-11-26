"""Compact temporal Transformer over the transactions of one case (step 3A.2).

Each transaction is a token: amounts, time gaps and flags (continuous), currencies and the counterparty branch (embedded), and the two
accounts as case-local numbers. Time enters twice: as gap features and as a learned periodic encoding of the time since the first transaction
(Time2Vec style). A class token summarises the case; its output is the case logit.
"""
import torch
from torch import nn

from fedshield.data.views import CONT_NAMES

MAX_LOCAL_ACCOUNTS = 64
T_COL = CONT_NAMES.index("log minutes since first")


class CaseTransformer(nn.Module):
    def __init__(self, n_currencies, n_formats, d=64, layers=2, heads=4, dropout=0.1, use_payment_format=False, n_time=8):
        super().__init__()
        self.use_payment_format = use_payment_format
        self.cont = nn.Linear(len(CONT_NAMES), d)
        self.time_w = nn.Linear(1, n_time)
        self.time_out = nn.Linear(n_time, d)
        self.cur_r = nn.Embedding(n_currencies, d)
        self.cur_p = nn.Embedding(n_currencies, d)
        self.fmt = nn.Embedding(n_formats, d) if use_payment_format else None
        self.to_client = nn.Embedding(3, d)
        self.sender = nn.Embedding(MAX_LOCAL_ACCOUNTS, d)
        self.receiver = nn.Embedding(MAX_LOCAL_ACCOUNTS, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)
        for e in (self.cur_r, self.cur_p, self.to_client, self.sender, self.receiver):
            nn.init.normal_(e.weight, std=0.1)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, cont, cat, mask):
        t = self.time_w(cont[..., T_COL:T_COL + 1])
        x = (self.cont(cont) + self.time_out(torch.cat([t[..., :1], torch.sin(t[..., 1:])], dim=-1))
             + self.cur_r(cat[..., 0]) + self.cur_p(cat[..., 1]) + self.to_client(cat[..., 3])
             + self.sender(cat[..., 4]) + self.receiver(cat[..., 5]))
        if self.fmt is not None:
            x = x + self.fmt(cat[..., 2])
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], dim=1)
        return self.head(self.encoder(x, src_key_padding_mask=pad)[:, 0]).squeeze(-1)

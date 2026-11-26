"""Sequence view of the case benchmark: what one party SEES of each case, as model-ready arrays.

A "view" is either the full case (centralized) or, for one branch, only the transactions that branch's banks SENT (rule D1). A branch's
fragment is re-numbered and re-timed from its own rows only, so nothing about the other branches' transactions leaks into it.
"""
from dataclasses import dataclass

import numpy as np

SHAPE_FEATURES = ["n_txn", "n_accounts", "n_senders", "n_receivers", "n_banks", "n_clients", "cross_client_share", "duration_h", "log_amt"]
SPLITS = {"train": 0, "val": 1, "test": 2}
CLIENTS = ["US-domestic", "Europe", "RestOfWorld"]
CONT_NAMES = ["amount received (z, per currency)", "amount paid (z, per currency)", "log minutes since previous", "log minutes since first",
              "same currency", "crosses banks", "crosses branches", "sender = receiver", "log sender sends in view", "log receiver receives in view",
              "log sender receives in view", "log receiver sends in view"]


def local_ids(sender, receiver):
    """Number the accounts of one case 0,1,2,... in order of first appearance (sender before receiver, transaction by transaction)."""
    flat = np.stack([sender, receiver], axis=1).ravel()
    _, first, inv = np.unique(flat, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    ids = rank[inv].reshape(-1, 2)
    return ids[:, 0].astype(np.int16), ids[:, 1].astype(np.int16)


@dataclass
class View:
    """Padded arrays, one row per (case or fragment)."""
    case: np.ndarray        # index of the case each row belongs to
    y: np.ndarray           # case label
    cont: np.ndarray        # (n, L, len(CONT_NAMES)) float32
    cat: np.ndarray         # (n, L, 6) int64: cur_received, cur_paid, payment_format, to_client, sender id, receiver id
    mask: np.ndarray        # (n, L) bool, True = real transaction

    def __len__(self):
        return len(self.y)

    def subset(self, keep):
        return View(self.case[keep], self.y[keep], self.cont[keep], self.cat[keep], self.mask[keep])


# feature groups that can be removed for the "what does the model rely on" study: (continuous columns, categorical columns) set to zero
DROP_GROUPS = {"amounts": ((0, 1), ()), "time": ((2, 3), ()), "branches": ((5, 6), (3,)), "accounts": ((7, 8, 9, 10, 11), (4, 5))}


class Cases:
    def __init__(self, path, drop=()):
        self.drop = tuple(drop)
        with np.load(path) as z:
            self.a = {k: z[k] for k in z.files}
        self.n_cases = len(self.a["label"])
        self.label, self.split = self.a["label"].astype(np.int64), self.a["split"]
        self.max_len = int(np.diff(self.a["ptr"]).max())
        self.n_currencies, self.n_formats = len(self.a["currencies"]), len(self.a["payment_formats"])
        self.case_of_row = np.repeat(np.arange(self.n_cases), np.diff(self.a["ptr"]))

    def indices(self, split):
        return np.flatnonzero(self.split == SPLITS[split])

    def view(self, split, client=None):
        """All cases of a split as one party sees them. client=None: full case. client=k: only rows sent by branch k; cases with none are absent."""
        a = self.a
        keep = self.split[self.case_of_row] == SPLITS[split]
        if client is not None:
            keep &= a["from_client"] == client
        rows = np.flatnonzero(keep)
        cases, start, count = np.unique(self.case_of_row[rows], return_index=True, return_counts=True)
        n, L = len(cases), self.max_len
        i = np.repeat(np.arange(n), count)                       # view row of each transaction
        j = np.arange(len(rows)) - np.repeat(start, count)       # position inside it

        cr, cp = a["cur_received"][rows].astype(np.int64), a["cur_paid"][rows].astype(np.int64)
        z = lambda amt, cur, st: np.clip((np.log1p(amt) - st[cur, 0]) / np.maximum(st[cur, 1], 1e-6), -10, 10)
        t = a["minutes"][rows].astype(np.float64)
        t0 = np.repeat(t[start], count)
        prev = np.where(j == 0, t, np.concatenate([[0.0], t[:-1]])) if len(t) else t
        snd, rcv = a["sender"][rows].astype(np.int64), a["receiver"][rows].astype(np.int64)
        if client is not None:                                    # re-number accounts using only this fragment's rows
            snd, rcv = snd.copy(), rcv.copy()
            for s, c in zip(start, count):
                snd[s:s + c], rcv[s:s + c] = local_ids(snd[s:s + c], rcv[s:s + c])
        K = int(max(snd.max(initial=0), rcv.max(initial=0))) + 1
        sends = np.bincount(i * K + snd, minlength=n * K)
        recvs = np.bincount(i * K + rcv, minlength=n * K)
        lg = lambda v: np.log1p(v) / 3.0
        cont = np.stack([
            z(a["amount_received"][rows], cr, a["stats_received"]), z(a["amount_paid"][rows], cp, a["stats_paid"]),
            np.log1p(t - prev) / 8.0, np.log1p(t - t0) / 8.0, (cr == cp).astype(float),
            a["cross_bank"][rows].astype(float), (a["from_client"][rows] != a["to_client"][rows]).astype(float), (snd == rcv).astype(float),
            lg(sends[i * K + snd]), lg(recvs[i * K + rcv]), lg(recvs[i * K + snd]), lg(sends[i * K + rcv])], axis=1)

        out_cont = np.zeros((n, L, cont.shape[1]), np.float32)
        out_cat = np.zeros((n, L, 6), np.int64)
        mask = np.zeros((n, L), bool)
        out_cont[i, j] = cont
        out_cat[i, j] = np.stack([cr, cp, a["payment_format"][rows], a["to_client"][rows], snd, rcv], axis=1)
        mask[i, j] = True
        for group in self.drop:
            c_cols, k_cols = DROP_GROUPS[group]
            out_cont[..., list(c_cols)] = 0
            out_cat[..., list(k_cols)] = 0
        return View(cases, self.label[cases], out_cont, out_cat, mask)

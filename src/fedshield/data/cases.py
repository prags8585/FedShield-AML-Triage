"""D2 (Final): cases. Positive case = one scenario (its 3,209 pattern transactions overall).
Negative case = a sampled benign neighbourhood matched to a positive's size and duration.

Design notes (v1):
- negatives use ACH transactions only: every scenario transaction is ACH (3,208 of 3,209), so a
  non-ACH negative would be separable by payment format alone
- negatives come from the dense period (before the Sep-11 tail, which is 59% laundering)
- a negative never contains a laundering-labelled or scenario transaction
- splits are decided BEFORE sampling; a negative stays inside its split's time range
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

STRUCTURING_LIKE = {"FAN-OUT", "FAN-IN", "SCATTER-GATHER", "GATHER-SCATTER"}  # D3 proxy


def scenario_groups(scen_acct: pd.DataFrame) -> pd.DataFrame:
    """Group scenarios that share any account (connected components).
    scen_acct: columns scenario_id, acct. Returns scenario_id, group_id."""
    sid, sidx = np.unique(scen_acct.scenario_id.values, return_inverse=True)
    _, aidx = np.unique(scen_acct.acct.values, return_inverse=True)
    n_s, n_a = len(sid), int(aidx.max()) + 1
    adj = coo_matrix((np.ones(len(sidx)), (sidx, n_s + aidx)), shape=(n_s + n_a, n_s + n_a))
    _, lab = connected_components(adj, directed=False)
    return pd.DataFrame({"scenario_id": sid, "group_id": pd.factorize(lab[:n_s])[0]})


def assign_group_splits(group_size: pd.Series, fracs=(0.6, 0.2, 0.2), seed: int = 42) -> pd.Series:
    """Randomly assign whole account-connected groups to train/val/test so each split holds its share of
    SCENARIOS. The largest group (449 of 2,756 scenarios in HI-Medium) cannot be divided without sharing
    accounts, so it is pinned to train; the rest are shuffled with a fixed seed.

    Why not time-forward: the simulator's late-period cutoff truncates late-starting scenarios, so a
    time-forward split makes the test set mostly partial scenarios (60% vs 13% in val) and the shift
    between val and test breaks model selection. group_size: index = group_id."""
    rng = np.random.default_rng(seed)
    biggest = group_size.idxmax()
    rest = [g for g in group_size.index if g != biggest]
    order = [biggest] + [rest[i] for i in rng.permutation(len(rest))]
    total = float(group_size.sum())
    cuts = (fracs[0] * total, (fracs[0] + fracs[1]) * total)
    out, cum = {}, 0.0
    for g in order:
        out[g] = "train" if cum < cuts[0] else ("val" if cum < cuts[1] else "test")
        cum += float(group_size[g])
    return pd.Series(out).sort_index()


class NegativeSampler:
    """Grows benign neighbourhoods by random walk over shared accounts inside a time window."""

    def __init__(self, ts_min, s_idx, r_idx, txn_id, bank_f, bank_t, cl_f, cl_t):
        order = np.lexsort((txn_id, ts_min))
        self.ts, self.s, self.r, self.txn_id = ts_min[order], s_idx[order], r_idx[order], txn_id[order]
        self.bf, self.bt, self.cf, self.ct = bank_f[order], bank_t[order], cl_f[order], cl_t[order]
        n_acct = int(max(self.s.max(), self.r.max())) + 1
        acct_all = np.concatenate([self.s, self.r])
        pos_all = np.concatenate([np.arange(len(self.s)), np.arange(len(self.s))])
        o = np.lexsort((pos_all, acct_all))             # by account, then time
        self.pos_sorted = pos_all[o]
        self.times_sorted = self.ts[self.pos_sorted]
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(acct_all, minlength=n_acct))])
        self.blocked = np.zeros(len(self.ts), dtype=bool)   # transactions already used by another split's negatives

    def sample(self, rng, n_target, dur_min, lo_range, hi_range, max_steps=200, seed_window=None):
        s_lo, s_hi = (lo_range, hi_range) if seed_window is None else seed_window
        a, b = np.searchsorted(self.ts, s_lo, "left"), np.searchsorted(self.ts, s_hi, "right")
        if b <= a:                       # no transactions near the template's start: fall back to the full range
            a, b = np.searchsorted(self.ts, lo_range, "left"), np.searchsorted(self.ts, hi_range, "right")
        if b <= a:
            return None
        seed = int(rng.integers(a, b))
        if self.blocked[seed]:
            return None
        t0 = self.ts[seed]
        lo, hi = max(lo_range, t0 - dur_min), min(hi_range, t0 + dur_min)
        chosen, frontier = {seed}, [int(self.s[seed]), int(self.r[seed])]
        steps = 0
        while len(chosen) < n_target and frontier and steps < max_steps:
            steps += 1
            acct = frontier.pop(int(rng.integers(len(frontier))))
            s0, s1 = self.indptr[acct], self.indptr[acct + 1]
            if s1 == s0:
                continue
            times = self.times_sorted[s0:s1]
            i0, i1 = np.searchsorted(times, lo, "left"), np.searchsorted(times, hi, "right")
            if i1 <= i0:
                continue
            k = min(n_target - len(chosen), int(rng.integers(1, 3)))
            picks = np.unique(rng.integers(0, i1 - i0, size=k))
            for j in picks:
                p = int(self.pos_sorted[s0 + i0 + j])
                if p not in chosen and not self.blocked[p]:
                    chosen.add(p)
                    frontier += [int(self.s[p]), int(self.r[p])]
        return sorted(chosen)

    def descriptors(self, positions):
        p = np.asarray(positions)
        return {"n_txn": len(p),
                "n_accounts": len(np.unique(np.concatenate([self.s[p], self.r[p]]))),
                "n_banks": len(np.unique(np.concatenate([self.bf[p], self.bt[p]]))),
                "n_clients": len(np.unique(np.concatenate([self.cf[p], self.ct[p]]))),
                "duration_h": float(self.ts[p].max() - self.ts[p].min()) / 60.0}

    @staticmethod
    def distance(d, target):
        """Relative mismatch to the template's shape (0 = identical)."""
        rel = lambda a, b: abs(a - b) / max(b, 1)
        # n_clients is deliberately NOT matched: cross-client spread is the project's signal
        return (rel(d["n_txn"], target["n_txn"]) + rel(d["n_accounts"], target["n_accounts"])
                + rel(d["n_banks"], target["n_banks"])
                + abs(np.log1p(d["duration_h"]) - np.log1p(target["duration_h"])) / 2.0)

    def sample_matched(self, rng, target, lo_range, hi_range, attempts=100, tol=0.5, seed_window=None):
        """Draw up to `attempts` neighbourhoods; return the one closest to the template's shape."""
        best, best_d = None, np.inf
        for _ in range(attempts):
            c = self.sample(rng, int(target["n_txn"]), int(target["duration_h"] * 60), lo_range, hi_range, seed_window=seed_window)
            if c is None:
                continue
            dist = self.distance(self.descriptors(c), target)
            if dist < best_d:
                best, best_d = c, dist
            if best_d <= tol:
                break
        return best, best_d

    def txn_ids(self, positions):
        return self.txn_id[np.asarray(positions)]

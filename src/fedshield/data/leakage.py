"""Leakage and artifact checks run on the frozen dataset (Step 1.10).
Hard checks must pass or the build fails. Info checks are reported, not enforced."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score


def _chk(name, passed, detail, hard=True):
    return {"check": name, "passed": bool(passed), "hard": hard, "detail": detail}


def run_checks(con, split_ranges: dict) -> list:
    """con must have views: txn (transactions_v1), cases, case_txn, scen (scenarios_v1).
    split_ranges: {'train': (lo, hi), 'val': ..., 'test': ...} as pandas Timestamps [lo, hi)."""
    q = lambda s: con.execute(s).df()
    out = []

    n = q("SELECT count(*) c FROM (SELECT scenario_id FROM cases WHERE label=1 GROUP BY 1 HAVING count(DISTINCT split)>1)").c[0]
    out.append(_chk("scenario_in_exactly_one_split", n == 0, f"{n} scenarios in >1 split"))

    n = q("SELECT count(*) c FROM (SELECT group_id FROM scen GROUP BY 1 HAVING count(DISTINCT split)>1)").c[0]
    out.append(_chk("scenario_group_in_exactly_one_split", n == 0, f"{n} groups in >1 split"))

    acc = q("""SELECT split, tok FROM (
                 SELECT c.split, t.sender_tok tok FROM cases c JOIN case_txn ct USING (case_id) JOIN txn t USING (txn_id) WHERE c.label=1
                 UNION SELECT c.split, t.receiver_tok FROM cases c JOIN case_txn ct USING (case_id) JOIN txn t USING (txn_id) WHERE c.label=1)""")
    sets = {s: set(g.tok) for s, g in acc.groupby("split")}
    ov = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")) if a in sets and b in sets}
    out.append(_chk("positive_accounts_disjoint_across_splits", all(v == 0 for v in ov.values()), f"shared accounts: {ov}"))

    n = q("""SELECT count(*) c FROM case_txn ct JOIN cases c USING (case_id) JOIN txn t USING (txn_id)
             WHERE c.label=0 AND (t.is_laundering=1 OR t.scenario_id IS NOT NULL)""").c[0]
    out.append(_chk("negatives_contain_no_laundering_or_scenario_txn", n == 0, f"{n} offending rows"))

    n = q("SELECT count(*) c FROM (SELECT txn_id FROM case_txn ct JOIN cases c USING (case_id) GROUP BY 1 HAVING count(DISTINCT c.split)>1)").c[0]
    out.append(_chk("no_txn_in_cases_of_two_splits", n == 0, f"{n} transactions shared across splits"))

    bad = 0
    for s, (lo, hi) in split_ranges.items():
        bad += q(f"""SELECT count(*) c FROM case_txn ct JOIN cases c USING (case_id) JOIN txn t USING (txn_id)
                     WHERE c.label=0 AND c.split='{s}' AND NOT (t.timestamp >= TIMESTAMP '{lo}' AND t.timestamp < TIMESTAMP '{hi}')""").c[0]
    out.append(_chk("negatives_inside_their_split_time_range", bad == 0, f"{bad} negative txns outside range"))

    n = q("SELECT count(*) c FROM txn t JOIN scen s USING (scenario_id) WHERE t.split_fedshield<>s.split").c[0]
    out.append(_chk("scenario_txns_inherit_group_split", n == 0, f"{n} mismatches"))

    n = q("SELECT count(*) c FROM case_txn ct JOIN txn t USING (txn_id) WHERE t.period='tail'").c[0]
    out.append(_chk("no_tail_transactions_in_cases", n == 0, f"{n} tail transactions inside cases"))

    n = q("SELECT count(*) c FROM txn t JOIN acct_split a ON a.aid = t.sender_aid WHERE t.split_fedshield <> a.split").c[0]
    out.append(_chk("scenario_account_txns_inherit_group_split", n == 0, f"{n} transactions of scenario accounts in another split"))

    tcols = set(q("DESCRIBE SELECT * FROM txn").column_name)
    ccols = list(q("DESCRIBE SELECT * FROM cases").column_name)
    bad = sorted(({"rn"} & tcols) | {c for c in ccols if c.endswith("_1")})
    out.append(_chk("no_stray_or_clock_columns", not bad, f"stray columns: {bad}" if bad else "no hidden-clock or duplicate columns"))

    n = q("SELECT count(*) c FROM cases WHERE label=0 AND (n_txn<1 OR n_txn IS NULL)").c[0]
    out.append(_chk("no_empty_negative_cases", n == 0, f"{n} empty"))

    # ---- informational
    tr = q("SELECT split, round(100*avg(truncated::INT),1) pct, count(*) n FROM cases WHERE label=1 GROUP BY 1 ORDER BY 1")
    out.append(_chk("truncated_positives_share_by_split", True,
                    "% of positive cases truncated at the tail: " + ", ".join(f"{r.split} {r.pct}%" for r in tr.itertuples()), hard=False))
    ty = q("SELECT split, round(median(n_txn),1) med_txn, round(median(duration_h),1) med_dur FROM cases WHERE label=1 GROUP BY 1 ORDER BY 1")
    out.append(_chk("positive_shape_by_split", True,
                    "median txns / duration h: " + ", ".join(f"{r.split} {r.med_txn}/{r.med_dur}" for r in ty.itertuples()), hard=False))
    ent = q("""WITH a AS (SELECT c.split, t.sender_account acct, t.from_bank_id b FROM cases c JOIN case_txn ct USING (case_id) JOIN txn t USING (txn_id) WHERE c.label=1
                          UNION SELECT c.split, t.receiver_account, t.to_bank_id FROM cases c JOIN case_txn ct USING (case_id) JOIN txn t USING (txn_id) WHERE c.label=1)
               SELECT count(*) c FROM (SELECT ac.entity_id FROM a JOIN accts ac ON ac.account_number=a.acct AND ac.bank_id=a.b GROUP BY 1 HAVING count(DISTINCT a.split)>1)""").c[0]
    out.append(_chk("entities_spanning_positive_splits", True, f"{ent} entities own accounts in positive cases of >1 split (informational)", hard=False))

    # artifact audits: can case descriptors alone separate positives from negatives?
    d = q("""SELECT split, label, n_txn, n_accounts, n_senders, n_receivers, n_banks, n_clients, cross_client_share,
                    duration_h, ln(1+total_amount) log_amt FROM cases""")
    tr, te = d[d.split == "train"], d[d.split == "test"]
    if tr.label.nunique() == 2 and te.label.sum() > 0:
        base = te.label.mean()
        for name, feats, note in (
            ("audit_matched_shape", ["n_txn", "n_accounts", "n_banks", "duration_h"],
             "the 4 descriptors negatives were MATCHED on; should be near the base rate (construction artifact if high)"),
            ("audit_cross_branch_baseline", ["n_clients", "cross_client_share"],
             "cross-client spread alone: the 'cross-branch' signal, a baseline models must beat"),
            ("audit_all_shape", [c for c in d.columns if c not in ("split", "label")],
             "every descriptor together: a no-behaviour heuristic baseline")):
            m = HistGradientBoostingClassifier(random_state=0, max_iter=100).fit(tr[feats], tr.label)
            ap = average_precision_score(te.label, m.predict_proba(te[feats])[:, 1])
            out.append(_chk(name, True, f"test AUPRC {ap:.3f} vs base rate {base:.4f} ({ap / base:.0f}x) | {note}", hard=False))
    return out

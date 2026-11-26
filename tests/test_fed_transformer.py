"""Tests of the case-sequence view, the case metrics, the federated server's privacy check and one tiny end-to-end run on made-up cases."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fedshield.data.views import CONT_NAMES, SHAPE_FEATURES, Cases, local_ids          # noqa: E402
from fedshield.eval.metrics import aggregate_scores, ece, top_budget                    # noqa: E402
from fedshield.eval import report                                                       # noqa: E402
from fedshield.federated.core import ClientUpdate, Server                               # noqa: E402
from fedshield.models.fed_transformer import CaseTransformer                            # noqa: E402


def make_npz(path, n=240, seed=0):
    rng = np.random.default_rng(seed)
    split = np.arange(n) % 3
    label = (np.arange(n) % 8 < 2).astype(np.int8)
    length = rng.integers(2, 7, n)
    ptr = np.concatenate([[0], np.cumsum(length)])
    m = int(ptr[-1])
    case = np.repeat(np.arange(n), length)
    snd, rcv = np.zeros(m, np.int16), np.zeros(m, np.int16)
    for i in range(n):
        a, b = ptr[i], ptr[i + 1]
        snd[a:b], rcv[a:b] = local_ids(rng.integers(0, 5, b - a), rng.integers(0, 5, b - a))
    amount = np.exp(rng.normal(5 + 3 * label[case], 1))                      # positives move larger amounts: learnable
    minutes = np.concatenate([np.sort(rng.integers(0, 5000, k)) for k in length])
    minutes -= np.repeat(minutes[ptr[:-1]], length)
    from_client = rng.integers(0, 3, m).astype(np.int8)
    from_client[ptr[:-1]] = np.arange(n) // 3 % 3
    np.savez(path, ptr=ptr, minutes=minutes, amount_received=amount, amount_paid=amount, cur_received=np.zeros(m, np.int8), cur_paid=np.zeros(m, np.int8),
             payment_format=np.zeros(m, np.int8), from_client=from_client, to_client=rng.integers(0, 3, m).astype(np.int8),
             cross_bank=np.ones(m, np.int8), sender=snd, receiver=rcv, label=label, split=split.astype(np.int8),
             scenario_type=np.where(label == 1, 0, -1).astype(np.int8), structuring_like=label.astype(bool), shape=rng.random((n, len(SHAPE_FEATURES))),
             stats_received=np.array([[6.0, 2.0]]), stats_paid=np.array([[6.0, 2.0]]), currencies=np.array(["USD"]), payment_formats=np.array(["ACH"]),
             scenario_types=np.array(["CYCLE"]))
    return path


def test_local_ids_follow_first_appearance():
    s, r = local_ids(np.array([90, 7, 90]), np.array([7, 3, 3]))
    assert s.tolist() == [0, 1, 0] and r.tolist() == [1, 2, 2]


def test_a_branch_sees_only_its_own_rows(tmp_path):
    c = Cases(make_npz(tmp_path / "d.npz"))
    full = c.view("train")
    parts = [c.view("train", k) for k in range(3)]
    assert sum(p.mask.sum() for p in parts) == full.mask.sum()
    for k, p in enumerate(parts):
        for row, case in enumerate(p.case):
            rows = np.arange(c.a["ptr"][case], c.a["ptr"][case + 1])
            own = rows[c.a["from_client"][rows] == k]
            assert p.mask[row].sum() == len(own) > 0
            assert p.cont[row, 0, CONT_NAMES.index("log minutes since first")] == 0       # time restarts at the branch's first own row
            assert p.cat[row, 0, 4] == 0                                                  # accounts are re-numbered from the branch's own rows


def test_changing_another_branchs_rows_changes_nothing(tmp_path):
    c = Cases(make_npz(tmp_path / "d.npz"))
    before = c.view("train", 0)
    other = c.a["from_client"] != 0
    c.a["amount_received"] = np.where(other, 1e9, c.a["amount_received"])
    c.a["minutes"] = np.where(other, c.a["minutes"] + 99999, c.a["minutes"])
    after = c.view("train", 0)
    assert np.array_equal(before.cont, after.cont) and np.array_equal(before.cat, after.cat)


def test_metrics_helpers():
    s = aggregate_scores(3, np.array([0, 0, 2]), np.array([0.2, 0.6, 0.5]), np.array([3.0, 1.0, 1.0]), "weighted")
    assert s[0] == pytest.approx(0.3) and np.isnan(s[1]) and s[2] == 0.5
    assert aggregate_scores(1, np.array([0, 0]), np.array([0.5, 0.5]), np.ones(2), "noisy_or")[0] == pytest.approx(0.75)
    assert top_budget(np.arange(200.0), 1.0).sum() == 2 and top_budget(np.arange(200.0), 1.0)[-2:].all()
    assert ece(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0]), bins=2) == 0


def test_server_refuses_anything_but_weights_and_scalars(tmp_path):
    model = CaseTransformer(1, 1, d=8, layers=1, heads=2)
    server = Server(model)
    w = server.broadcast()
    server.receive(ClientUpdate("a", w, 10, {"loss": 0.1}))
    with pytest.raises(ValueError):
        server.receive(ClientUpdate("a", {**w, "raw_rows": torch.zeros(5, 3)}, 10))
    with pytest.raises(ValueError):
        server.receive(ClientUpdate("a", w, 10, {"rows": [1, 2, 3]}))
    assert len(server.log) == 1 and server.log[0]["values"] == sum(v.numel() for v in w.values())


def test_end_to_end_all_settings(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_case_baselines
    import run_fed_transformer
    data = make_npz(tmp_path / "d.npz")
    out = tmp_path / "runs"
    run_fed_transformer.main(["--data", str(data), "--out", str(out), "--seeds", "0", "--rounds", "2", "--device", "cpu"])
    run_case_baselines.main(["--data", str(data), "--out", str(out), "--seeds", "0"])
    runs = report.write(out, tmp_path / "t.md", tmp_path / "t.png")
    assert set(runs) == {k for k, _ in report.ROWS}
    log = (out / "fedavg" / "seed_0" / "comms_log.json").read_text()
    assert '"tensors"' in log and (tmp_path / "t.png").stat().st_size > 1000
    assert "FedAvg" in (tmp_path / "t.md").read_text()

import numpy as np
import pandas as pd

from fedshield.data.branches import build_bank_clients, region_of
from fedshield.data.cases import NegativeSampler, assign_group_splits, scenario_groups
from fedshield.data.tokenize import token


def test_scenario_groups_merge_on_shared_account():
    sa = pd.DataFrame({"scenario_id": [1, 1, 2, 2, 3], "acct": ["a", "b", "b", "c", "z"]})
    g = scenario_groups(sa).set_index("scenario_id").group_id
    assert g[1] == g[2] and g[3] != g[1]


def test_group_split_keeps_groups_whole_and_pins_largest_to_train():
    size = pd.Series([50, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5], index=range(11))
    s = assign_group_splits(size, (0.6, 0.2, 0.2), seed=1)
    assert s[0] == "train" and set(s) <= {"train", "val", "test"}
    assert set(s) == {"train", "val", "test"}
    assert s.equals(assign_group_splits(size, (0.6, 0.2, 0.2), seed=1))   # deterministic


def test_regions_and_clients():
    assert region_of("Germany Bank #945") == "Germany"
    assert region_of("National Bank of Laramie") == "US/other(named)"
    acc = pd.DataFrame({"bank_id": ["1", "2", "3"], "bank_name": ["National Bank of X", "Germany Bank #1", "China Bank #2"]})
    assert build_bank_clients(acc).set_index("bank_id").client_id.to_dict() == {"1": 0, "2": 1, "3": 2}


def test_token_is_salted_and_stable():
    assert token("10", "ABC", "s1") == token("10", "ABC", "s1")
    assert token("10", "ABC", "s1") != token("10", "ABC", "s2")
    assert token("10", "ABC", "s1") != token("11", "ABC", "s1")


def test_negative_sampler_respects_window_and_size():
    rng = np.random.default_rng(0)
    n = 500
    ts = np.sort(rng.integers(0, 10_000, n)).astype("int64")
    s, r = rng.integers(0, 60, n), rng.integers(0, 60, n)
    z = np.zeros(n, dtype="int64")
    smp = NegativeSampler(ts, s, r, np.arange(n), z, z, z, z)
    c = smp.sample(rng, 6, 600, 1000, 9000)
    assert c is not None and 1 <= len(c) <= 6
    assert smp.ts[c].min() >= 1000 and smp.ts[c].max() <= 9000
    smp.blocked[:] = True                       # everything blocked by an earlier split: nothing can be sampled
    assert smp.sample(rng, 6, 600, 1000, 9000) is None

from fedshield.baselines.gin import aggregate, argmax_val, official_best, parse_log, summarize

LOG = """2026-11-09 10:00:00,000 [INFO ] Random seed set as 1
2026-11-09 10:00:05,000 [INFO ] Train F1: 0.1000
2026-11-09 10:00:09,000 [INFO ] Validation F1: 0.3000
2026-11-09 10:00:12,000 [INFO ] Test F1: 0.3100
2026-11-09 10:10:05,000 [INFO ] Train F1: 0.2000
2026-11-09 10:10:09,000 [INFO ] Validation F1: 0.2000
2026-11-09 10:10:12,000 [INFO ] Test F1: 0.2100
2026-11-09 10:20:05,000 [INFO ] Train F1: 0.3000
2026-11-09 10:20:09,000 [INFO ] Validation F1: 0.4000
2026-11-09 10:20:12,000 [INFO ] Test F1: 0.4100
2026-11-09 10:30:05,000 [INFO ] Train F1: 0.3500
2026-11-09 10:30:09,000 [INFO ] Validation F1: 0.3900
2026-11-09 10:30:12,000 [INFO ] Test F1: 0.3800
2026-11-09 10:40:05,000 [INFO ] Train F1: 0.4000
"""   # the last epoch is incomplete (run still going)


def test_incomplete_epoch_is_dropped():
    ep = parse_log(LOG)
    assert [e["epoch"] for e in ep] == [0, 1, 2, 3]


def test_official_rule_quirks():
    ep = parse_log(LOG)
    # epoch 0 sets best_test but not best_val; epoch 1 (val 0.2 > 0) then takes over; epoch 2 (0.4 > 0.2) wins; epoch 3 (0.39) does not
    assert official_best(ep) == (2, 0.4, 0.41)
    assert argmax_val(ep) == (2, 0.4, 0.41)


def test_official_rule_differs_from_argmax_when_epoch0_is_best():
    log = LOG.replace("Validation F1: 0.4000", "Validation F1: 0.1000").replace("Validation F1: 0.3900", "Validation F1: 0.0500")
    ep = parse_log(log)
    assert official_best(ep)[0] == 1            # epoch 1 (val 0.2) is the last improvement over the running best seen from epoch 1 on
    assert argmax_val(ep)[0] == 0               # the strict rule would pick epoch 0


def test_summary_and_aggregate():
    s = summarize(LOG, {"seed": 1})
    assert s["epochs_completed"] == 4 and s["median_epoch_seconds"] == 600.0 and s["seed"] == 1
    a = aggregate([42.1, 42.3, 42.5, 42.2, 42.0])
    assert a["within_published_range"] and abs(a["mean"] - 42.22) < 1e-9
    assert not aggregate([28.7, 29.0])["within_published_range"]

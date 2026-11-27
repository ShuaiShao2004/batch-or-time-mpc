import numpy as np

from batch_or_time_mpc.stats import classify, crossover, crossover_bootstrap, hierarchical_ci, paired_log_ratio


def test_crossover_interpolates_in_log2():
    assert crossover([1, 2, 4, 8], [-1.0, -0.5, 0.5, 1.0]) == [2.0 ** 1.5]
    assert crossover([1, 2, 4], [1.0, 2.0, 3.0]) == []


def test_classify():
    assert classify(-0.05, 0.05) == "equivalent"
    assert classify(-0.5, -0.2) == "a_faster"
    assert classify(0.2, 0.5) == "b_faster"
    assert classify(-0.3, 0.3) == "inconclusive"


def test_paired_and_hierarchical():
    rng = np.random.default_rng(0)
    processes = [{"a": 2.0 * (1 + 0.01 * rng.normal(size=60)), "b": 1.0 * (1 + 0.01 * rng.normal(size=60))}
                 for _ in range(6)]
    point, low, high, count = paired_log_ratio(processes, "a", "b")
    assert count == 6 and low < np.log(2) < high and abs(point - np.log(2)) < 0.01
    median, low, high = hierarchical_ci([p["a"] for p in processes])
    assert low <= median <= high and abs(median - 2.0) < 0.02


def test_crossover_bootstrap_finds_known_crossing():
    rng = np.random.default_rng(1)
    paired = {}
    for B, ratio in ((1, 0.5), (4, 0.8), (16, 1.25), (64, 2.0)):
        paired[B] = [{"scan": ratio * np.exp(0.01 * rng.normal(size=40)), "serial": np.ones(40)} for _ in range(5)]
    result = crossover_bootstrap(paired, "scan", "serial", draws=200)
    assert 4 < result["B_star"][0] < 16 and result["truncated_fraction"] == 0

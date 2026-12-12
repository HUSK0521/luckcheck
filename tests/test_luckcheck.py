import numpy as np
import pytest

import luckcheck as lc


def test_bootstrap_matches_plain_mean_and_detects_direction():
    v = np.r_[np.full(60, 0.5), np.full(40, -0.2)]
    r = lc.bootstrap_p(v)
    assert r.mean == pytest.approx(v.mean()) and r.p == 0.0 and r.low < r.mean < r.high and r.n_blocks == 100
    assert lc.bootstrap_p(-v).p == 1.0


def test_blocks_widen_the_range_when_days_move_together():
    """同一週 7 天完全一樣:當成獨立會太有把握,用週當區塊範圍要變寬。"""
    week = np.random.default_rng(1).standard_normal(30)
    v, b = np.repeat(week, 7), np.repeat(np.arange(30), 7)
    alone, grouped = lc.bootstrap_p(v), lc.bootstrap_p(v, b)
    assert (grouped.high - grouped.low) > 2 * (alone.high - alone.low)


def test_p_is_about_right_with_many_blocks():
    """區塊夠多時,沒用的東西在 5% 門檻大約過 5%。"""
    assert lc.early_look_rate(200, 0.05, block=1, paths=4_000, n_boot=2_000) == pytest.approx(0.05, abs=0.015)


def test_early_look_is_far_looser_than_written():
    """只有 9 週時,寫 0.1% 的門檻實際會過約 1.2%。"""
    assert 0.008 < lc.early_look_rate(60, 0.001) < 0.017


def test_power_grows_with_effect_and_time():
    a, b, c = lc.power(0.0, 180), lc.power(0.1, 180), lc.power(0.1, 360)
    assert a < 0.1 < b < c


def test_lucky_passes():
    r = lc.lucky_passes([0.01] * 40 + [0.5] * 223)
    assert r["passed"] == 40 and r["expected_by_luck"] == pytest.approx(13.15) and r["luck_share"] == pytest.approx(0.329, abs=0.001)
    assert lc.lucky_passes([0.5, 0.9])["luck_share"] is None


def test_matching_removes_what_would_have_happened_anyway():
    """結果只跟特徵有關、跟事件無關 → 配對之後剩下的差要接近 0;單純比平均會誤以為有效。"""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 4_000)
    treated = rng.uniform(0, 1, 4_000) < x * 0.3                      # 特徵越高越容易發生
    y = 2 * x + rng.normal(0, 0.1, 4_000)
    assert y[treated].mean() - y[~treated].mean() > 0.3
    assert abs(lc.matched_excess(x[:, None], y, treated).mean()) < 0.02
    assert lc.matched_excess(x[:, None], y + treated, treated).mean() == pytest.approx(1, abs=0.02)


def test_repeated_values_match_their_own_kind():
    """特徵只有 0 / 1(例如會員):結果完全由會員決定、事件沒有效果 → 每一個配對差都要是 0。"""
    member = np.array([0.0] * 5 + [1.0] * 7)
    treated = np.arange(12) == 4
    assert lc.matched_excess(member[:, None], 10 * member, treated, k=4) == pytest.approx(0)


def test_few_blocks_warn():
    with pytest.warns(UserWarning, match="3 個區塊"):
        lc.bootstrap_p([0.01, 0.02, 0.005])


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        lc.matched_excess([[0.0], [np.nan], [1.0]], [0, 1, 2], [True, False, False], k=1)
    with pytest.raises(ValueError):
        lc.bootstrap_p([1.0, np.nan])
    with pytest.raises(ValueError):
        lc.lucky_passes([1.2])
    with pytest.raises(ValueError):
        lc.matched_excess([[0], [1]], [0, 1], [True, False], k=5)

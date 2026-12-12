"""luckcheck:這個結果,有多少可能只是運氣?

五個小工具,只需要 NumPy:
  bootstrap_p      平均是不是真的大於 0(以「區塊」重抽,同一週的資料不當成互相獨立)
  early_look_rate  中途看結果就下結論,完全沒用的東西實際會過幾成
  power            真的有效時,這段時間夠不夠看出來
  lucky_passes     測了一大堆題目,過關的裡面大約有幾個是運氣
  matched_excess   減掉條件最像的對照組,剩下多少
"""
import warnings
from dataclasses import dataclass

import numpy as np

__all__ = ["BootResult", "bootstrap_p", "early_look_rate", "power", "lucky_passes", "matched_excess"]
__version__ = "0.1.0"


@dataclass(frozen=True)
class BootResult:
    mean: float
    p: float            # 單尾:重抽後平均 <= 0 的比例
    low: float          # 95% 範圍
    high: float
    n_blocks: int


def _block_ids(n, block):
    return np.arange(n) // block


def _block_sums(x, ids):
    """x (..., 天) → 每個區塊的加總 (..., 區塊)、每個區塊幾天。"""
    k = int(ids[-1]) + 1
    sums = np.stack([x[..., ids == i].sum(-1) for i in range(k)], -1)
    return sums, np.bincount(ids).astype(float)


def _draws(rng, n_boot, k):
    """k 個區塊放回抽 k 個,做 n_boot 次 → 每個區塊被抽到幾次。"""
    w = np.zeros((n_boot, k))
    np.add.at(w, (np.repeat(np.arange(n_boot), k), rng.integers(0, k, n_boot * k)), 1)
    return w


def bootstrap_p(values, blocks=None, n_boot=10_000, seed=0):
    """區塊自助法檢定平均 > 0。

    values  每一筆的數字(每天的報酬、每個使用者的差異……)
    blocks  每一筆屬於哪個區塊(例如 ISO 週);不給 = 每筆各自獨立
    """
    v = np.asarray(values, float)
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("values 要是一維、不能是空的、不能有缺值")
    ids = np.arange(len(v)) if blocks is None else np.unique(np.asarray(blocks), return_inverse=True)[1]
    if len(ids) != len(v):
        raise ValueError("blocks 的長度要跟 values 一樣")
    sums, counts = np.bincount(ids, v), np.bincount(ids).astype(float)
    if len(sums) < 10:
        warnings.warn(f"只有 {len(sums)} 個區塊,p 值會比實際小很多,不要當真", stacklevel=2)
    i = np.random.default_rng(seed).integers(0, len(sums), (n_boot, len(sums)))
    m = sums[i].sum(1) / counts[i].sum(1)
    low, high = np.percentile(m, [2.5, 97.5])
    return BootResult(float(v.mean()), float((m <= 0).mean()), float(low), float(high), len(sums))


def _pass_rate(rng, x, alpha, block, n_boot):
    """每條路徑各做一次區塊自助檢定 → 過關(p < alpha)的比例。"""
    sums, counts = _block_sums(x, _block_ids(x.shape[1], block))
    w = _draws(rng, n_boot, sums.shape[1])
    days = w @ counts
    passed = [((s @ w.T) / days <= 0).mean(1) < alpha for s in np.array_split(sums, max(1, len(sums) // 1000))]
    return float(np.concatenate(passed).mean())


def early_look_rate(n_days, alpha, block=7, paths=20_000, n_boot=10_000, seed=0):
    """完全沒用(平均 0)的東西,在第 n_days 天用 p < alpha 判一次,實際會過關的比例。

    區塊很少的時候(例如只有 9 週),這個數字會比 alpha 大很多。
    """
    rng = np.random.default_rng(seed)
    return _pass_rate(rng, rng.standard_normal((paths, n_days)), alpha, block, n_boot)


def power(effect, n_days, alpha=0.05, block=7, paths=4_000, n_boot=4_000, seed=0):
    """真的有效時過關的機會。effect = 每天的平均 ÷ 每天的標準差(年化夏普 1 ≈ 1 / sqrt(365) = 0.052)。"""
    rng = np.random.default_rng(seed)
    return _pass_rate(rng, rng.standard_normal((paths, n_days)) + effect, alpha, block, n_boot)


def lucky_passes(p_values, alpha=0.05):
    """測了很多題:過了幾個、全靠運氣時預期幾個、過關的裡面最多約幾成是運氣。"""
    p = np.asarray(p_values, float)
    if len(p) == 0 or ((p < 0) | (p > 1)).any():
        raise ValueError("p 值要在 0 到 1 之間,而且至少一個")
    passed, expected = int((p < alpha).sum()), float(len(p) * alpha)
    return {"tests": len(p), "passed": passed, "expected_by_luck": expected, "luck_share": min(1.0, expected / passed) if passed else None}


def matched_excess(features, outcome, treated, k=5):
    """每個「有發生」的對象,減掉特徵最像的 k 個「沒發生」的對象 → 各自剩下的差。

    features 每列一個對象、每欄一個特徵;先換成百分位再算距離,所以單位不同也可以放在一起。
    """
    f, y, t = np.asarray(features, float), np.asarray(outcome, float), np.asarray(treated, bool)
    pool = np.flatnonzero(~t)
    if len(pool) < k:
        raise ValueError(f"沒發生的對象只有 {len(pool)} 個,不夠配 {k} 個")
    if not np.isfinite(f).all():
        raise ValueError("features 不能有缺值")
    # 值一樣的要同名次(取中間名次),不然 0 / 1 這種特徵會配到另一類
    rank = np.stack([np.searchsorted(s, c) + np.searchsorted(s, c, "right") for c, s in zip(f.T, np.sort(f, 0).T)], 1) / (2 * len(f))
    out = []
    for i in np.flatnonzero(t):
        near = pool[np.argsort(((rank[pool] - rank[i]) ** 2).sum(1), kind="stable")[:k]]
        out.append(y[i] - y[near].mean())
    return np.array(out)

# luckcheck

**這個結果，有多少可能只是運氣？**

[![測試](https://github.com/HUSK0521/luckcheck/actions/workflows/test.yml/badge.svg)](https://github.com/HUSK0521/luckcheck/actions/workflows/test.yml)

五個小工具，用來在相信一個「看起來有效」的結果之前先檢查一遍。適用 A/B 測試、成效分析、策略回測。只需要 NumPy。

```bash
pip install git+https://github.com/HUSK0521/luckcheck
```

## 中途看結果，代價有多大

「表現夠好就提早下結論」很常見。用完全沒有效果的模擬資料跑一遍，看 p < 0.001 的門檻實際會放過多少：

```python
from luckcheck import early_look_rate

early_look_rate(60, 0.001)     # 0.0123
```

| 第幾天看 | 以週為單位有幾塊 | 寫的誤判率 | 實際誤判率 |
|---|---|---|---|
| 60 | 9 | 0.1% | **約 1.2%** |
| 120 | 18 | 0.1% | 約 0.4% |
| 365 | 53 | 0.1% | 約 0.2% |

資料越少，重抽時越容易低估波動，門檻就越鬆。（模擬 20,000 次，換種子大約差 ±0.1 個百分點。）

## 這段時間夠不夠看出來

沒過關不等於沒有效果，也可能只是資料不夠。效果大小用「每天平均 ÷ 每天標準差」表示：

```python
from math import sqrt
from luckcheck import power

power(1 / sqrt(365), 180)      # 0.19:年化夏普 1,看 180 天只有兩成機會看得出來
power(3 / sqrt(365), 180)      # 0.70
```

## 測了很多題，過關的有幾個是運氣

```python
from luckcheck import lucky_passes

lucky_passes(p_values)
# {'tests': 263, 'passed': 40, 'expected_by_luck': 13.15, 'luck_share': 0.329}
```

## 同一週的資料不要當成互相獨立

```python
from luckcheck import bootstrap_p

bootstrap_p(daily_diff, blocks=iso_week)
# BootResult(mean=..., p=..., low=..., high=..., n_blocks=...)
```

`blocks` 給每一筆屬於哪一週（或哪個使用者、哪間店），重抽時整塊一起抽，範圍不會窄得不合理。區塊少於 10 個會發出警告：這時 p 值不可信。

## 扣掉「本來就會發生」的部分

```python
from luckcheck import matched_excess

matched_excess(features, outcome, treated, k=5).mean()
```

每個有發生的對象，去找特徵最像的 5 個沒發生的對象相減。測試裡有一個例子：直接比平均差 0.3 以上，配對之後差接近 0，因為差別全是特徵造成的。

## 限制

- `early_look_rate`、`power` 假設每天互相獨立、常態分布；真實資料尾巴更厚，結果當參考值。
- `lucky_passes` 假設所有題目都沒用，算出來的是運氣占比的上限，不是精確值。
- `matched_excess` 只能扣掉你放進去的特徵，沒放的扣不掉。

## 來由

這些是從我的研究系統整理出來的通用做法，實際用在哪裡、推翻了什麼，寫在[作品頁](https://husk0521.github.io/portfolio/)。程式與 AI（Claude）協作完成。

"""Bootstrap 信賴區間與配對比較（題數少時，用來判斷差距是不是真的）。
- bootstrap_ci：對每題的分數重複抽樣（有放回）上萬次，取平均的 2.5%／97.5% 分位數。
- paired_bootstrap：兩種設定在「同一批題目」上的差距；95% 區間不含 0，才說 A 和 B 有差。"""
import random


def bootstrap_ci(values, n=10000, seed=0, alpha=0.05):
    values = list(values)
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(values) / m, means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap(a, b, n=10000, seed=0, alpha=0.05):
    """回傳 (平均差 b-a, 下界, 上界, b 不比 a 好的比例≈單尾 p 值)。a、b 是同一批題目上的分數。"""
    assert len(a) == len(b)
    diffs = [y - x for x, y in zip(a, b)]
    mean, lo, hi = bootstrap_ci(diffs, n, seed, alpha)
    rng = random.Random(seed + 1)
    m = len(diffs)
    worse = sum(1 for _ in range(n) if sum(diffs[rng.randrange(m)] for _ in range(m)) <= 0)
    return mean, lo, hi, worse / n


def fmt_ci(mean, lo, hi, pct=True):
    if pct:
        return f"{mean:.0%}（95% CI {lo:.0%}～{hi:.0%}）"
    return f"{mean:.3f}（95% CI {lo:.3f}～{hi:.3f}）"

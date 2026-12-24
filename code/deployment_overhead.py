# -*- coding: utf-8 -*-
"""v3 新增表（部署开销对比）的实测计时（稳健版）。

测量三种机制选型方式在"单次决策"上的耗时：
  A 本文闭式查表法：闭式求 B* 与 E[u]，O(1)
  B 数值求解法：二分法 / brentq 求解合法标定参数（含尾概率积分），O(I)
  C 在线学习法：LinUCB 式 d 维岭回归更新（d×d 求解），O(d^3)

为抑制微秒级操作的测量噪声，每种方法重复 reps 次取**中位数**。
"""
import time
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

rng = np.random.default_rng(0)


def robust(fn, n, reps=9):
    ts = []
    for _ in range(reps):
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        ts.append((time.perf_counter() - t0) / n * 1e3)
    ts = np.array(ts)
    return float(np.median(ts)), float(ts.min()), float(ts.max())


# ---- A 本文闭式查表 ----
def closed_form():
    eps, delta, b = 0.5, 1e-5, 2.0
    B = (1.0 / eps) * np.log((np.exp(eps) - 1 + 2 * delta) / (2 * delta))
    s = 101.0
    Eu = (s / (s + b)) * (1 - np.exp(-B / b) * np.exp(-B / s)) / (1 - np.exp(-B / b))
    return B, Eu


# ---- B1 数值求解：二分法（80 步） ----
def numeric_bisect():
    eps, delta = 0.5, 1e-5

    def gap(sig):
        return (norm.cdf(1 / (2 * sig) - eps * sig)
                - np.exp(eps) * norm.cdf(-1 / (2 * sig) - eps * sig) - delta)

    lo, hi = 1e-3, 1e4
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---- B2 数值求解：brentq ----
def numeric_brentq():
    eps, delta = 0.5, 1e-5

    def gap(sig):
        return (norm.cdf(1 / (2 * sig) - eps * sig)
                - np.exp(eps) * norm.cdf(-1 / (2 * sig) - eps * sig) - delta)

    return brentq(gap, 1e-3, 1e4, xtol=1e-12)


# ---- C 在线学习：LinUCB d 维岭回归 ----
D = 6


def linucb_update():
    A = rng.standard_normal((D, D))
    M = A.T @ A + 1.0 * np.eye(D)
    b = rng.standard_normal(D)
    return np.linalg.solve(M, b)


if __name__ == "__main__":
    a, a0, a1 = robust(closed_form, 10000, reps=5)
    b1, b10, b11 = robust(numeric_bisect, 300, reps=5)
    b2, b20, b21 = robust(numeric_brentq, 500, reps=5)
    c, c0, c1 = robust(linucb_update, 10000, reps=5)
    lo_num = min(b1, b2)
    hi_num = max(b1, b2)
    print("A 闭式查表法      ms=%.4g  [%.4g, %.4g]" % (a, a0, a1))
    print("B 数值求解-二分法 ms=%.4g  [%.4g, %.4g]" % (b1, b10, b11))
    print("B 数值求解-brentq ms=%.4g  [%.4g, %.4g]" % (b2, b20, b21))
    print("C 在线学习更新    ms=%.4g  [%.4g, %.4g]  (d=%d)" % (c, c0, c1, D))
    print("数值求解 / 闭式   = %.0f ~ %.0f 倍" % (lo_num / a, hi_num / a))
    print("在线学习 / 闭式   = %.1f 倍" % (c / a))
    print("numpy", np.__version__)

"""sim 独立核验：Skellam 机制的正确 (eps,delta)-DP 核算（高效版）。

对比三种量：
  (A) 论文 v5 使用的量  Q_paper = sup_k [ e^eps S(k-1) - S(k) ]   （方向写反）
  (B) 正确的 hockey-stick  E_eps(P||Q) = sum_j max(0, g(j) - e^eps g(j-1))
  (C) 反向 hockey-stick    E_eps(Q||P) = sum_j max(0, g(j-1) - e^eps g(j))
真 delta = max(B, C)。敏感度 1（相邻查询平移 1 个格点）。
"""
import numpy as np
from scipy.special import ive
from scipy.stats import norm
from scipy.optimize import brentq
import sys

sys.stdout.reconfigure(encoding='utf-8')


def _grid(lam, nsig=9.0, pad=60):
    x = 2.0 * lam
    hi = int(np.ceil(2.0 * lam + nsig * np.sqrt(2.0 * lam) + pad))
    k = np.arange(-hi, hi + 1)
    g = ive(np.abs(k), x)
    g = g / g.sum()
    return k, g


def hs_forward(lam, eps):
    _, g = _grid(lam)
    gp = np.concatenate([[0.0], g[:-1]])
    return float(np.sum(np.maximum(0.0, g - np.exp(eps) * gp)))


def hs_reverse(lam, eps):
    _, g = _grid(lam)
    gp = np.concatenate([[0.0], g[:-1]])
    return float(np.sum(np.maximum(0.0, gp - np.exp(eps) * g)))


def paper_quantity(lam, eps):
    _, g = _grid(lam)
    S = np.cumsum(g)
    F = np.exp(eps) * S[:-1] - S[1:]
    return float(np.max(F))


def delta_true(lam, eps):
    return max(hs_forward(lam, eps), hs_reverse(lam, eps))


def min_lambda(eps, delta, hi=5e5):
    if delta_true(hi, eps) > delta:
        return float('nan')
    lo = 1e-6
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if delta_true(mid, eps) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def gauss_sigma(eps, delta):
    def dstar(sig):
        return (norm.cdf(1.0 / (2.0 * sig) - eps * sig)
                - np.exp(eps) * norm.cdf(-1.0 / (2.0 * sig) - eps * sig))
    lo, hi = 1e-4, 1e5
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if dstar(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


DELTA = 1e-5
if __name__ == '__main__':
    print('=' * 90)
    print('A. 论文量(A) vs 正确 hockey-stick(真delta)  固定 lambda, eps=1.0')
    print('=' * 90)
    print(f"{'lambda':>10} {'论文量(A)':>16} {'HS_fwd':>12} {'HS_rev':>12} {'真delta':>12} {'e^eps-1':>9}")
    for lam in [0.3960, 1.0, 2.0, 4.0, 8.0, 12.0, 25.0, 100.0, 1000.0, 10000.0]:
        A = paper_quantity(lam, 1.0)
        b, c = hs_forward(lam, 1.0), hs_reverse(lam, 1.0)
        print(f'{lam:>10.4f} {A:>16.6e} {b:>12.3e} {c:>12.3e} {max(b,c):>12.3e} {np.e-1:>9.4f}')

    print('\n' + '=' * 90)
    print('B. 正确标定：min lambda s.t. delta<=1e-5，及方差/通信对比')
    print('=' * 90)
    print(f"{'eps':>6} {'lam*':>12} {'Var_Sk=2lam':>14} {'Lap Var':>12} {'Gauss sig^2':>12} {'Sk/Lap':>8} {'Sk/Gauss':>9}")
    eps_grid = [0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5]
    tabB = []
    for eps in eps_grid:
        lam = min_lambda(eps, DELTA)
        var_sk = 2 * lam
        var_lap = 2.0 / eps ** 2
        sg2 = gauss_sigma(eps, DELTA) ** 2
        tabB.append((eps, lam, var_sk, var_lap, sg2))
        print(f'{eps:>6.2f} {lam:>12.4f} {var_sk:>14.4f} {var_lap:>12.4f} {sg2:>12.4f} '
              f'{var_sk/var_lap:>8.3f} {var_sk/sg2:>9.3f}')

    print('\n' + '=' * 90)
    print('C. 论文声称的"逐点标定 lambda"下的真实 delta（事件级）')
    print('=' * 90)
    print(f"{'eps':>6} {'lam_pointwise':>14} {'真delta':>14} {'是否<=1e-5':>10} {'delta_true(lam*,eps)':>20}")
    for eps in eps_grid:
        f = lambda l: ive(0, 2 * l) / ive(1, 2 * l) - np.exp(eps)
        lam_pw = brentq(f, 1e-3, 1e6)
        d = delta_true(lam_pw, eps)
        lam_star = min_lambda(eps, DELTA)
        d_ok = delta_true(lam_star, eps)
        print(f'{eps:>6.2f} {lam_pw:>14.4f} {d:>14.4e} {str(d <= 1e-5):>10} {d_ok:>20.4e}')

    print('\n' + '=' * 90)
    print('D. lambda->inf (eps=1.0): 确认真 delta -> 0')
    print('=' * 90)
    for lam in [10, 100, 1000, 10000, 100000]:
        print(f'  lambda={lam:>8}:  delta={delta_true(lam,1.0):.6e}')

    print('\n' + '=' * 90)
    print('E. 截断拉普拉斯：精确最小合法 B*（解析 + 数值 HS 交叉验证）')
    print('=' * 90)
    def trlap_exclusive(B, eps, df=1.0):
        b = df / eps
        u = np.exp(-B / b)
        return u * (np.exp(eps) - 1.0) / (2.0 * (1.0 - u))
    def B_star(eps, delta, df=1.0):
        b = df / eps
        return b * np.log((np.exp(eps) - 1.0 + 2 * delta) / (2 * delta))
    def B_min_paper(eps, delta, df=1.0):
        return df * (1.0 + np.log(1.0 / delta) / eps)
    def B_star_rev1(eps, delta, df=1.0):
        # 审稿人1的公式: Δf + (Δf/ε) ln(1/(2δ))
        return df + (df / eps) * np.log(1.0 / (2 * delta))
    print(f"{'eps':>6} {'B*(正确)':>12} {'B_min命题1':>12} {'保守幅度':>10} {'审稿1公式':>12} {'B*(审稿1)':>12}")
    for eps in eps_grid:
        bs = B_star(eps, DELTA)
        bm = B_min_paper(eps, DELTA)
        gap = (bm - bs) / bs * 100
        br = B_star_rev1(eps, DELTA)
        print(f'{eps:>6.2f} {bs:>12.4f} {bm:>12.4f} {gap:>9.1f}% {br:>12.4f} '
              f'{trlap_exclusive(br, eps):>12.3e}')

    print('\n  交叉验证（eps=1.0）：解析独占质量 vs 数值 hockey-stick 积分')
    def trunc_lap_hs(B, eps, df=1.0):
        b = df / eps
        C = 1.0 / (2 * b * (1 - np.exp(-B / b)))
        # p 支撑 [-B,B], q 支撑 [-B+df, B+df]
        # E_eps(p||q) = int max(0, p - e^eps q)
        xs = np.linspace(-B - 1, B + df + 1, 2000001)
        p = np.where(np.abs(xs) <= B, C * np.exp(-np.abs(xs) / b), 0.0)
        q = np.where(np.abs(xs - df) <= B, C * np.exp(-np.abs(xs - df) / b), 0.0)
        val = np.trapezoid(np.maximum(0.0, p - np.exp(eps) * q), xs)
        return val
    for B in [10.0, 11.0, 12.0, 15.0]:
        print(f'    B={B:>5}: 解析独占={trlap_exclusive(B,1.0):.6e}  数值HS={trunc_lap_hs(B,1.0):.6e}')
    print(f'  B* (eps=1, delta=1e-5) = {B_star(1.0, DELTA):.5f};  B_min = {B_min_paper(1.0, DELTA):.5f}; '
          f'审稿1 B = {B_star_rev1(1.0, DELTA):.5f}')

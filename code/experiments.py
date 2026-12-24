"""
sim 数据生成驱动：在 sim 主仿真内核之上，生成新增/修正实验，全部输出到 tables/。

sim 相对 v5 的核心修正（回应审稿意见 sim 的 F1/F2/F4/F5 与 M1/M4）：
  * F1   Skellam 隐私核算改回**事件级 hockey-stick 判据**：v5 的
         sup_k[e^ε S(k−1) − S(k)] 不是 DP 定义的量（方向与正部均错）。
         正确 δ(λ,ε)=max{Σ[g(j)−e^ε g(j−1)]_+, Σ[g(j−1)−e^ε g(j)]_+}，
         关于 λ 单调递减、λ→∞ 趋于 0，故 Skellam 在 δ_max=1e-5 下**合法**。
         机制库统一为 K=5（含 Skellam），全文实验动作空间一致。
  * F2   截断拉普拉斯精确最小合法截断参数 B* = (Δf/ε)·ln((e^ε−1+2δ)/(2δ))；
         v5 的 B* 与独占质量公式均错。命题 1 的 B_min 只是充分条件。
  * F5   全局累积预算实验：ε_total∈{1,3,10} 均分到 T 轮，重新评估机制可用性。
  * M4   统计校正（Holm-Bonferroni）、效应量（Cohen's d_z）、TOST 等价边界。

输出清单：
  29_skellam_privacy_ledger.md   —— Skellam 事件级隐私账本（含与 v5 错误口径对照）
  29b_skellam_pointwise_ratio.md —— 逐点判据为何不等价于 DP 判据的数值证据
  30_Bmin_tightness.md           —— 精确 B* 与命题 1 充分边界 B_min 的保守幅度
  42_global_budget_ledger.md     —— 全局预算账本
  43_global_budget_scenario.md   —— 全局预算下 15 算法实测
  44_holm_correction.md          —— Holm-Bonferroni 校正汇总
"""

import os
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# v8：统一出版级绘图风格（见 plot_style.py）
try:
    import plot_style as _PS
    _PS.apply()
    _PS_AVAILABLE = True
except Exception as _e:
    _PS_AVAILABLE = False
    print(f'[warn] plot_style 未生效（{_e}），回退默认样式')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 200
    plt.rcParams['savefig.bbox'] = 'tight'

from scipy import stats
from scipy.special import erfc, ive
from scipy.stats import norm as N
from scipy.stats import norm as sp_norm
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
PHOTO_DIR = ROOT.parent / 'results' / 'tables'
PHOTO_DIR.mkdir(exist_ok=True)

DELTA_F = 1.0
DELTA_MAX = 1e-5
COMM_MAX = 32.0
B_FIXED = 16.0
B_TRUNC = 16.0
K = 5
ALPHA = 0.8
MECHANISM_NAMES = ['拉普拉斯', '高斯', '离散高斯', 'Skellam', '截断拉普拉斯']
N_ROUNDS = 2000
N_SEEDS = 10
N_SEEDS_MAIN = 15


def write_md(path, title, headers, rows):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n')
        f.write('| ' + ' | '.join(headers) + ' |\n')
        f.write('| ' + ' | '.join(['---'] * len(headers)) + ' |\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')


def B_min(eps):
    """命题 1 的充分合法性边界。"""
    return DELTA_F * (1.0 + np.log(1.0 / DELTA_MAX) / eps)


def B_star(eps):
    """精确最小合法截断参数（sim 修正）。"""
    b = DELTA_F / eps
    return b * np.log((np.exp(eps) - 1.0 + 2.0 * DELTA_MAX) / (2.0 * DELTA_MAX))


def comm_bits_trlap(B):
    return int(np.ceil(np.log2(2 * B + 1)))


# ============================================================
# [M1/F1] Skellam 事件级隐私账本
# ============================================================

def _skellam_pmf_grid(lam, nsig=9.0, pad=80):
    x = 2.0 * lam
    hi = int(np.ceil(2.0 * lam + nsig * np.sqrt(2.0 * lam) + pad))
    k = np.arange(-hi, hi + 1)
    g = ive(np.abs(k), x)
    return k, g / g.sum()


def skellam_hs_delta(lam, eps):
    """正确的事件级 hockey-stick 泄漏量。"""
    _, g = _skellam_pmf_grid(lam)
    gp = np.concatenate([[0.0], g[:-1]])
    fwd = float(np.sum(np.maximum(0.0, g - np.exp(eps) * gp)))
    rev = float(np.sum(np.maximum(0.0, gp - np.exp(eps) * g)))
    return max(fwd, rev)


def skellam_paper_quantity(lam, eps):
    """v5 论文所用的错误量 sup_k[e^ε S(k−1) − S(k)]。"""
    _, g = _skellam_pmf_grid(lam)
    S = np.cumsum(g)
    return float(np.max(np.exp(eps) * S[:-1] - S[1:]))


def skellam_pointwise_lambda(eps):
    """v5 的"逐点判据"标定 λ：I_0(2λ)/I_1(2λ)=e^ε。"""
    return float(brentq(lambda l: ive(0, 2 * l) / ive(1, 2 * l) - np.exp(eps),
                        1e-4, 1e6))


def skellam_min_lambda(eps, delta=DELTA_MAX):
    """事件级标定：最小 λ 使 δ(λ,ε) ≤ delta。"""
    lo, hi = 1e-4, 5e4
    if skellam_hs_delta(hi, eps) > delta:
        # 大 λ 区用格点高斯闭式
        s = lambda l: np.sqrt(2 * l)
        f = lambda l: (sp_norm.cdf(1 / (2 * s(l)) - eps * s(l))
                       - np.exp(eps) * sp_norm.cdf(-1 / (2 * s(l)) - eps * s(l)))
        a, b = np.log(1.0), np.log(1e12)
        for _ in range(300):
            m = (a + b) / 2
            if f(np.exp(m)) > delta:
                a = m
            else:
                b = m
        return 1.02 * np.exp(b)
    for _ in range(70):
        mid = np.sqrt(lo * hi)
        if skellam_hs_delta(mid, eps) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def skellam_privacy_ledger(eps_grid=(0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5)):
    """[F1] 生成修正后的 Skellam 隐私账本，并保留 v5 错误口径作为对照。"""
    print('  [F1] Skellam 事件级隐私账本（修正）...')
    headers = ['ε', 'v5 逐点口径 λ', 'v5 逐点口径下真实 δ(事件级)',
               'v5 声称 δ 下界 e^ε−1', '**修正** 事件级标定 λ*',
               'δ(λ*,ε) 校验', 'Skellam 方差 2λ*', '拉普拉斯方差 2/ε²',
               '高斯方差 σ²', 'Skellam 是否合规(δ≤1e-5)']
    rows = []
    for eps in eps_grid:
        lam_pw = skellam_pointwise_lambda(eps)
        d_pw = skellam_hs_delta(lam_pw, eps)
        lam_star = skellam_min_lambda(eps)
        d_ok = skellam_hs_delta(lam_star, eps) if lam_star <= 5e4 else float('nan')
        # 高斯精确标定
        lo, hi = 1e-4, 1e5
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            dstar = (N.cdf(1 / (2 * mid) - eps * mid)
                     - np.exp(eps) * N.cdf(-1 / (2 * mid) - eps * mid))
            if dstar > DELTA_MAX:
                lo = mid
            else:
                hi = mid
        rows.append([f'{eps:.2f}', f'{lam_pw:.4f}', f'{d_pw:.4e}',
                     f'{np.exp(eps) - 1:.4f}', f'{lam_star:.4f}',
                     f'{d_ok:.3e}' if np.isfinite(d_ok) else '（高斯闭式区）',
                     f'{2 * lam_star:.4f}', f'{2 / eps ** 2:.4f}', f'{hi ** 2:.4f}',
                     '是' if d_ok <= 1e-5 else '（闭式区）'])
        print(f'    ε={eps:.2f}: v5逐点λ={lam_pw:.4f}→真实δ={d_pw:.3e}；'
              f'修正λ*={lam_star:.4f}（δ≤1e-5），σ²={hi ** 2:.3f} vs 2λ*={2 * lam_star:.3f}')
    write_md(PHOTO_DIR / '29_skellam_privacy_ledger.md',
             '表29 Skellam 机制隐私核算账本（修正：事件级 hockey-stick 判据）',
             headers, rows)

    # 逐点比值证据（保持，但修正标题口径）
    lam1 = skellam_pointwise_lambda(1.0)
    rows2 = []
    for k in [1, 2, 5, 20, 100]:
        rows2.append([str(k), f'{ive(k - 1, 2 * lam1) / ive(k, 2 * lam1):.4f}',
                      f'{ive(k, 2 * lam1) / ive(k - 1, 2 * lam1):.6f}',
                      f'{ive(k - 1, 2 * lam1) / ive(k, 2 * lam1) / np.exp(1):.3f}×'])
    write_md(PHOTO_DIR / '29b_skellam_pointwise_ratio.md',
             f'表29b 逐点似然比 g(k−1)/g(k)=I_{{k−1}}(2λ)/I_k(2λ) 随格点递增'
             f'（λ_pointwise(ε=1)={lam1:.4f}）：单点判据只在 k=1（最宽松格点）施加约束，'
             f'故不能用 I_0/I_1≤e^ε 代替 DP 判据；但 DP 判据本身由尾部 hockey-stick '
             f'散度给出（见表29），Skellam 合法',
             ['k', 'DP 方向 I_{k−1}/I_k', '错误方向 I_k/I_{k−1}', 'DP 方向 / e^ε'],
             rows2)
    # 图29：事件级泄漏量随 λ 的下界行为（修正核心）
    fig, ax = plt.subplots(figsize=(11, 6.5))
    lams = np.logspace(np.log10(0.5), np.log10(200.0), 80)
    A = [skellam_paper_quantity(l, 1.0) for l in lams]
    B = [skellam_hs_delta(l, 1.0) for l in lams]
    B = [max(b, 1e-9) for b in B]     # 视觉下限，避免下溢到 1e-305 拉伸坐标轴
    ax.semilogx(lams, A, '-', lw=2.4, color='#E91E63',
                label=r'v5 错误量 $\sup_k[e^\varepsilon S(k-1)-S(k)]\approx e^\varepsilon-1$')
    ax.semilogx(lams, B, '-', lw=2.4, color='#2196F3',
                label=r'正确事件级 $\delta(\lambda,\varepsilon)=\max(E_\varepsilon(P\|Q),E_\varepsilon(Q\|P))$')
    ax.axhline(DELTA_MAX, color='black', ls=':', lw=1.6,
               label=r'合规上界 $\delta_{\max}=10^{-5}$（视觉下限 $10^{-9}$）')
    ax.axhline(np.exp(1.0) - 1.0, color='grey', ls='--', lw=1.2,
               label=r'$e^\varepsilon-1=1.718$（$\varepsilon=1$）')
    ls1 = skellam_min_lambda(1.0)
    ax.axvline(ls1, color='#4CAF50', ls='-.', lw=1.6,
               label=f'事件级标定 $\\lambda^\\star(1.0)={ls1:.3f}$')
    ax.set_yscale('log')
    ax.set_ylim(1e-9, 5.0)
    ax.set_xlim(0.5, 200)
    ax.set_xlabel(r'Skellam 参数 $\lambda$')
    ax.set_ylabel(r'泄漏量 $\delta$')
    ax.set_title(r'Skellam 事件级泄漏量（$\varepsilon=1$）：正确量随 $\lambda$ 单调降至 0 并穿过 $\delta_{\max}$；v5 量恒为 $\approx e^\varepsilon-1$')
    ax.grid(alpha=0.3, which='both')
    # [v10] 原图例置 'center right'，其文字（尤其"正确事件级 δ(λ,ε)=max(...)"一行）
    #       恰与蓝色曲线交叠；改为图底两行，彻底避让
    if _PS_AVAILABLE:
        _PS.legend_below_fig(fig, *ax.get_legend_handles_labels(), ncol=2, dy=0.012)
    else:
        _h, _l = ax.get_legend_handles_labels()
        fig.legend(_h, _l, loc='lower center', ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    plt.savefig(PHOTO_DIR / '29_skellam_privacy_ledger.png')
    plt.close()
    print('    已保存 29_skellam_privacy_ledger.md/.png, 29b_skellam_pointwise_ratio.md')
    return rows


# ============================================================
# [F2] 命题 1' 的精确性：B* 与 B_min 的保守幅度
# ============================================================

def trlap_exclusive_mass(B, eps, df=DELTA_F):
    """重归一化截断拉普拉斯的不可回避独占质量（精确式）。"""
    b = df / eps
    u = np.exp(-B / b)
    return u * (np.exp(eps) - 1.0) / (2.0 * (1.0 - u))


def trlap_exclusive_mass_v5(B, eps, df=DELTA_F):
    """v5 论文所用的（错误）独占质量表达式。"""
    b = df / eps
    return 0.5 * (np.exp(-B / b) - np.exp(-(B + df) / b))


def proposition1_tightness(eps_grid=(0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5)):
    """[F2] 量化 B_min（充分条件）相对精确 B* 的保守幅度与通信比特代价。"""
    print('  [F2] 截断拉普拉斯精确合法性边界 B*...')
    headers = ['ε', '命题 1 的 B_min', '精确最小合法 B*', '保守幅度',
               'B_min 通信比特', 'B* 通信比特', 'B* 的独占质量校验']
    rows = []
    for eps in eps_grid:
        bm = B_min(eps)
        bs = B_star(eps)
        gap = (bm - bs) / bs * 100.0
        rows.append([f'{eps:.2f}', f'{bm:.3f}', f'{bs:.3f}', f'{gap:.1f}%',
                     f'{comm_bits_trlap(bm)}', f'{comm_bits_trlap(bs)}',
                     f'{trlap_exclusive_mass(bs, eps):.3e}'])
        print(f'    ε={eps:.2f}: B_min={bm:.3f} vs B*={bs:.3f}（保守 {gap:.1f}%）')
    write_md(PHOTO_DIR / '30_Bmin_tightness.md',
             '表30 截断拉普拉斯合法性边界：精确 B* 与命题 1 充分边界 B_min'
             '（B_min 的独占质量公式经 sim 修正，δ_max=1e-5）',
             headers, rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    eps_v = np.linspace(0.05, 2.5, 60)
    bm_v = [B_min(e) for e in eps_v]
    bs_v = [B_star(e) for e in eps_v]
    ax.plot(eps_v, bm_v, '-', lw=2.2, color='#E91E63', label='命题 1 充分条件 $B_{\\min}$')
    ax.plot(eps_v, bs_v, '--', lw=2.2, color='#2196F3',
            label='精确最小合法 $B^\\star$（事件级）')
    ax.fill_between(eps_v, bs_v, bm_v, color='#E91E63', alpha=0.12, label='保守裕度')
    ax.set_xlabel('隐私预算 ε')
    ax.set_ylabel('截断参数 B')
    ax.set_title('$B_{\\min}$ 为充分条件：与精确 $B^\\star$ 的保守幅度')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PHOTO_DIR / '30_Bmin_tightness.png', dpi=200)
    plt.close()
    print('    已保存 30_Bmin_tightness.md/.png')
    return rows


# ============================================================
# [F5] 全局累积隐私预算
# ============================================================

def global_budget_ledger(T=N_ROUNDS, eps_totals=(1.0, 3.0, 10.0)):
    """[F5] 全局预算 (ε_total, δ_total) 均分到 T 轮的数值账本与三种会计口径。"""
    print('  [F5] 全局累积预算账本...')
    rows = []
    for eps_total in eps_totals:
        eps_t = eps_total / T
        bs = B_star(eps_t)
        bm = B_min(eps_t)
        b16_eps = np.log(1.0 / DELTA_MAX) / (B_FIXED / DELTA_F - 1.0)  # B=16 合法所需 ε
        # M9 修复：此处原注释为「高斯的 RDP/zCDP 粗算（顺序组合下 σ 需 ~ sqrt(T)·理论值）」，
        # 但下方 s=101.0 是拉普拉斯效用公式中的尺度参数（命题 2 的 s），与 RDP/zCDP 无关，
        # 整个函数也从未真正做过 RDP 或 zCDP 会计。为避免「注释声称做了、题注声称有对照、
        # 代码里却不存在」的三方不一致，改为如实描述。
        s = 101.0
        b_lap = DELTA_F / eps_t
        rows.append([
            f'{eps_total:.1f}', str(T), f'{eps_t:.2e}',
            f'{bm:,.1f}', f'{bs:,.1f}', str(comm_bits_trlap(bs)),
            '否' if B_FIXED < bs else '是',
            f'{b_lap:,.0f}',
            f'{max(s / (b_lap + s), 1e-9):.2e}',
            f'{eps_total:.1f}',
            # M6 修复：原为 f'{DELTA_MAX * T:.1f}'，把真值 0.02 打印成 "0.0"，
            # 被误读为「顺序组合 δ=0」。改用 3 位有效数字，得 "0.02"。
            f'{DELTA_MAX * T:.3g}',
        ])
        print(f'    ε_total={eps_total}: 每轮 ε_t={eps_t:.2e}, B*={bs:,.1f}'
              f'({comm_bits_trlap(bs)}比特), B=16 合法={B_FIXED >= bs}'
              f'(B=16 所需 ε≥{b16_eps:.4f}), 顺序组合 δ={DELTA_MAX * T:.3g}')
    write_md(PHOTO_DIR / '42_global_budget_ledger.md',
             '表42 全局累积隐私预算 (T=2000) 均分下的数值账本'
             '（含纯 DP 顺序组合）',
             ['ε_total（全局）', '轮数 T', '每轮 ε_t=ε_total/T',
              '充分边界 B_min(ε_t)', '精确合法界 B*(ε_t)', 'B* 通信比特',
              '固定 B=16 是否仍合法', '拉普拉斯尺度 b=Δf/ε_t',
              '拉普拉斯期望效用（s=101）', '纯 DP 顺序组合 ε', '纯 DP 顺序组合 δ'],
             rows)
    print('    已保存 42_global_budget_ledger.md')
    return rows


def global_budget_scenario(T=N_ROUNDS, eps_totals=(1.0, 3.0, 10.0), n_seeds=N_SEEDS):
    """[F5] 全局预算（均分）下运行全部 15 算法，报告机制可用性与累计奖励。"""
    print('  [F5] 全局预算场景实测（均分预算）...')
    import simulation as sim
    heads = ['ε_total'] + sim.ALGO_LABELS
    rows = []
    avail_rows = []
    for eps_total in eps_totals:
        eps_t = eps_total / T
        qc = np.full(T, 100)
        eps = np.full(T, eps_t)
        al = np.full(T, ALPHA)
        res = sim.run_all_algorithms(qc, eps, al, sim.DELTA, T, n_seeds, sim.B_TRUNC,
                                    sim.SIGMA_EST)
        row = [f'{eps_total:.1f}']
        for lb in sim.ALGO_LABELS:
            row.append(f'{res[lb].sum(axis=1).mean():.2f}')
        rows.append(row)
        # 机制可用性（按精确 B*）
        lam_sk = sim.get_correct_skellam_lambda(eps_t)
        avail = {
            '拉普拉斯': '合法',
            '高斯': '合法',
            '离散高斯': '合法',
            'Skellam': f'合法（λ*={lam_sk:.3g}）' if lam_sk < 1e5 else f'合法（λ*={lam_sk:.3g}）',
            '截断拉普拉斯(B=16)': '合法' if B_FIXED >= B_star(eps_t) else '屏蔽',
        }
        avail_rows.append([f'{eps_total:.1f}', f'{eps_t:.2e}'] +
                          [avail[k] for k in avail])
        print(f'    ε_total={eps_total}: ' + ', '.join(f'{k}={v}' for k, v in avail.items()))
    write_md(PHOTO_DIR / '43_global_budget_scenario.md',
             f'表43 全局累积隐私预算（均分 ε_t=ε_total/T）下 15 算法累计奖励'
             f'（C=100，T={T}，{n_seeds} seeds）', heads, rows)
    write_md(PHOTO_DIR / '43_global_budget_availability.md',
             '表43b 全局预算下各机制可用性（按精确 B* 与事件级 Skellam 标定）',
             ['ε_total', '每轮 ε_t', '拉普拉斯', '高斯', '离散高斯', 'Skellam',
              '截断拉普拉斯(B=16)'], avail_rows)
    print('    已保存 43_global_budget_scenario.md / 43_global_budget_availability.md')
    return rows


def _util_lap(d, b):
    return d / (b + d)


def _util_trlap(d, B, eps):
    bb = DELTA_F / eps
    c = 1.0 - np.exp(-B / bb)
    if c <= 0:
        return 0.0
    return (d / (d + bb)) * (1.0 - np.exp(-B / bb - B / d)) / c


def _e_abs_trlap(b, B):
    c = 1.0 - np.exp(-B / b)
    if c <= 0:
        return b
    return (b - (B + b) * np.exp(-B / b)) / c


def measurement_error_mc(eps=1.0, C_true=100.0, n_rep=4000,
                         n_cal_list=(2, 3, 5, 10, 20, 50, 200),
                         jitter_list=(0, 1, 2), seed=11):
    """一次性"测量—修正"校准的测量误差敏感性（Monte Carlo，通信误配不参与）。"""
    print('  [M4] 一次性校准的测量误差敏感性（Monte Carlo）...')
    rng = np.random.RandomState(seed)
    b = DELTA_F / eps
    B_opt = max(B_star(eps), B_FIXED)
    denom = max(C_true + 1.0, DELTA_F)
    bits_true = comm_bits_trlap(B_opt)
    r_util_true = _util_trlap(denom, B_opt, eps)
    r_true = ALPHA * r_util_true + (1 - ALPHA) * (1 - bits_true / COMM_MAX)
    e_abs_tr = _e_abs_trlap(b, B_opt)
    rows = []
    for n_cal in n_cal_list:
        for jit in jitter_list:
            loss = np.empty(n_rep)
            for i in range(n_rep):
                z = np.clip(rng.laplace(0.0, b, n_cal), -B_opt, B_opt)
                m_trlap = np.mean(np.abs(z)) / max(e_abs_tr, 1e-12)
                m_lap = np.mean(np.abs(rng.laplace(0.0, b, n_cal))) / max(b, 1e-12)
                p_mis = 0.0 if jit == 0 else min(0.5, 0.15 * jit)
                bits_obs = bits_true + (rng.rand() < p_mis) * jit
                denom_c = denom / max(m_trlap, 1e-9)
                r_trlap = ALPHA * _util_trlap(denom_c, B_opt, eps) \
                    + (1 - ALPHA) * (1 - min(bits_obs, COMM_MAX) / COMM_MAX)
                denom_l = denom / max(m_lap, 1e-9)
                r_lap = ALPHA * _util_lap(denom_l, b) \
                    + (1 - ALPHA) * (1 - 32.0 / COMM_MAX)
                loss[i] = r_true - max(r_trlap, r_lap)
            rel = loss.mean() / r_true * 100
            rows.append([str(n_cal), f'±{jit}', f'{r_true - loss.mean():.6f}',
                         f'{r_true:.6f}', f'{rel:.4f}%'])
    write_md(PHOTO_DIR / '35_measurement_error.md',
             '表35 一次性"测量—修正"查表的真测量误差敏感性'
             f'（ε={eps}, C={C_true:.0f}, α={ALPHA}，{n_rep} 次 Monte Carlo）',
             ['每臂采样数 $n_{cal}$', '通信比特抖动', '校准后奖励', '真值奖励',
              '相对退化'], rows)
    print('    已保存 35_measurement_error.md')
    return rows


def holm_correction_summary():
    """[M4] 从 12_comprehensive.md 读取逐场景配对检验，给出 Holm 校正汇总。"""
    print('  [M4] Holm-Bonferroni 校正汇总...')
    src = PHOTO_DIR / '12_comprehensive.md'
    if not src.exists():
        print('    （12_comprehensive.md 尚未生成，跳过）')
        return []
    txt = src.read_text(encoding='utf-8')
    rows = []
    for ln in txt.splitlines():
        if not ln.startswith('|'):
            continue
        c = [x.strip() for x in ln.strip().strip('|').split('|')]
        if len(c) != 6 or c[4] not in ('是', '否'):
            continue
        try:
            float(c[2]); float(c[3])
        except ValueError:
            continue
        rows.append(c)
    write_md(PHOTO_DIR / '44_holm_correction.md',
             '表44 LinUCB 对各基线的逐场景配对 t 检验（Holm-Bonferroni 校正）',
             ['场景', '对照算法', '原始 p', 'Holm 校正 p', '显著(α=0.05)',
              "Cohen's $d_z$"], rows)
    print(f'    已保存 44_holm_correction.md（{len(rows)} 项）')
    return rows


def main():
    t0 = time.time()
    print('=' * 72)
    print('  sim 实验驱动（F1/F2/F5 + M4，输出 tables/）')
    print('=' * 72)
    print('[1/5] F1 Skellam 事件级隐私账本...'); skellam_privacy_ledger()
    print('\n[2/5] F2 截断拉普拉斯精确边界 B*...'); proposition1_tightness()
    print('\n[3/5] F5 全局预算账本...'); global_budget_ledger()
    print('\n[4/5] F5 全局预算场景实测...'); global_budget_scenario()
    print('\n[5/5] M4 校准误差 + Holm 校正...')
    measurement_error_mc()
    holm_correction_summary()
    print(f'\n完成，耗时 {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()

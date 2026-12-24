"""
补充实验：端到端效用口径下的机制排序稳健性检验
（回应审稿意见第二版 三.3「效用代理的语义鸿沟」与 v2 登记的 TODO-端到端效用）

问题：全文机制地图与机制排序结论以效用代理 r^(util)=E[exp(-|z|/s)] 为口径，
    该代理度量的是**机制噪声幅度**，而非**端到端发布误差**——连续机制发布前
    需舍入为整数（确定性舍入偏移 ≤0.5）未被计入；且 exp 型打分对尺度 s 的依赖
    使排序带有代理特定的结构。本实验以解耦的外部效用度量重算机制排序，
    报告与代理口径的一致性（Kendall's τ、top-1 一致率、C 维结构强度）。

四类效用度量（均为「端到端发布误差」口径，连续机制含确定性舍入）：
  M0 PROXY   : E[exp(-|z|/s)]        论文现有代理（原始噪声，无舍入）
  M1 E2EPROXY: E[exp(-|e|/s)]        同一打分函数，误差变量换成端到端误差 e
  M2 RMSE    : sqrt(E[e^2])/C        相对均方根误差（外部度量）
  M3 MAE     : E[|e|]/C              相对平均绝对误差（外部度量）
  M4 TAIL10  : P(|e| > 0.1*C)        10% 相对容差下的尾部误差概率（外部度量）
另记 M2r = sqrt(E[z^2])/C（不舍入），用于分离「舍入项」与「打分语义」两个来源。

两种动作空间口径：(a) 固定 B=16（TrLap 非法时屏蔽，与正文表 23 一致）；
                  (b) 自适应 B=ceil(B*)（全域合法，与正文「自适应 TrLap 全域占优」一致）。

输出：tables/45_end_to_end_utility.md / .png、tables/45b_e2e_tau.png
"""

import io
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['savefig.bbox'] = 'tight'

from scipy.stats import kendalltau
from scipy.stats import norm as sp_norm

import simulation as sim

PHOTO_DIR = sim.PHOTO_DIR
DELTA = sim.DELTA           # 1e-5
DELTA_F = sim.DELTA_F       # 1.0
B_TRUNC = float(sim.B_TRUNC)  # 16.0
K = sim.K
NAMES = sim.MECHANISM_NAMES
ALPHA_FIXED = 0.8
COMM_BASE = sim.COMM_BASE   # 32

EPS_GRID = np.linspace(0.05, 2.5, 50)
C_GRID = np.logspace(0, np.log10(50000), 50)
TAU_REL = 0.1              # 尾部误差相对容差


def write_md(path, title, blocks):
    """blocks: [(subtitle, headers, rows), ...]"""
    with io.open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n')
        for sub, headers, rows in blocks:
            f.write(f'## {sub}\n\n')
            f.write('| ' + ' | '.join(headers) + ' |\n')
            f.write('| ' + ' | '.join(['---'] * len(headers)) + ' |\n')
            for r in rows:
                f.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')
            f.write('\n')


# ============================================================
# 各机制「端到端发布误差」e 的分布（连续机制含确定性舍入）
# ============================================================

def _laplace_cdf(x, b):
    return 0.5 * (1.0 + np.sign(x) * (1.0 - np.exp(-np.abs(x) / b)))


def _trlap_cdf(x, b, B):
    """重归一化截断拉普拉斯 CDF（支撑 [-B, B]）。"""
    z = np.clip(x, -B, B)
    norm_c = 1.0 - np.exp(-B / b)
    return 0.5 + 0.5 * np.sign(z) * (1.0 - np.exp(-np.abs(z) / b)) / norm_c


def _rounded_bins(cdf_fn, half_width):
    """连续噪声 z 舍入后的整数误差分布 P(e=k)=F(k+0.5)-F(k-0.5)。"""
    M = int(np.floor(half_width + 0.5))
    k = np.arange(-M, M + 1)
    hi = np.clip(k + 0.5, -half_width, half_width)
    lo = np.clip(k - 0.5, -half_width, half_width)
    p = cdf_fn(hi) - cdf_fn(lo)
    s = p.sum()
    return k, (p / s if s > 0 else p)


def mech_error_bins(eps, B):
    """返回 [(k, p)]（5 个机制的端到端误差分布）与 [(E[z^2], E[e^2], E|e|)]。

    连续机制（拉普拉斯/高斯/截断拉普拉斯）在发布计数查询时舍入为整数，
    误差变量 e = round(z)；整数机制（离散高斯/Skellam）直接输出整数，e = z。
    """
    b = DELTA_F / eps
    out_bins, out_mom = [], []

    # (0) 拉普拉斯：连续 → 舍入
    hw = b * 19.0 + 5.0            # 双侧尾质量 < 6e-9
    k, p = _rounded_bins(lambda x: _laplace_cdf(x, b), hw)
    out_bins.append((k, p))
    out_mom.append((2.0 * b ** 2, float(np.sum(p * k ** 2)), float(np.sum(p * np.abs(k)))))

    # (1) 高斯（Balle–Wang 精确标定）：连续 → 舍入
    sg = sim.calibrate_gaussian_sigma(eps, DELTA) * DELTA_F
    hw = 6.2 * sg + 5.0
    k, p = _rounded_bins(lambda x: sp_norm.cdf(x / sg), hw)
    out_bins.append((k, p))
    out_mom.append((sg ** 2, float(np.sum(p * k ** 2)), float(np.sum(p * np.abs(k)))))

    # (2) 离散高斯：整数输出，无舍入
    sdg = sim.calibrate_dg_sigma(eps, DELTA) * DELTA_F
    L = int(np.ceil(6.1 * sdg)) + 20
    k = np.arange(-L, L + 1)
    lg = -k ** 2 / (2.0 * sdg ** 2)
    p = np.exp(lg - lg.max())
    p /= p.sum()
    out_bins.append((k, p))
    m2 = float(np.sum(p * k ** 2))
    out_mom.append((m2, m2, float(np.sum(p * np.abs(k)))))

    # (3) Skellam：整数输出，无舍入
    lam = sim.get_correct_skellam_lambda(eps) * DELTA_F
    k, p = sim._skellam_pmf(lam)
    m2 = 2.0 * lam
    out_bins.append((k, p))
    out_mom.append((m2, m2, float(np.sum(p * np.abs(k)))))

    # (4) 截断拉普拉斯：连续 → 舍入（支撑 [-B, B]）
    t = B / b
    raw_m2 = b ** 2 * (2.0 - np.exp(-t) * (t ** 2 + 2.0 * t + 2.0)) / (1.0 - np.exp(-t))
    k, p = _rounded_bins(lambda x: _trlap_cdf(x, b, B), B)
    out_bins.append((k, p))
    out_mom.append((float(raw_m2), float(np.sum(p * k ** 2)), float(np.sum(p * np.abs(k)))))

    return out_bins, out_mom


def _tail_prob(k, p, thr):
    """P(|e| > thr)，按 |k| 排序后累积求和。"""
    a = np.abs(k)
    order = np.argsort(a, kind='stable')
    a_s, p_s = a[order], p[order]
    cum = np.cumsum(p_s)
    idx = int(np.searchsorted(a_s, thr, side='right'))
    return float(1.0 - (cum[idx - 1] if idx > 0 else 0.0))


# ============================================================
# 主扫描：ε×C 网格上的五类效用度量
# ============================================================

def scan(mode='fixed'):
    """mode='fixed'（B=16，非法屏蔽）/ 'adapt'（B=ceil(B*)，全域合法）。"""
    ne, nc = len(EPS_GRID), len(C_GRID)
    U_proxy = np.zeros((ne, nc, K))
    U_e2e = np.zeros((ne, nc, K))
    rmse = np.zeros((ne, nc, K))
    rmse_raw = np.zeros((ne, nc, K))
    mae = np.zeros((ne, nc, K))
    tail = np.zeros((ne, nc, K))
    legal = np.ones((ne, K), dtype=bool)
    mom_tbl = {}

    for i, eps in enumerate(EPS_GRID):
        B = B_TRUNC if mode == 'fixed' else float(np.ceil(sim.compute_B_star(eps)))
        bins, moms = mech_error_bins(eps, B)
        if mode == 'fixed':
            legal[i, 4] = sim.is_trlap_legal(eps, B_TRUNC)
        bits = np.array(sim.get_comm_bits(eps, DELTA, B), dtype=float)
        r_comm = 1.0 - bits / COMM_BASE

        for j, C in enumerate(C_GRID):
            denom = max(C + 1.0, DELTA_F)
            for m in range(K):
                k, p = bins[m]
                U_proxy[i, j, m] = sim.theoretical_util_reward_v19(
                    m, eps, denom, DELTA, B)
                U_e2e[i, j, m] = float(np.sum(p * np.exp(-np.abs(k) / denom)))
                rmse[i, j, m] = np.sqrt(moms[m][1]) / max(C, 1.0)
                rmse_raw[i, j, m] = np.sqrt(moms[m][0]) / max(C, 1.0)
                mae[i, j, m] = moms[m][2] / max(C, 1.0)
                tail[i, j, m] = _tail_prob(k, p, TAU_REL * C)

        mom_tbl[i] = moms
        if (i + 1) % 10 == 0:
            print(f'    [{mode}] eps 扫描 {i+1}/{ne}')

    comp_proxy = ALPHA_FIXED * U_proxy + (1 - ALPHA_FIXED) * r_comm_all(mode)
    comp_e2e = ALPHA_FIXED * U_e2e + (1 - ALPHA_FIXED) * r_comm_all(mode)
    return dict(U_proxy=U_proxy, U_e2e=U_e2e, rmse=rmse, rmse_raw=rmse_raw,
                mae=mae, tail=tail, comp_proxy=comp_proxy, comp_e2e=comp_e2e,
                legal=legal, moms=mom_tbl)


_COMM_CACHE = {}


def r_comm_all(mode):
    """(ne, K) 通信奖励矩阵（与 mode 对应的 B）。"""
    if mode in _COMM_CACHE:
        return _COMM_CACHE[mode]
    out = np.zeros((len(EPS_GRID), K))
    for i, eps in enumerate(EPS_GRID):
        B = B_TRUNC if mode == 'fixed' else float(np.ceil(sim.compute_B_star(eps)))
        bits = np.array(sim.get_comm_bits(eps, DELTA, B), dtype=float)
        out[i] = 1.0 - bits / COMM_BASE
    _COMM_CACHE[mode] = out
    return out


# ============================================================
# 排序一致性：Kendall's τ / top-1 一致率 / C 维结构强度
# ============================================================

def rank_consistency(scores_a, scores_b, legal):
    """scores_*: (ne, nc, K)，越大越优；legal: (ne, K)。"""
    ne, nc, _ = scores_a.shape
    taus, top1 = np.zeros((ne, nc)), np.zeros((ne, nc), dtype=bool)
    for i in range(ne):
        lg = np.where(legal[i])[0]
        for j in range(nc):
            a, b = scores_a[i, j, lg], scores_b[i, j, lg]
            taus[i, j] = kendalltau(a, b).correlation
            top1[i, j] = (int(np.argmax(a)) == int(np.argmax(b)))
    return float(np.nanmean(taus)), float(np.mean(top1))


def c_struct_strength(scores, legal):
    """每个 ε 行上 argmax 是否随 C 变化：返回「C 维结构强度」= 有切换的行占比。"""
    ne, nc, _ = scores.shape
    n_switch = 0
    row_n = []
    for i in range(ne):
        lg = np.where(legal[i])[0]
        best = [int(lg[int(np.argmax(scores[i, j, lg]))]) for j in range(nc)]
        d = len(set(best))
        row_n.append(d)
        if d > 1:
            n_switch += 1
    return float(n_switch / ne), float(np.mean(row_n))


def argmax_map(scores, legal):
    """(ne, nc) 最优机制索引（非法处置 -1）。"""
    ne, nc, _ = scores.shape
    out = np.zeros((ne, nc), dtype=int)
    for i in range(ne):
        lg = np.where(legal[i])[0]
        for j in range(nc):
            out[i, j] = int(lg[int(np.argmax(scores[i, j, lg]))])
    return out


def plot_map(ax, idx, title, eps_ticks, C_ticks):
    cmap = plt.cm.get_cmap('tab10', K)
    im = ax.imshow(idx, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=K - 1)
    ax.set_xlabel('查询规模 $C$（对数坐标）')
    ax.set_ylabel('隐私预算 $\\varepsilon$')
    ax.set_xticks(np.arange(0, len(C_GRID), 10))
    ax.set_xticklabels([f'{C_GRID[j]:.0f}' for j in range(0, len(C_GRID), 10)],
                       rotation=45, ha='right', fontsize=8)
    ax.set_yticks(np.arange(0, len(EPS_GRID), 5))
    ax.set_yticklabels([f'{EPS_GRID[i]:.2f}' for i in range(0, len(EPS_GRID), 5)])
    ax.set_title(title, fontsize=11)
    return im


# ============================================================

def main():
    print('端到端效用口径稳健性实验（ε×C = 50×50 网格）')
    res = {}
    for mode in ('fixed', 'adapt'):
        print(f'  -- 动作空间口径: {mode}')
        res[mode] = scan(mode)

    blocks = []

    # ---------- 表 A：舍入对端到端误差的影响（若干代表 ε） ----------
    rep_eps = [0.1, 0.5, 1.0, 2.0]
    rows = []
    for eps in rep_eps:
        i = int(np.argmin(np.abs(EPS_GRID - eps)))
        eps_t = EPS_GRID[i]
        B = float(np.ceil(sim.compute_B_star(eps_t)))
        _, moms = mech_error_bins(eps_t, B)
        for m in range(K):
            raw, rnd, _ = moms[m]
            growth = (rnd - raw) / raw * 100.0 if raw > 0 else 0.0
            rows.append([f'{eps_t:.3f}', NAMES[m],
                         f'{raw:.4f}', f'{rnd:.4f}', f'{rnd - raw:+.4f}', f'{growth:+.2f}%'])
    blocks.append(('表A 舍入对端到端误差二阶矩的影响（自适应 B=ceil(B*)；'
                   '整数机制 DG/Skellam 不舍入）',
                   ['$\\varepsilon$', '机制', '$E[z^2]$（原始噪声）',
                    '$E[e^2]$（舍入后）', '差值', '相对增幅'], rows))

    # ---------- 表 B：排序一致性 ----------
    rows = []
    pairs = [
        ('代理 M0 vs 端到端代理 M1（同打分、含舍入）', 'U_proxy', 'U_e2e'),
        ('代理 M0 vs 相对 RMSE（不舍入 M2r）', 'U_proxy', 'rmse_raw'),
        ('代理 M0 vs 相对 RMSE（含舍入 M2）', 'U_proxy', 'rmse'),
        ('代理 M0 vs 相对 MAE（含舍入 M3）', 'U_proxy', 'mae'),
        ('代理 M0 vs 尾部误差概率（M4）', 'U_proxy', 'tail'),
        ('复合-代理 vs 复合-端到端（α=0.8 + 通信项）', 'comp_proxy', 'comp_e2e'),
    ]
    summary = {}
    for mode in ('fixed', 'adapt'):
        d = res[mode]
        for label, ka, kb in pairs:
            # 误差类度量取负号转为「越大越优」
            A = d[ka]
            B_ = -d[kb] if kb in ('rmse', 'rmse_raw', 'mae', 'tail') else d[kb]
            tau, top1 = rank_consistency(A, B_, d['legal'])
            summary[(mode, ka, kb)] = (tau, top1)
            rows.append([mode, label, f'{tau:.3f}', f'{top1*100:.1f}%'])
            print(f'    [{mode}] {label}: tau={tau:.3f}, top1={top1*100:.1f}%')
    blocks.append(('表B 排序一致性（Kendall\'s τ 与 top-1 一致率，网格均值）',
                   ['动作空间口径', '对比', "Kendall's $\\tau$", 'top-1 一致率'], rows))

    # ---------- 表 C：C 维结构强度 ----------
    rows = []
    for mode in ('fixed', 'adapt'):
        d = res[mode]
        for ka, lab in [('comp_proxy', '复合-代理（正文口径）'),
                        ('comp_e2e', '复合-端到端'),
                        ('U_proxy', '纯效用-代理'),
                        ('U_e2e', '纯效用-端到端代理'),
                        ('rmse', '相对 RMSE（越小越优）'),
                        ('tail', '尾部误差概率（越小越优）')]:
            S = -d[ka] if ka in ('rmse', 'tail') else d[ka]
            frac, avg = c_struct_strength(S, d['legal'])
            rows.append([mode, lab, f'{frac*100:.1f}%', f'{avg:.2f}'])
    blocks.append(('表C C 维结构强度（argmax 随查询规模 C 变化的 ε 行占比）',
                   ['动作空间口径', '度量', '存在 C 维切换的行占比',
                    '每行最优机制种类数均值'], rows))

    # ---------- 表 D/E：端到端口径下的机制地图 ----------
    for mode, tag in (('fixed', '固定动作空间 B=16（非法时屏蔽）'),
                      ('adapt', '自适应 B=ceil(B*)')):
        d = res[mode]
        m_proxy = argmax_map(d['comp_proxy'], d['legal'])
        m_e2e = argmax_map(d['comp_e2e'], d['legal'])
        m_rmse = argmax_map(-d['rmse'], d['legal'])
        maps = {'复合-代理': m_proxy, '复合-端到端': m_e2e, '相对RMSE': m_rmse}
        rows = []
        for i in range(0, len(EPS_GRID), 5):
            row = [f'{EPS_GRID[i]:.3f}']
            for j in range(0, len(C_GRID), 10):
                row.append(' / '.join(NAMES[mm[i, j]] for _, mm in maps.items()))
            rows.append(row)
        blocks.append((f'表D 端到端口径下的最优机制地图（{tag}；'
                       '顺序：复合-代理 / 复合-端到端 / 相对RMSE）',
                       ['$\\varepsilon$'] + [f'C={C_GRID[j]:.0f}'
                                             for j in range(0, len(C_GRID), 10)], rows))

        # 图：2×2 地图
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        for ax, (lab, mm) in zip(axes.ravel(), maps.items()):
            plot_map(ax, mm, f'{lab}（{tag}）', EPS_GRID, C_GRID)
        fig.suptitle('最优机制随 (ε, C) 的变化：效用代理口径 vs 端到端误差口径', fontsize=14)
        fig.colorbar(plt.cm.ScalarMappable(cmap=plt.cm.get_cmap('tab10', K)),
                     ax=axes, ticks=np.arange(K), fraction=0.02).ax.set_yticklabels(NAMES)
        suffix = '45' if mode == 'fixed' else '45c'
        fig.savefig(os.path.join(PHOTO_DIR, f'{suffix}_end_to_end_utility.png'), dpi=200)
        plt.close()

    # ---------- 图：τ / 一致率条形图 ----------
    fig, ax = plt.subplots(figsize=(11, 5))
    labels, taus, tops = [], [], []
    for mode in ('fixed', 'adapt'):
        for label, ka, kb in pairs:
            t, o = summary[(mode, ka, kb)]
            labels.append(f'{mode}\n{label.split(" vs ")[1]}')
            taus.append(t)
            tops.append(o * 100)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, taus, 0.4, label="Kendall's $\\tau$", color='#4C72B0')
    ax.bar(x + 0.2, tops, 0.4, label='top-1 一致率(%)', color='#DD8452')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=0)
    ax.set_ylabel('数值')
    ax.set_title('效用代理口径与端到端误差口径的排序一致性')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.savefig(os.path.join(PHOTO_DIR, '45b_e2e_tau.png'), dpi=200)
    plt.close()

    # ---------- 汇总行 ----------
    d = res['fixed']
    n_legal = float(np.mean(d['legal'][:, 4]))
    rows = [['网格规模', f'{len(EPS_GRID)}×{len(C_GRID)} = {len(EPS_GRID)*len(C_GRID)}'],
            ['固定口径下 TrLap(B=16) 合法的 ε 占比', f'{n_legal*100:.1f}%'],
            ['尾部误差容差', f'{TAU_REL:.0%} 相对误差'],
            ['复合权重 α', f'{ALPHA_FIXED}']]
    blocks.append(('表E 实验设定', ['项', '取值'], rows))

    write_md(os.path.join(PHOTO_DIR, '45_end_to_end_utility.md'),
             '端到端效用口径下的机制排序稳健性检验', blocks)
    print('  已保存: 45_end_to_end_utility.md / 45_end_to_end_utility.png / '
          '45c_end_to_end_utility.png / 45b_e2e_tau.png')

    # 控制台汇总（供论文引用）
    print('\n===== 关键汇总（固定动作空间 B=16）=====')
    for label, ka, kb in pairs:
        t, o = summary[('fixed', ka, kb)]
        print(f'  {label}: tau={t:.3f}, top1={o*100:.1f}%')
    print('\n===== 关键汇总（自适应 B=ceil(B*)）=====')
    for label, ka, kb in pairs:
        t, o = summary[('adapt', ka, kb)]
        print(f'  {label}: tau={t:.3f}, top1={o*100:.1f}%')


if __name__ == '__main__':
    main()
